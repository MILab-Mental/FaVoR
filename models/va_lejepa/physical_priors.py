"""Lightweight GPU physical priors for facial geometry, speech prosody, and spatial diversity."""
import torch
import torch.nn.functional as F

# Standard 68-point facial landmark anatomical regions.
_LMK_REGIONS = (
    list(range(17, 27)) + list(range(36, 48)),  # eyebrows + eyes
    list(range(27, 36)),                         # nose
    list(range(48, 68)),                         # outer + inner mouth
    list(range(0, 17)),                          # jaw contour
)


def _stft_frame_features(waveforms, sample_rate, audio_lengths=None, n_fft=512, hop=160):
    """Compute 6 frame-level acoustic stats on GPU: [B, F, 6] and frame center times [F]."""
    x = waveforms.float()
    if x.shape[-1] < n_fft:
        x = F.pad(x, (0, n_fft - x.shape[-1]))
    frames = x.unfold(-1, n_fft, hop)  # [B, F, n_fft]
    times = (torch.arange(frames.shape[1], device=x.device, dtype=torch.float64) * hop + n_fft * 0.5) / sample_rate
    rms = frames.square().mean(-1).sqrt().clamp_min(1e-6)
    log_rms = rms.log()
    delta_e = torch.zeros_like(log_rms)
    delta_e[:, 1:] = log_rms[:, 1:] - log_rms[:, :-1]
    zcr = ((frames[..., 1:] * frames[..., :-1]) < 0).float().mean(-1)

    window = torch.hann_window(n_fft, device=x.device, dtype=torch.float32)
    mag = torch.fft.rfft(frames * window, dim=-1).abs()  # [B, F, n_fft//2+1]
    mag_sum = mag.sum(-1).clamp_min(1e-6)
    freqs = torch.linspace(0.0, 1.0, mag.shape[-1], device=x.device)
    centroid = (mag * freqs).sum(-1) / mag_sum
    flux = torch.zeros_like(centroid)
    flux[:, 1:] = (mag[:, 1:] - mag[:, :-1]).clamp_min(0.0).mean(-1)

    # Soft VAD relative to per-clip energy baseline (25th percentile over valid frames only).
    if audio_lengths is not None:
        max_sec = audio_lengths.to(device=x.device, dtype=torch.float64)[:, None] / sample_rate
        valid_stft = times[None, :] <= max_sec
        floors = [
            torch.quantile(log_rms[b, valid_stft[b]], 0.25) if valid_stft[b].any() else log_rms[b].min()
            for b in range(x.shape[0])
        ]
        floor = torch.stack(floors).unsqueeze(-1)
        soft_vad = torch.sigmoid((log_rms - floor - 0.5) * 3.0).masked_fill(~valid_stft, 0.0)
    else:
        floor = torch.quantile(log_rms, 0.25, dim=-1, keepdim=True)
        soft_vad = torch.sigmoid((log_rms - floor - 0.5) * 3.0)

    feats = torch.stack((log_rms, delta_e, zcr, centroid, flux, soft_vad), dim=-1)
    return feats, times


@torch.no_grad()
def extract_waveform_soft_vad(waveforms, audio_lengths, audio_times, sample_rate=16000):
    """Align per-token soft VAD scalar [B, T_a, 1] to audio encoder token timestamps."""
    feats, stft_times = _stft_frame_features(waveforms, sample_rate, audio_lengths=audio_lengths)
    vad = feats[..., 5]  # [B, F]
    idx = torch.searchsorted(stft_times, audio_times.clamp_min(0.0)).clamp(0, vad.shape[1] - 1)
    gathered = torch.gather(vad, 1, idx)
    if audio_lengths is not None:
        max_sec = audio_lengths.to(audio_times.device, dtype=torch.float64)[:, None] / sample_rate
        gathered = gathered.masked_fill(audio_times > max_sec, 0.0)
    return gathered.unsqueeze(-1).to(waveforms.dtype)


@torch.no_grad()
def extract_bin_prosody(waveforms, audio_lengths, bin_edges, sample_rate=16000, video_padding_mask=None):
    """Aggregate 6-dim speech prosody/VAD features into video time bins: [B, T_v, 6]."""
    feats, stft_times = _stft_frame_features(waveforms, sample_rate, audio_lengths=audio_lengths)  # [B, F, 6]
    batch, n_frames, dim = feats.shape
    t_bins = bin_edges.shape[1] - 1
    times_b = stft_times.unsqueeze(0).expand(batch, n_frames)
    assign = torch.searchsorted(bin_edges.contiguous(), times_b.contiguous(), right=True) - 1
    valid = (assign >= 0) & (assign < t_bins)
    if audio_lengths is not None:
        max_sec = audio_lengths.to(bin_edges.device, dtype=torch.float64)[:, None] / sample_rate
        valid = valid & (times_b <= max_sec)
    safe = assign.clamp(0, t_bins - 1)
    if video_padding_mask is not None:
        valid = valid & (~torch.gather(video_padding_mask.to(device=feats.device), 1, safe))

    counts = torch.zeros(batch, t_bins, device=feats.device, dtype=torch.float32)
    counts.scatter_add_(1, safe, valid.float())
    out = torch.zeros(batch, t_bins, dim, device=feats.device, dtype=torch.float32)
    out.scatter_add_(1, safe[..., None].expand_as(feats), feats.masked_fill(~valid[..., None], 0.0))
    out = out / counts.clamp_min(1.0)[..., None]

    # Per-clip Z-score on first 5 acoustic channels; keep soft_vad in [0, 1].
    bin_valid = counts > 0
    v_f = bin_valid.float()[..., None]
    v_cnt = v_f.sum(1, keepdim=True).clamp_min(1.0)
    mean = (out[..., :5] * v_f).sum(1, keepdim=True) / v_cnt
    var = ((out[..., :5] - mean).square() * v_f).sum(1, keepdim=True) / v_cnt
    normed = ((out[..., :5] - mean) / var.sqrt().clamp_min(1e-4)).clamp(-5.0, 5.0)
    result = torch.cat((normed, out[..., 5:6].clamp(0.0, 1.0)), dim=-1)
    return result.masked_fill(~bin_valid[..., None], 0.0)


@torch.no_grad()
def compute_landmark_targets(landmarks, has_landmark, valid_mask):
    """Compute 16-dim translation/scale-invariant FACS geometry + region motion: [B, T, 16]."""
    batch, t_len = valid_mask.shape
    device = valid_mask.device
    if landmarks is None or has_landmark is None:
        return (
            torch.zeros(batch, t_len, 16, device=device),
            torch.zeros(batch, t_len, dtype=torch.bool, device=device),
            None,
        )
    lmk = landmarks.float()  # [B, T, 68, 2]
    finite = torch.isfinite(lmk).all(dim=(-1, -2))
    lmk = torch.nan_to_num(lmk, nan=0.0, posinf=0.0, neginf=0.0)
    iod = (lmk[:, :, 36] - lmk[:, :, 45]).norm(dim=-1)  # [B, T]
    lmk_valid = has_landmark.bool()[:, None] & valid_mask & finite & (iod > 2.0)
    scale = iod.clamp_min(2.0)

    def dist(i, j):
        return (lmk[:, :, i] - lmk[:, :, j]).norm(dim=-1) / scale

    eye_l_c = lmk[:, :, 36:42].mean(dim=2)
    eye_r_c = lmk[:, :, 42:48].mean(dim=2)
    brow_l_c = lmk[:, :, 17:22].mean(dim=2)
    brow_r_c = lmk[:, :, 22:27].mean(dim=2)

    brow_raise_l = (eye_l_c[..., 1] - brow_l_c[..., 1]) / scale
    brow_raise_r = (eye_r_c[..., 1] - brow_r_c[..., 1]) / scale
    brow_furrow = dist(21, 22)
    ear_l = (dist(37, 41) + dist(38, 40)) / (2.0 * dist(36, 39).clamp_min(0.05))
    ear_r = (dist(43, 47) + dist(44, 46)) / (2.0 * dist(42, 45).clamp_min(0.05))
    mouth_w = dist(48, 54).clamp_min(0.05)
    mar = (dist(61, 67) + dist(62, 66) + dist(63, 65)) / (3.0 * mouth_w)
    mouth_mid_y = 0.5 * (lmk[:, :, 51, 1] + lmk[:, :, 57, 1])
    corner_lift = (mouth_mid_y - 0.5 * (lmk[:, :, 48, 1] + lmk[:, :, 54, 1])) / scale
    mouth_asym = (lmk[:, :, 48, 1] - lmk[:, :, 54, 1]) / scale
    jaw_drop = dist(8, 30)
    yaw_proxy = (dist(30, 16) - dist(30, 0)) / (dist(30, 16) + dist(30, 0)).clamp_min(0.05)
    roll_proxy = (lmk[:, :, 45, 1] - lmk[:, :, 36, 1]) / scale

    geom12 = torch.stack((
        brow_raise_l, brow_raise_r, brow_furrow, ear_l, ear_r, mar,
        mouth_w, corner_lift, mouth_asym, jaw_drop, yaw_proxy, roll_proxy,
    ), dim=-1)  # [B, T, 12]

    # Relative-to-nose regional frame-to-frame motion magnitudes [B, T, 4].
    rel = (lmk - lmk[:, :, 30:31, :]) / scale[:, :, None, None]
    delta_rel = torch.zeros_like(rel)
    delta_rel[:, 1:] = rel[:, 1:] - rel[:, :-1]
    step_valid = lmk_valid.clone()
    step_valid[:, 1:] = lmk_valid[:, 1:] & lmk_valid[:, :-1]
    delta_rel = delta_rel.masked_fill(~step_valid[:, :, None, None], 0.0)
    reg_motion = torch.stack(
        [delta_rel[:, :, idxs, :].norm(dim=-1).mean(dim=-1) for idxs in _LMK_REGIONS], dim=-1
    )  # [B, T, 4]

    # Per-clip Z-score on valid frames so loss scale is well-behaved across datasets.
    raw = torch.cat((geom12, reg_motion), dim=-1).clamp(-10.0, 10.0)
    v_f = lmk_valid.float()[..., None]
    cnt = v_f.sum(1, keepdim=True).clamp_min(1.0)
    mean = (raw * v_f).sum(1, keepdim=True) / cnt
    var = ((raw - mean).square() * v_f).sum(1, keepdim=True) / cnt
    target = ((raw - mean) / var.sqrt().clamp_min(1e-3)).clamp(-5.0, 5.0)
    target = target.masked_fill(~lmk_valid[..., None], 0.0)

    # Eye/brow + mouth motion energy for facial-motion-biased masking.
    motion_energy = (reg_motion[..., 0] + reg_motion[..., 2]).masked_fill(~lmk_valid, 0.0)
    return target, lmk_valid, motion_energy


@torch.no_grad()
def compute_pixel_motion_energy(video):
    """Fallback per-frame pixel-difference motion energy [B, T] from video [B, C, T, H, W]."""
    x = video.float()
    diff = torch.zeros(x.shape[0], x.shape[2], device=x.device, dtype=torch.float32)
    if x.shape[2] > 1:
        diff[:, 1:] = (x[:, :, 1:] - x[:, :, :-1]).abs().mean(dim=(1, 3, 4))
    return diff


def spatial_query_diversity_loss(spatial_attn, valid_mask):
    """Off-diagonal overlap penalty on K_v spatial attention distributions [B, T, K, S]."""
    if spatial_attn is None or spatial_attn.shape[2] < 2:
        return torch.tensor(0.0, device=valid_mask.device)
    attn = spatial_attn.float()  # [B, T, K, S]
    norm_a = F.normalize(attn, p=2, dim=-1, eps=1e-6)
    gram = torch.matmul(norm_a, norm_a.transpose(-1, -2))  # [B, T, K, K]
    k = gram.shape[-1]
    off_diag = gram * (1.0 - torch.eye(k, device=gram.device))[None, None]
    per_frame = off_diag.square().sum(dim=(-1, -2)) / (k * (k - 1))
    valid = valid_mask.float()
    return (per_frame * valid).sum() / valid.sum().clamp_min(1.0)
