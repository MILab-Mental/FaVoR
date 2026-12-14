"""Extract real open-source RAVDESS face frames, audio waveforms, log-Mel spectrograms,
and live FaVoR-VA (v2_p2_30k) 4-query spatial attention maps for publication figures.

Saves OUTPUT/interpretability/open_demo_assets.npz (strictly public open-source media;
zero private clinical face images).
"""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from datasets.common.paths import get_dataset_paths
from datasets.va_lejepa import to_device
from datasets.va_lejepa.av_decoder import AVDecoder
from datasets.va_lejepa.transforms import AVTransforms
from datasets.va_lejepa.va_manifest import source_key
from models.va_lejepa import build_va_lejepa, load_checkpoint
from models.va_lejepa.physical_priors import _stft_frame_features

CKPT_PATH = ROOT / "OUTPUT/favors/pretrain/va/v2_30k/step-30000.pt"
CFG_PATH = ROOT / "OUTPUT/favors/pretrain/va/v2_30k/params-pretrain_va_lejepa.yaml"
RAVDESS_CSV = ROOT / "DATASET/splits-0901/csvs/2_RAVDESS_SV.csv"
OUT_NPZ = ROOT / "OUTPUT/interpretability/open_demo_assets.npz"

# 5 studio-lit RAVDESS clips (4 strong expressive emotions + 1 calm portrait, distinct actors)
TARGET_CLIPS = [
    ("Happy",   "-03-02-01-01-02"),
    ("Sad",     "-04-02-01-01-03"),
    ("Angry",   "-05-02-01-01-06"),
    ("Fearful", "-06-02-01-01-07"),
    ("Calm",    "-02-01-01-01-04"),
]


def _center_crop_resize(rgb: np.ndarray, size: int = 224) -> np.ndarray:
    h, w = rgb.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = rgb[y0:y0 + side, x0:x0 + side]
    return np.asarray(Image.fromarray(crop).resize((size, size), Image.Resampling.BICUBIC), dtype=np.uint8)


def _compute_log_mel(wav: torch.Tensor, sr: int = 16000, n_fft: int = 512, hop: int = 160, n_bins: int = 48) -> np.ndarray:
    """Clean visual log-magnitude STFT spectrogram [n_bins, T] normalized to [0, 1]."""
    x = wav.float()
    if x.numel() < n_fft:
        x = F.pad(x, (0, n_fft - x.numel()))
    win = torch.hann_window(n_fft)
    stft = torch.stft(x, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()  # [F, T]
    # Log-frequency warp for mel-like spacing up to 6 kHz
    max_bin = min(stft.shape[0] - 1, int(6000 / (sr / 2) * stft.shape[0]))
    mel_idx = np.geomspace(1, max_bin, n_bins + 1).astype(int)
    mel = np.zeros((n_bins, stft.shape[1]), dtype=np.float32)
    stft_np = stft.numpy()
    for i in range(n_bins):
        lo, hi = mel_idx[i], max(mel_idx[i] + 1, mel_idx[i + 1])
        mel[i] = stft_np[lo:hi].mean(axis=0)
    log_m = np.log1p(mel * 12.0)
    lo_p, hi_p = np.percentile(log_m, [5, 99])
    return np.clip((log_m - lo_p) / max(hi_p - lo_p, 1e-5), 0.0, 1.0)


def main():
    bin_dir = str(Path(sys.executable).resolve().parent)
    if bin_dir not in os.environ.get("PATH", "").split(":"):
        os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"

    root = Path(get_dataset_paths([str(RAVDESS_CSV)])[0])
    rows = []
    with RAVDESS_CSV.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    picked = []
    for tag, suffix in TARGET_CLIPS:
        found = None
        for r in rows:
            vp = str(r.get("video_path", ""))
            if suffix in vp and (root / vp).exists() and (root / r["audio_path"]).exists():
                found = (tag, str(root / vp), str(root / r["audio_path"]))
                break
        if found is None:
            # Fallback: match emotion code only
            emo_code = suffix.split("-")[1]
            for r in rows:
                vp = str(r.get("video_path", ""))
                if f"-01-{emo_code}-" in vp and (root / vp).exists() and (root / r["audio_path"]).exists():
                    found = (tag, str(root / vp), str(root / r["audio_path"]))
                    break
        assert found is not None, f"Could not find RAVDESS clip for {tag} ({suffix})"
        picked.append(found)
        print(f"Picked {tag:8s}: {Path(found[1]).name}")

    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    data_cfg = cfg["data"]
    sr = int(data_cfg.get("sample_rate", 16000))
    global_sec = float(data_cfg.get("global_seconds", 6.0))
    target_frames = int(data_cfg.get("video_frames_global", 48))
    target_samples = round(global_sec * sr)
    transforms = AVTransforms(data_cfg, training=False)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    va = build_va_lejepa(cfg["model"], data_cfg, initialize=False)
    load_checkpoint(CKPT_PATH, va, weight_source="model")
    va = va.to(device).eval()
    mode = va.enabled_modes[0]

    names, peak_frames, stack3_frames, attn_4x7x7, waves_1000, specs_48x160, vad_160 = [], [], [], [], [], [], []
    with torch.no_grad():
        for idx, (tag, vp, ap) in enumerate(picked):
            pair = dict(video_path=vp, audio_path=ap, source_id=source_key(vp), pair_id=f"demo_{idx}")
            decoder = AVDecoder(pair, sr, dict(data_cfg.get("sync", {})))
            dur = float(decoder.video_duration)
            span = min(global_sec, dur)
            start = max(0.0, 0.5 * (dur - span))
            source_fps = float(getattr(decoder, "fps", 8.0))
            sampling_fps = source_fps if span < global_sec else min(8.0, source_fps)
            frames = min(target_frames, max(1, math.floor(span * sampling_fps + 1e-8)))

            raw_view = decoder.decode((start, start + span), frames)
            raw_vid = raw_view["video"].numpy()   # [T, H, W, 3] uint8
            raw_aud = raw_view["audio"].clone().float()
            length = int(raw_view["audio_lengths"])

            # High-res center-cropped RGB peak frame (mid-utterance) + 3-frame stack
            mid_i = int(round(frames * 0.48))
            peak_rgb = _center_crop_resize(raw_vid[mid_i], 224)
            s_idxs = [max(0, mid_i - 4), mid_i, min(frames - 1, mid_i + 4)]
            st3 = np.stack([_center_crop_resize(raw_vid[k], 160) for k in s_idxs], axis=0)

            # Downsampled waveform (1000 pts) + log-Mel spectrogram resized to [48, 160] + soft VAD
            w_np = raw_aud[:length].numpy()
            w_np = w_np / max(float(np.abs(w_np).max()), 1e-5)
            w_idx = np.linspace(0, len(w_np) - 1, 1000).astype(int)
            w1000 = w_np[w_idx].astype(np.float32)

            spec = _compute_log_mel(raw_aud[:length], sr=sr, n_bins=48)
            spec_im = np.asarray(
                Image.fromarray((spec * 255).astype(np.uint8)).resize((160, 48), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0

            stft_f, _ = _stft_frame_features(raw_aud[:length].unsqueeze(0), sr)
            lr = stft_f[0, :, 0].numpy()
            p15, p90 = np.percentile(lr, [15, 90])
            vad_raw = np.clip((lr - p15) / max(p90 - p15, 0.1), 0.0, 1.0)
            vad160 = np.interp(np.linspace(0, len(vad_raw) - 1, 160), np.arange(len(vad_raw)), vad_raw).astype(np.float32)

            # Forward pass through FaVoR-VA to get exact 4-query 7x7 spatial attention on this real face!
            if length > target_samples:
                raw_view["audio"] = raw_view["audio"][:target_samples]
                raw_view["audio_lengths"] = torch.tensor(target_samples)
                length = target_samples
            view = transforms(raw_view, local=False)
            view["video"] = F.pad(view["video"], (0, 0, 0, 0, 0, target_frames - frames))
            view["audio"] = F.pad(view["audio"], (0, target_samples - length))
            view["video_lengths"] = torch.tensor(frames)
            view["video_padding_mask"] = torch.arange(target_frames) >= frames
            view["audio_padding_mask"] = torch.arange(target_samples) >= length
            for key in ("video_frame_times", "video_frame_indices"):
                view[key] = F.pad(view[key], (0, target_frames - frames))
            if frames < target_frames:
                last_t = view["video_frame_times"][frames - 1]
                end_t = view["end_time"].to(dtype=view["video_frame_times"].dtype)
                rem = target_frames - frames
                view["video_frame_times"][frames:] = last_t + (end_t - last_t) * (torch.arange(1, rem + 1, dtype=last_t.dtype) / (rem + 1))

            batch_view = {k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in view.items()}
            batch_view = to_device(batch_view, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                reps = va.encode_view(batch_view, return_dict=True)
            fused = reps[mode]
            v_valid = fused["valid_masks"]["video"][0].float()
            sp_t = fused["v_spatial_attn"][0].float()  # [T, 4, 49]
            # Average around peak frame window (mid_i-2 .. mid_i+2) for crisp frame-specific attention
            lo_f, hi_f = max(0, mid_i - 3), min(frames, mid_i + 4)
            sp_peak = sp_t[lo_f:hi_f].mean(dim=0).reshape(4, 7, 7).cpu().numpy()

            names.append(tag)
            peak_frames.append(peak_rgb)
            stack3_frames.append(st3)
            attn_4x7x7.append(sp_peak)
            waves_1000.append(w1000)
            specs_48x160.append(spec_im)
            vad_160.append(vad160)
            print(f"  {tag:8s} dur={dur:.2f}s | raw_vid={raw_vid.shape} | Q1..Q4 max={sp_peak.max(axis=(1,2)).round(3)}")

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_NPZ,
        names=np.asarray(names),
        peak_frames=np.asarray(peak_frames, dtype=np.uint8),
        stack3_frames=np.asarray(stack3_frames, dtype=np.uint8),
        attn_4x7x7=np.asarray(attn_4x7x7, dtype=np.float32),
        waves_1000=np.asarray(waves_1000, dtype=np.float32),
        specs_48x160=np.asarray(specs_48x160, dtype=np.float32),
        vad_160=np.asarray(vad_160, dtype=np.float32),
    )
    print(f"Saved real open-source demo assets -> {OUT_NPZ}")


if __name__ == "__main__":
    main()
