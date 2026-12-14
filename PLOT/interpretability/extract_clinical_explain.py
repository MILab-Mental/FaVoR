"""6-GPU clinical behavioral interpretability extractor for FaVoR-VA (v2_p2_30k).

Runs a single no-grad forward pass of the flagship PG-AVJEPA backbone
(OUTPUT/favors/pretrain/va/v2_30k/step-30000.pt) across all ~2,193 paired clinical
reading sessions (8 chronological clips spanning start -> end per session),
recording both model-internal and un-Z-scored physical behavioral markers:
  1. Model-internal anatomical facial spatial attention (v_spatial_attn [4, 7x7]),
     16-dim FACS head predictions + fidelity correlation against 68-pt landmarks,
     4-band RGB facial motion energy, and 768-d frozen FaVoR-VA clip embeddings.
  2. True un-Z-scored 68-pt FACS facial geometry (12 channels: brow raise/furrow,
     eye aspect ratio, mouth aperture/width/corner-lift/asymmetry, jaw drop,
     head yaw/roll) & 4-region frame-to-frame facial kinematics (mean & std).
  3. True un-normalized raw STFT vocal prosody (6 channels mean & std) + explicit
     active-speech ratio, mean pause duration, pause rate, and prosody_head std.
  4. Frame-aligned audio-visual coupling (RGB & mouth-landmark motion vs vocal
     log-RMS Pearson r + fused V-A token cosine alignment).

Usage:
  python -m PLOT.interpretability.extract_clinical_explain --gpus 0 1 2 3 4 5
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import csv
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, default_collate
import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from BASELINES.common.mental_precheck import load_mental_precheck
from datasets.common.instances import sentence_identity
from datasets.common.paths import get_dataset_paths
from datasets.va_lejepa import to_device
from datasets.va_lejepa.av_decoder import AVDecoder
from datasets.va_lejepa.dataset import _load_landmarks_for_indices
from datasets.va_lejepa.transforms import AVTransforms
from datasets.va_lejepa.va_manifest import source_key
from models.va_lejepa import build_va_lejepa, load_checkpoint
from models.va_lejepa.physical_priors import _LMK_REGIONS, _stft_frame_features

ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = ROOT / "OUTPUT/favors/pretrain/va/v2_30k/step-30000.pt"
CFG_PATH = ROOT / "OUTPUT/favors/pretrain/va/v2_30k/params-pretrain_va_lejepa.yaml"
CLINICAL_CSV = ROOT / "DATASET/splits-0901/csvs/3_私有临床数据_LV.csv"
OUT_DIR = ROOT / "OUTPUT/interpretability"

CORE_CLINICAL_TASKS = (
    "RESULT-total", "RESULT-Depression", "RESULT-Anxiety", "MINI", "SCL-Overall",
    "DSM-SuicidalIdeation", "DSMxSCL-Depression", "DSMxSCL-Anxiety",
    "DSM-SleepProblems", "DSMxSCL-SomaticSymptoms", "DSMxSCL-ObsessiveCompulsive",
    "DSMxSCL-AngerHostility", "DSMxSCL-PersonalityInterpersonal",
)

GEOM16_NAMES = (
    "brow_raise_l", "brow_raise_r", "brow_furrow", "ear_l", "ear_r", "mar",
    "mouth_w", "corner_lift", "mouth_asym", "jaw_drop", "yaw_proxy", "roll_proxy",
    "motion_brow_eye", "motion_nose", "motion_mouth", "motion_jaw",
)

PROSODY6_NAMES = (
    "log_rms", "delta_e", "zcr", "spectral_centroid", "spectral_flux", "soft_vad",
)

PAUSE4_NAMES = ("active_speech_ratio", "mean_pause_sec", "pause_rate_hz", "vocal_dyn_range_db")


def _parse_session_meta(session_id: str):
    """Extract (source_folder, subject_key, passage_id) from clinical session path."""
    p = Path(session_id)
    stem = p.stem
    parts = p.parts
    src = parts[-3] if len(parts) >= 3 else "unknown"
    m = re.match(r"^(.*?)([12])$", stem)
    if m:
        return src, f"{src}/{m.group(1)}", int(m.group(2))
    return src, f"{src}/{stem}", 0


def build_clinical_session_index(limit_sessions: int = 0) -> list[dict]:
    """Group all valid clinical CSV rows into chronological sessions and pick 8 evenly spaced clips."""
    media_root = Path(get_dataset_paths([str(CLINICAL_CSV)])[0])
    precheck = load_mental_precheck(str(media_root))
    excluded = set(precheck.get("invalid_av_rows", ()))

    groups: OrderedDict[str, list[tuple[int, dict]]] = OrderedDict()
    with CLINICAL_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        for idx, row in enumerate(csv.DictReader(handle)):
            if idx in excluded:
                continue
            vp = str(row.get("video_path", "") or "").strip()
            ap = str(row.get("audio_path", "") or "").strip()
            if not vp or not ap:
                continue
            v_abs = str(Path(vp) if Path(vp).is_absolute() else media_root / vp)
            a_abs = str(Path(ap) if Path(ap).is_absolute() else media_root / ap)
            sess_id, seg_ord = sentence_identity(v_abs)
            row["_v_abs"] = v_abs
            row["_a_abs"] = a_abs
            groups.setdefault(sess_id, []).append((seg_ord, row))

    sessions = []
    for sess_id, items in groups.items():
        items.sort(key=lambda x: x[0])
        rows = [r for _, r in items]
        n_total = len(rows)
        idxs = np.round(np.linspace(0, n_total - 1, 8)).astype(int).tolist()
        src, subj_key, passage = _parse_session_meta(sess_id)
        first = rows[0]
        labels = {}
        splits = {}
        for t in CORE_CLINICAL_TASKS:
            raw_v = str(first.get(t, "") or "").strip()
            raw_s = str(first.get(f"{t}_split", "") or "").strip()
            labels[t] = int(float(raw_v)) - 1 if raw_v not in ("", "-1") else -1
            splits[t] = int(raw_s) if raw_s not in ("", "-1") else -1
        sessions.append(dict(
            session_id=sess_id,
            source=src,
            subject_key=subj_key,
            passage=passage,
            n_total_clips=n_total,
            labels=labels,
            splits=splits,
            clips=[dict(
                video_path=rows[i]["_v_abs"],
                audio_path=rows[i]["_a_abs"],
                duration=float(rows[i].get("duration(s)") or 0.0),
                rel_pos=float(i) / max(1, n_total - 1),
            ) for i in idxs],
        ))
    if limit_sessions > 0:
        sessions = sessions[:limit_sessions]
    return sessions


class ClinicalClipDataset(Dataset):
    """Flat dataset of (session_idx, clip_slot) decoded with exact PG-AVJEPA global view specs."""

    def __init__(self, sessions: list[dict], data_cfg: dict):
        self.items = []
        for s_idx, sess in enumerate(sessions):
            for c_slot, clip in enumerate(sess["clips"]):
                self.items.append((s_idx, c_slot, clip))
        self.cfg = dict(data_cfg)
        self.sample_rate = int(data_cfg.get("sample_rate", 16000))
        self.global_seconds = float(data_cfg.get("global_seconds", 6.0))
        self.target_frames = int(data_cfg.get("video_frames_global", 48))
        self.target_samples = round(self.global_seconds * self.sample_rate)
        self.video_fps = float(data_cfg.get("video_fps", 8.0))
        self.short_video_full_frames = bool(data_cfg.get("short_video_full_frames", True))
        self.sync_cfg = dict(data_cfg.get("sync", {}))
        self.transforms = AVTransforms(self.cfg, training=False)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        s_idx, c_slot, clip = self.items[index]
        pair = dict(
            video_path=clip["video_path"],
            audio_path=clip["audio_path"],
            source_id=source_key(clip["video_path"]),
            pair_id=f"{s_idx}_{c_slot}",
        )
        try:
            decoder = AVDecoder(pair, self.sample_rate, self.sync_cfg)
            dur = float(decoder.video_duration)
            span = min(self.global_seconds, dur)
            start = max(0.0, 0.5 * (dur - span))
            interval = (start, start + span)

            source_fps = float(getattr(decoder, "fps", self.video_fps))
            use_source_fps = self.short_video_full_frames and span < self.global_seconds
            sampling_fps = source_fps if use_source_fps else min(self.video_fps, source_fps)
            frames = min(self.target_frames, max(1, math.floor(span * sampling_fps + 1e-8)))

            raw_view = decoder.decode(interval, frames)
            raw_audio = raw_view["audio"].clone().float()
            length = int(raw_view["audio_lengths"])
            if length > self.target_samples:
                raw_audio = raw_audio[:self.target_samples]
                raw_view["audio"] = raw_view["audio"][:self.target_samples]
                raw_view["audio_lengths"] = torch.tensor(self.target_samples)
                length = self.target_samples

            view = self.transforms(raw_view, local=False)
            view["video"] = F.pad(view["video"], (0, 0, 0, 0, 0, self.target_frames - frames))
            view["audio"] = F.pad(view["audio"], (0, self.target_samples - length))
            raw_audio_pad = F.pad(raw_audio, (0, self.target_samples - length))
            view["video_lengths"] = torch.tensor(frames)
            view["video_padding_mask"] = torch.arange(self.target_frames) >= frames
            view["audio_padding_mask"] = torch.arange(self.target_samples) >= length
            for key in ("video_frame_times", "video_frame_indices"):
                view[key] = F.pad(view[key], (0, self.target_frames - frames))
            lmk, has_lmk = _load_landmarks_for_indices(
                clip["video_path"], view["video_frame_indices"][:frames], self.target_frames
            )
            if frames < self.target_frames:
                last_time = view["video_frame_times"][frames - 1]
                end_time = view["end_time"].to(dtype=view["video_frame_times"].dtype)
                remaining = self.target_frames - frames
                fractions = torch.arange(1, remaining + 1, dtype=last_time.dtype) / (remaining + 1)
                view["video_frame_times"][frames:] = last_time + (end_time - last_time) * fractions

            return dict(
                global_view=view,
                raw_audio=raw_audio_pad,
                landmarks=lmk,
                has_landmark=has_lmk,
                s_idx=s_idx,
                c_slot=c_slot,
                duration=dur,
                ok=True,
            )
        except Exception as exc:
            return dict(s_idx=s_idx, c_slot=c_slot, duration=clip["duration"], ok=False, error=str(exc))


def _collate_clips(batch):
    valid = [b for b in batch if b["ok"]]
    if not valid:
        return None
    return dict(
        global_view=default_collate([b["global_view"] for b in valid]),
        raw_audio=torch.stack([b["raw_audio"] for b in valid], dim=0),
        landmarks=torch.stack([b["landmarks"] for b in valid], dim=0),
        has_landmark=torch.stack([b["has_landmark"] for b in valid], dim=0),
        s_idx=[b["s_idx"] for b in valid],
        c_slot=[b["c_slot"] for b in valid],
        duration=[b["duration"] for b in valid],
    )


def _compute_raw_landmark_geom16(landmarks: torch.Tensor, has_landmark: torch.Tensor, valid_mask: torch.Tensor):
    """Compute UN-Z-SCORED 16-dim FACS geometry & regional motion + Z-scored version for fidelity check."""
    lmk = landmarks.float()
    finite = torch.isfinite(lmk).all(dim=(-1, -2))
    lmk = torch.nan_to_num(lmk, nan=0.0, posinf=0.0, neginf=0.0)
    iod = (lmk[:, :, 36] - lmk[:, :, 45]).norm(dim=-1)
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
    ), dim=-1)

    rel = (lmk - lmk[:, :, 30:31, :]) / scale[:, :, None, None]
    delta_rel = torch.zeros_like(rel)
    delta_rel[:, 1:] = rel[:, 1:] - rel[:, :-1]
    step_valid = lmk_valid.clone()
    step_valid[:, 0] = False
    step_valid[:, 1:] = lmk_valid[:, 1:] & lmk_valid[:, :-1]
    delta_rel = delta_rel.masked_fill(~step_valid[:, :, None, None], 0.0)
    reg_motion = torch.stack(
        [delta_rel[:, :, idxs, :].norm(dim=-1).mean(dim=-1) for idxs in _LMK_REGIONS], dim=-1
    )

    raw = torch.cat((geom12, reg_motion), dim=-1).clamp(-10.0, 10.0)
    v_f = lmk_valid.float()
    cnt = v_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    # For motion dims (12:16), average over step_valid so frame-0 zeros don't bias mean
    sv_f = step_valid.float()
    sv_cnt = sv_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean12 = (raw[..., :12] * v_f[:, :, None]).sum(dim=1) / cnt
    std12 = (((raw[..., :12] - mean12[:, None, :]).square() * v_f[:, :, None]).sum(dim=1) / cnt).clamp_min(1e-10).sqrt()
    mean4 = (raw[..., 12:] * sv_f[:, :, None]).sum(dim=1) / sv_cnt
    std4 = (((raw[..., 12:] - mean4[:, None, :]).square() * sv_f[:, :, None]).sum(dim=1) / sv_cnt).clamp_min(1e-10).sqrt()

    raw_mean = torch.cat((mean12, mean4), dim=-1)
    raw_std = torch.cat((std12, std4), dim=-1)
    clip_has_lmk = lmk_valid.sum(dim=1) >= 4

    # Per-clip Z-scored target (matching pretraining) for computing pred-vs-gt Pearson r
    mean_all = (raw * v_f[:, :, None]).sum(dim=1, keepdim=True) / cnt[:, :, None]
    var_all = ((raw - mean_all).square() * v_f[:, :, None]).sum(dim=1, keepdim=True) / cnt[:, :, None]
    z_target = ((raw - mean_all) / var_all.sqrt().clamp_min(1e-3)).clamp(-5.0, 5.0)
    return raw_mean, raw_std, geom12[..., 5], reg_motion, z_target, lmk_valid, clip_has_lmk


def _compute_pause_stats_cpu(log_rms_np: np.ndarray, valid_frames_np: np.ndarray, hop_sec: float = 0.01):
    """Compute (active_speech_ratio, mean_pause_sec, pause_rate_hz, vocal_dyn_range_db) per clip."""
    b = log_rms_np.shape[0]
    out = np.zeros((b, 4), dtype=np.float32)
    neper_to_db = 20.0 / math.log(10.0)
    for i in range(b):
        n = int(valid_frames_np[i])
        if n < 5:
            continue
        lr = log_rms_np[i, :n]
        p15 = float(np.percentile(lr, 15))
        p90 = float(np.percentile(lr, 90))
        dyn_db = max(0.0, (p90 - p15) * neper_to_db)
        thr = p15 + 0.35 * max(p90 - p15, 0.10)
        vad = lr > thr
        active_ratio = float(vad.mean())
        dur_s = max(n * hop_sec, 1e-3)
        voiced_idx = np.flatnonzero(vad)
        if len(voiced_idx) < 2:
            out[i] = (active_ratio, 0.0, 0.0, dyn_db)
            continue
        sub = ~vad[voiced_idx[0]:voiced_idx[-1] + 1]
        padded = np.concatenate(([False], sub, [False]))
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        lengths_s = (ends - starts) * hop_sec
        pauses = lengths_s[lengths_s >= 0.15]
        mean_pause = float(pauses.mean()) if len(pauses) > 0 else 0.0
        pause_rate = float(len(pauses)) / dur_s
        out[i] = (active_ratio, mean_pause, pause_rate, dyn_db)
    return out


def _compute_batch_metrics(view: dict, raw_audio: torch.Tensor, landmarks: torch.Tensor,
                           has_landmark: torch.Tensor, fused: dict, sample_rate: int):
    """Extract all model-internal & physical behavioral interpretability channels on GPU."""
    v_valid = fused["valid_masks"]["video"]
    a_valid = fused["valid_masks"]["audio"]
    both_valid = v_valid & a_valid
    v_f = v_valid.float()
    a_f = a_valid.float()
    v_cnt = v_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    a_cnt = a_f.sum(dim=1, keepdim=True).clamp_min(1.0)

    # 1a. 4-query 7x7 anatomical facial spatial attention [B, 4, 49]
    sp_attn = fused["v_spatial_attn"].float()
    sp_mean = (sp_attn * v_f[:, :, None, None]).sum(dim=1) / v_cnt[:, :, None]

    # 1b. Model 16-dim FACS head predictions [B, 16] mean & std
    geom_pred = fused["face_geom_pred"].float()
    geom_p_mean = (geom_pred * v_f[:, :, None]).sum(dim=1) / v_cnt
    geom_p_std = (((geom_pred - geom_p_mean[:, None, :]).square() * v_f[:, :, None]).sum(dim=1) / v_cnt).clamp_min(1e-10).sqrt()

    # 1c. True UN-Z-SCORED 68-pt landmark FACS geometry & kinematics + model pred-vs-gt Pearson r
    lmk_mean, lmk_std, mar_t, reg_motion, z_target, lmk_valid, clip_has_lmk = _compute_raw_landmark_geom16(
        landmarks, has_landmark, v_valid
    )
    lv_f = lmk_valid.float()[:, :, None]
    lv_cnt = lv_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    pm = (geom_pred * lv_f).sum(dim=1, keepdim=True) / lv_cnt
    tm = (z_target * lv_f).sum(dim=1, keepdim=True) / lv_cnt
    dp = (geom_pred - pm) * lv_f
    dt = (z_target - tm) * lv_f
    geom_pred_r = (dp * dt).sum(dim=1) / (dp.square().sum(dim=1).sqrt() * dt.square().sum(dim=1).sqrt()).clamp_min(1e-6)
    geom_pred_r = geom_pred_r.masked_fill(~clip_has_lmk[:, None], 0.0).clamp(-1.0, 1.0)

    # 1d. Direct 4-band RGB facial motion energy [B, 4]: upper, mid, lower, full
    vid = view["video"].float()
    diff = torch.zeros(vid.shape[0], vid.shape[2], vid.shape[3], vid.shape[4], device=vid.device)
    if vid.shape[2] > 1:
        diff[:, 1:] = (vid[:, :, 1:] - vid[:, :, :-1]).abs().mean(dim=1)
    h = vid.shape[3]
    pix_mot_t = torch.stack([
        diff[:, :, :int(h * 0.37), :].mean(dim=(-1, -2)),
        diff[:, :, int(h * 0.30):int(h * 0.66), :].mean(dim=(-1, -2)),
        diff[:, :, int(h * 0.60):, :].mean(dim=(-1, -2)),
        diff.mean(dim=(-1, -2)),
    ], dim=-1)
    step_valid = v_valid.clone()
    step_valid[:, 0] = False
    sv_f = step_valid.float()
    sv_cnt = sv_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    pix_mot = (pix_mot_t * sv_f[:, :, None]).sum(dim=1) / sv_cnt

    # 2a. Exact UN-NORMALIZED raw STFT vocal prosody & VAD stats [B, 6] mean & std
    stft_feats, stft_times = _stft_frame_features(
        raw_audio, sample_rate, audio_lengths=view.get("audio_lengths")
    )
    max_sec = view["audio_lengths"].to(device=stft_feats.device, dtype=torch.float64)[:, None] / sample_rate
    stft_valid_b = stft_times[None, :] <= max_sec
    stft_valid = stft_valid_b.float()
    sf_cnt = stft_valid.sum(dim=1, keepdim=True).clamp_min(1.0)
    pros_raw_mean = (stft_feats * stft_valid[:, :, None]).sum(dim=1) / sf_cnt
    pros_raw_std = (((stft_feats - pros_raw_mean[:, None, :]).square() * stft_valid[:, :, None]).sum(dim=1) / sf_cnt).clamp_min(1e-10).sqrt()
    pause_stats = _compute_pause_stats_cpu(
        stft_feats[..., 0].detach().cpu().numpy(),
        stft_valid_b.sum(dim=1).detach().cpu().numpy(),
        hop_sec=160.0 / sample_rate,
    )

    # 2b. Prosody head temporal modulation [B, 6]
    pros_p = fused["prosody_pred"].float()
    pros_pm = (pros_p * a_f[:, :, None]).sum(dim=1) / a_cnt
    pros_pstd = (((pros_p - pros_pm[:, None, :]).square() * a_f[:, :, None]).sum(dim=1) / a_cnt).clamp_min(1e-10).sqrt()

    # 3a. Frame-aligned AV energy coupling (RGB face motion AND mouth landmark motion vs vocal log-RMS)
    bin_edges = fused["bin_edges"].to(device=stft_feats.device)
    t_bins = bin_edges.shape[1] - 1
    tb = stft_times[None, :].expand(stft_feats.shape[0], -1)
    assign = (torch.searchsorted(bin_edges.contiguous(), tb.contiguous(), right=True) - 1).clamp(0, t_bins - 1)
    valid_a = stft_valid
    b_cnt = torch.zeros(stft_feats.shape[0], t_bins, device=stft_feats.device)
    b_rms = torch.zeros_like(b_cnt)
    b_cnt.scatter_add_(1, assign, valid_a)
    b_rms.scatter_add_(1, assign, stft_feats[..., 0] * valid_a)
    b_rms = b_rms / b_cnt.clamp_min(1.0)

    def _masked_corr(x_t, y_t, mask_b):
        mf = mask_b.float()
        n = mf.sum(dim=1).clamp_min(1.0)
        mx = (x_t * mf).sum(dim=1, keepdim=True) / n[:, None]
        my = (y_t * mf).sum(dim=1, keepdim=True) / n[:, None]
        dx = (x_t - mx) * mf
        dy = (y_t - my) * mf
        r = (dx * dy).sum(dim=1) / (dx.square().sum(dim=1).sqrt() * dy.square().sum(dim=1).sqrt()).clamp_min(1e-6)
        return r.masked_fill(mask_b.sum(dim=1) < 4, 0.0).clamp(-1.0, 1.0)

    av_mask = both_valid & step_valid & (b_cnt > 0)
    av_energy_corr = _masked_corr(pix_mot_t[..., 3], b_rms, av_mask)
    av_mouth_corr = _masked_corr(reg_motion[..., 2], b_rms, av_mask & lmk_valid)
    av_mar_corr = _masked_corr(mar_t, b_rms, both_valid & lmk_valid & (b_cnt > 0))

    # 3b. Cross-modal fused V-A token cosine alignment [B]
    v_tok = fused["video_tokens"].float()
    a_tok = fused["audio_tokens"].float()
    cos_t = F.cosine_similarity(v_tok, a_tok, dim=-1)
    bv_f = both_valid.float()
    av_token_cos = (cos_t * bv_f).sum(dim=1) / bv_f.sum(dim=1).clamp_min(1.0)

    return dict(
        pooled=fused["pooled"].detach().to(torch.float16).cpu().numpy(),
        v_spatial_attn=sp_mean.detach().to(torch.float16).cpu().numpy(),
        face_geom_pred_std=geom_p_std.detach().float().cpu().numpy(),
        face_geom_pred_r=geom_pred_r.detach().float().cpu().numpy(),
        lmk_geom_mean=lmk_mean.detach().float().cpu().numpy(),
        lmk_geom_std=lmk_std.detach().float().cpu().numpy(),
        lmk_valid=clip_has_lmk.detach().cpu().numpy(),
        face_pixel_motion=pix_mot.detach().float().cpu().numpy(),
        prosody_raw_mean=pros_raw_mean.detach().float().cpu().numpy(),
        prosody_raw_std=pros_raw_std.detach().float().cpu().numpy(),
        pause_stats=pause_stats,
        prosody_pred_std=pros_pstd.detach().float().cpu().numpy(),
        av_energy_corr=av_energy_corr.detach().float().cpu().numpy(),
        av_mouth_corr=av_mouth_corr.detach().float().cpu().numpy(),
        av_mar_corr=av_mar_corr.detach().float().cpu().numpy(),
        av_token_cos=av_token_cos.detach().float().cpu().numpy(),
    )


def run_shard(shard_idx: int, num_shards: int, limit_sessions: int, batch_size: int, num_workers: int, out_file: Path):
    os.environ.setdefault("USE_TF", "0")
    bin_dir = str(Path(sys.executable).resolve().parent)
    if bin_dir not in os.environ.get("PATH", "").split(":"):
        os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    all_sessions = build_clinical_session_index(limit_sessions)
    shard_sessions = all_sessions[shard_idx::num_shards]
    n_s = len(shard_sessions)
    t0 = perf_counter()

    va = build_va_lejepa(cfg["model"], cfg["data"], initialize=False)
    load_checkpoint(CKPT_PATH, va, weight_source="model")
    va = va.to(device).eval()
    sample_rate = int(cfg["data"].get("sample_rate", 16000))

    ds = ClinicalClipDataset(shard_sessions, cfg["data"])
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=_collate_clips, multiprocessing_context="spawn" if num_workers else None,
        timeout=180 if num_workers else 0, pin_memory=True,
    )

    pooled = np.zeros((n_s, 8, 768), dtype=np.float16)
    v_spatial_attn = np.zeros((n_s, 8, 4, 49), dtype=np.float16)
    face_geom_pred_std = np.zeros((n_s, 8, 16), dtype=np.float32)
    face_geom_pred_r = np.zeros((n_s, 8, 16), dtype=np.float32)
    lmk_geom_mean = np.zeros((n_s, 8, 16), dtype=np.float32)
    lmk_geom_std = np.zeros((n_s, 8, 16), dtype=np.float32)
    lmk_valid = np.zeros((n_s, 8), dtype=bool)
    face_pixel_motion = np.zeros((n_s, 8, 4), dtype=np.float32)
    prosody_raw_mean = np.zeros((n_s, 8, 6), dtype=np.float32)
    prosody_raw_std = np.zeros((n_s, 8, 6), dtype=np.float32)
    pause_stats = np.zeros((n_s, 8, 4), dtype=np.float32)
    prosody_pred_std = np.zeros((n_s, 8, 6), dtype=np.float32)
    av_energy_corr = np.zeros((n_s, 8), dtype=np.float32)
    av_mouth_corr = np.zeros((n_s, 8), dtype=np.float32)
    av_mar_corr = np.zeros((n_s, 8), dtype=np.float32)
    av_token_cos = np.zeros((n_s, 8), dtype=np.float32)
    clip_durations = np.zeros((n_s, 8), dtype=np.float32)
    clip_valid = np.zeros((n_s, 8), dtype=bool)

    mode = va.enabled_modes[0]
    done_clips = 0
    with torch.no_grad():
        for b_idx, batch in enumerate(loader):
            if batch is None:
                continue
            view = to_device(batch["global_view"], device)
            raw_audio = batch["raw_audio"].to(device, non_blocking=True)
            landmarks = batch["landmarks"].to(device, non_blocking=True)
            has_landmark = batch["has_landmark"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                reps = va.encode_view(view, return_dict=True)
            stats = _compute_batch_metrics(view, raw_audio, landmarks, has_landmark, reps[mode], sample_rate)
            for i, (si, cs, dur) in enumerate(zip(batch["s_idx"], batch["c_slot"], batch["duration"])):
                pooled[si, cs] = stats["pooled"][i]
                v_spatial_attn[si, cs] = stats["v_spatial_attn"][i]
                face_geom_pred_std[si, cs] = stats["face_geom_pred_std"][i]
                face_geom_pred_r[si, cs] = stats["face_geom_pred_r"][i]
                lmk_geom_mean[si, cs] = stats["lmk_geom_mean"][i]
                lmk_geom_std[si, cs] = stats["lmk_geom_std"][i]
                lmk_valid[si, cs] = bool(stats["lmk_valid"][i])
                face_pixel_motion[si, cs] = stats["face_pixel_motion"][i]
                prosody_raw_mean[si, cs] = stats["prosody_raw_mean"][i]
                prosody_raw_std[si, cs] = stats["prosody_raw_std"][i]
                pause_stats[si, cs] = stats["pause_stats"][i]
                prosody_pred_std[si, cs] = stats["prosody_pred_std"][i]
                av_energy_corr[si, cs] = stats["av_energy_corr"][i]
                av_mouth_corr[si, cs] = stats["av_mouth_corr"][i]
                av_mar_corr[si, cs] = stats["av_mar_corr"][i]
                av_token_cos[si, cs] = stats["av_token_cos"][i]
                clip_durations[si, cs] = float(dur)
                clip_valid[si, cs] = True
            done_clips += len(batch["s_idx"])
            if (b_idx + 1) % 30 == 0 or (b_idx + 1) == len(loader):
                print(f"[shard {shard_idx}] {done_clips}/{len(ds)} clips ({perf_counter()-t0:.1f}s)", flush=True)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_file,
        session_ids=np.asarray([s["session_id"] for s in shard_sessions]),
        sources=np.asarray([s["source"] for s in shard_sessions]),
        subject_keys=np.asarray([s["subject_key"] for s in shard_sessions]),
        passages=np.asarray([s["passage"] for s in shard_sessions], dtype=np.int8),
        n_total_clips=np.asarray([s["n_total_clips"] for s in shard_sessions], dtype=np.int32),
        labels_mat=np.asarray([[s["labels"][t] for t in CORE_CLINICAL_TASKS] for s in shard_sessions], dtype=np.int8),
        splits_mat=np.asarray([[s["splits"][t] for t in CORE_CLINICAL_TASKS] for s in shard_sessions], dtype=np.int8),
        pooled=pooled,
        v_spatial_attn=v_spatial_attn,
        face_geom_pred_std=face_geom_pred_std,
        face_geom_pred_r=face_geom_pred_r,
        lmk_geom_mean=lmk_geom_mean,
        lmk_geom_std=lmk_geom_std,
        lmk_valid=lmk_valid,
        face_pixel_motion=face_pixel_motion,
        prosody_raw_mean=prosody_raw_mean,
        prosody_raw_std=prosody_raw_std,
        pause_stats=pause_stats,
        prosody_pred_std=prosody_pred_std,
        av_energy_corr=av_energy_corr,
        av_mouth_corr=av_mouth_corr,
        av_mar_corr=av_mar_corr,
        av_token_cos=av_token_cos,
        clip_durations=clip_durations,
        clip_valid=clip_valid,
    )
    print(f"[shard {shard_idx}] SAVED {out_file} ({n_s} sessions, {perf_counter()-t0:.1f}s)", flush=True)


def merge_shards(shard_files: list[Path], out_path: Path):
    arrays = [np.load(f, allow_pickle=False) for f in shard_files]
    keys = list(arrays[0].files)
    merged = {k: np.concatenate([a[k] for a in arrays], axis=0) for k in keys}
    merged["task_names"] = np.asarray(CORE_CLINICAL_TASKS)
    merged["geom16_names"] = np.asarray(GEOM16_NAMES)
    merged["prosody6_names"] = np.asarray(PROSODY6_NAMES)
    merged["pause4_names"] = np.asarray(PAUSE4_NAMES)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(tmp, **merged)
    tmp.replace(out_path)
    for f in shard_files:
        f.unlink(missing_ok=True)
    print(
        f"[MERGED] {out_path} | total_sessions={len(merged['session_ids'])} "
        f"| valid_clips={int(merged['clip_valid'].sum())} "
        f"| lmk_valid_clips={int(merged['lmk_valid'].sum())}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit-sessions", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT_DIR / "clinical_explain_v2_30k.npz")
    parser.add_argument("--shard", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--shard-out", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.shard is not None:
        run_shard(args.shard, args.num_shards, args.limit_sessions, args.batch_size, args.num_workers, args.shard_out)
        return

    gpus = args.gpus
    if len(gpus) == 1:
        env_prev = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
        try:
            shard_f = args.out.with_name(args.out.stem + "_shard0.npz")
            run_shard(0, 1, args.limit_sessions, args.batch_size, args.num_workers, shard_f)
            merge_shards([shard_f], args.out)
        finally:
            if env_prev is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = env_prev
        return

    t0 = perf_counter()
    shard_files = [args.out.with_name(f"{args.out.stem}_shard{i}.npz") for i in range(len(gpus))]
    procs = []
    for i, gpu in enumerate(gpus):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        cmd = [
            sys.executable, "-m", "PLOT.interpretability.extract_clinical_explain",
            "--shard", str(i), "--num-shards", str(len(gpus)),
            "--shard-out", str(shard_files[i]),
            "--batch-size", str(args.batch_size),
            "--num-workers", str(args.num_workers),
            "--limit-sessions", str(args.limit_sessions),
        ]
        procs.append((gpu, subprocess.Popen(cmd, env=env, cwd=str(ROOT))))

    failed = []
    for gpu, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((gpu, rc))
    if failed:
        raise RuntimeError(f"Extraction shards failed: {failed}")
    merge_shards(shard_files, args.out)
    print(f"[DONE] Total wall-clock: {perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
