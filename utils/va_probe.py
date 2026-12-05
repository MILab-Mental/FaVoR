"""Fast frozen linear/Ridge probe & interpretability health check for VA-LeJEPA v2 checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from datasets.va_lejepa.finetune_dataset import AVCSVDataset
from datasets.va_lejepa import collate_va_lejepa, to_device
from models.va_lejepa import build_va_lejepa, load_checkpoint
from models.va_lejepa.physical_priors import extract_bin_prosody, compute_landmark_targets


def _ridge_fit_predict(x_tr, y_tr, x_va, alpha=10.0, is_clf=True):
    x_tr = np.asarray(x_tr, dtype=np.float64)
    x_va = np.asarray(x_va, dtype=np.float64)
    mu = x_tr.mean(0, keepdims=True)
    sd = np.maximum(x_tr.std(0, keepdims=True), 1e-6)
    x_tr, x_va = (x_tr - mu) / sd, (x_va - mu) / sd
    d = x_tr.shape[1]
    eye = np.eye(d, dtype=np.float64) * alpha
    if is_clf:
        y_tr = np.asarray(y_tr, dtype=np.int64)
        n_cls = int(y_tr.max()) + 1
        y_oh = np.eye(n_cls, dtype=np.float64)[y_tr]
        w = np.linalg.solve(x_tr.T @ x_tr + eye, x_tr.T @ y_oh)
        pred = (x_va @ w).argmax(axis=1)
        return pred
    y_tr = np.asarray(y_tr, dtype=np.float64)
    ym = y_tr.mean()
    w = np.linalg.solve(x_tr.T @ x_tr + eye, x_tr.T @ (y_tr - ym))
    return x_va @ w + ym


def _macro_f1(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1s = []
    for c in np.unique(y_true):
        tp = ((y_true == c) & (y_pred == c)).sum()
        fp = ((y_true != c) & (y_pred == c)).sum()
        fn = ((y_true == c) & (y_pred != c)).sum()
        f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f1s))


@torch.no_grad()
def _extract_features(va, loader, device, max_batches=40, drop_mode=None, check_explain=False):
    feats, labels = [], []
    sync_real, sync_mis = [], []
    spatial_overlaps = []
    mode = va.enabled_modes[0]
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        if 'global' not in batch:
            continue
        batch = to_device(batch, device)
        glob = batch['global']
        b = glob['video'].shape[0]
        mask_spec = None
        if drop_mode == 'v_only':
            mask_spec = {'drop_a': torch.ones(b, dtype=torch.bool, device=device)}
        elif drop_mode == 'a_only':
            mask_spec = {'drop_v': torch.ones(b, dtype=torch.bool, device=device)}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            out = va.encode_view(glob, return_dict=True, mask_spec=mask_spec)[mode]
        feats.append(out['pooled'].float().cpu().numpy())
        labels.append(batch['label'].cpu().numpy())
        if check_explain and b > 1:
            vm = out['valid_masks']['video']
            am = out['valid_masks']['audio']
            both = vm & am
            if both.any() and hasattr(va.fusion_adapters[mode], 'sync_proj') and out.get('av_sync') is not None:
                sync_real.append(float(out['av_sync'][both].mean().cpu()))
                # Mismatched batch roll on unimodal bypass
                vp = va.fusion_adapters[mode].sync_proj(out['unimodal_bypass']['v_seq']).float()
                ap = va.fusion_adapters[mode].sync_proj(out['unimodal_bypass']['a_seq']).float()
                ap_roll = torch.roll(ap, shifts=1, dims=0)
                s_mis = torch.nn.functional.cosine_similarity(vp, ap_roll, dim=-1)
                sync_mis.append(float(s_mis[both].mean().cpu()))
            if out.get('v_spatial_attn') is not None:
                a = torch.nn.functional.normalize(out['v_spatial_attn'].float(), p=2, dim=-1)
                g = torch.matmul(a, a.transpose(-1, -2))
                k = g.shape[-1]
                off = (g.sum(dim=(-1, -2)) - k) / (k * (k - 1))
                spatial_overlaps.append(float(off[vm].mean().cpu()))
    res = (np.concatenate(feats, 0), np.concatenate(labels, 0))
    if not check_explain:
        return res
    diag = dict(
        av_sync_real=float(np.mean(sync_real)) if sync_real else float('nan'),
        av_sync_mismatch=float(np.mean(sync_mis)) if sync_mis else float('nan'),
        av_sync_gap=(float(np.mean(sync_real) - np.mean(sync_mis))) if sync_real else float('nan'),
        spatial_query_cos=float(np.mean(spatial_overlaps)) if spatial_overlaps else float('nan'),
    )
    return res, diag


def run_probe(checkpoint_path, csv_path, label_column, task='classification', num_class=8, batch_size=32, max_batches=40):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    cfg = ckpt['config']
    data_cfg = dict(
        datasets=[csv_path], datasets_weights=[1], task=task, label_column=label_column, num_class=num_class,
        batch_size=batch_size, num_workers=4, sample_rate=16000, short_policy='zero_pad', minimum_seconds=0.1,
        global_seconds=6.0, video_fps=8, video_frames_global=48, video_global_size=112, normalize_audio=True,
        group_by_lengths=False, short_video_full_frames=True, on_decode_error='skip',
        sync=dict(strict=True, require_same_source_id=True, require_same_start=True, require_same_duration=True,
                  duration_tolerance_seconds=0.5, duration_tolerance_frames=2, offset_tolerance_seconds=0.1, on_mismatch='error'),
    )
    va = build_va_lejepa(cfg['model'], data_cfg, initialize=False).to(device)
    load_checkpoint(checkpoint_path, va)
    va.eval()

    tr_ds, va_ds = AVCSVDataset(data_cfg, 0, False), AVCSVDataset(data_cfg, 1, False)
    tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=False, num_workers=4, collate_fn=collate_va_lejepa)
    va_ld = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=4, collate_fn=collate_va_lejepa)

    report = {'checkpoint': str(checkpoint_path), 'csv': csv_path, 'label': label_column}
    for tag, dm in (('av', None), ('v_only', 'v_only'), ('a_only', 'a_only')):
        (x_tr, y_tr) = _extract_features(va, tr_ld, device, max_batches=max_batches, drop_mode=dm)
        if tag == 'av':
            (x_va, y_va), diag = _extract_features(va, va_ld, device, max_batches=max_batches, drop_mode=dm, check_explain=True)
            report.update(diag)
        else:
            (x_va, y_va) = _extract_features(va, va_ld, device, max_batches=max_batches, drop_mode=dm)
        if task == 'classification':
            pred = _ridge_fit_predict(x_tr, y_tr, x_va, is_clf=True)
            report[f'{tag}_f1'] = _macro_f1(y_va, pred)
        else:
            pred = _ridge_fit_predict(x_tr, y_tr, x_va, is_clf=False)
            report[f'{tag}_mae'] = float(np.abs(pred - y_va).mean())
            report[f'{tag}_pred_std'] = float(np.std(pred))
    if task == 'classification':
        report['synergy_f1'] = report['av_f1'] - max(report['v_only_f1'], report['a_only_f1'])
    else:
        report['synergy_mae'] = min(report['v_only_mae'], report['a_only_mae']) - report['av_mae']
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True)
    parser.add_argument('--csv', default='DATASET/splits-0901/csvs/2_RAVDESS_SV.csv')
    parser.add_argument('--label', default='emotion')
    parser.add_argument('--task', default='classification')
    parser.add_argument('--num-class', type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(run_probe(args.ckpt, args.csv, args.label, args.task, args.num_class), indent=2))
