"""Weighted group distributed sampler with repeat caps and optional split=1 exclusion."""
import csv
import hashlib
import logging
import math
import os
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from torch.utils.data import Sampler
from datasets.common.paths import dataset_roots

LOGGER = logging.getLogger(__name__)

# Stage-2 balanced weights (downstream 50% / general 50%) from proposal Section 4.2.
DEFAULT_DATASET_WEIGHTS = {
    'MER242526': 0.135,
    'MER2023': 0.095,
    'EmotionTalk': 0.040,
    'IEMOCAP': 0.023,
    'CREMA-D': 0.019,
    'RAVDESS': 0.008,
    'Clinical': 0.172,
    'AVEC2014': 0.008,
    'CNS-AV': 0.080,
    'CNCVS1': 0.060,
    'CNCVS2': 0.065,
    'HDTF': 0.015,
    'VoxCeleb': 0.180,
    'CNCVS3': 0.100,
}


def classify_dataset_name(video_path):
    p = video_path
    if 'MER2023' in p:
        return 'MER2023'
    if 'MER2024' in p or 'MER2025' in p or 'MER2026' in p:
        return 'MER242526'
    if 'EmotionTalk' in p:
        return 'EmotionTalk'
    if 'IEMOCAP' in p:
        return 'IEMOCAP'
    if 'CREMA-D' in p:
        return 'CREMA-D'
    if 'RAVDESS' in p:
        return 'RAVDESS'
    if 'AVEC2014' in p:
        return 'AVEC2014'
    if '临床' in p:
        return 'Clinical'
    if 'CNC-AV' in p or 'CNS-AV' in p:
        return 'CNS-AV'
    if 'CNCVS1' in p:
        return 'CNCVS1'
    if 'CNCVS2' in p:
        return 'CNCVS2'
    if 'CNCVS3' in p:
        return 'CNCVS3'
    if 'HDTF' in p:
        return 'HDTF'
    if 'voxceleb' in p.lower():
        return 'VoxCeleb'
    return 'Other'


def _clinical_subject_id(video_path):
    stem = Path(video_path).stem
    return re.sub(r'-s\d+$', '', stem)


def _collect_split1_paths(csv_dir, clinical_only_cols=None):
    excluded = set()
    root = Path(csv_dir)
    if not root.is_dir():
        return excluded
    roots = dataset_roots()
    for csv_path in sorted(root.glob('*.csv')):
        ds_root = roots.get(str(csv_path.expanduser().resolve()))
        with csv_path.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            split_cols = [c for c in (reader.fieldnames or []) if c == 'split' or c.endswith('_split')]
            if clinical_only_cols and '私有临床' in csv_path.name:
                split_cols = [c for c in split_cols if c in clinical_only_cols]
            if not split_cols or 'video_path' not in (reader.fieldnames or []):
                continue
            for row in reader:
                if any((row.get(c) or '').strip() == '1' for c in split_cols):
                    vp = (row.get('video_path') or '').strip()
                    if not vp:
                        continue
                    if os.path.isabs(vp):
                        excluded.add(os.path.normpath(vp))
                    elif ds_root:
                        excluded.add(os.path.normpath(os.path.join(ds_root, vp)))
                    else:
                        excluded.add(os.path.normpath(vp))
    return excluded


def _apply_repeat_caps(counts, caps, probs, total_size):
    """Water-fill cap per-bucket sample counts and redistribute surplus to uncapped buckets."""
    capped = np.minimum(counts.astype(np.int64, copy=True), caps)
    surplus = int(total_size - capped.sum())
    while surplus > 0:
        headroom = caps - capped
        open_mask = headroom > 0
        if not np.any(open_mask):
            break
        w = np.where(open_mask, probs, 0.0)
        w = w / w.sum() if w.sum() > 0 else open_mask.astype(np.float64) / open_mask.sum()
        add = np.floor(w * surplus).astype(np.int64)
        add = np.minimum(add, headroom)
        if add.sum() == 0:
            # Hand out remaining 1-by-1 in descending weight order.
            for idx in np.argsort(-w):
                if surplus <= 0:
                    break
                if headroom[idx] > 0:
                    add[idx] += 1
                    surplus -= 1
            capped += add
            break
        capped += add
        surplus = int(total_size - capped.sum())
    return capped


class WeightedGroupDistributedSampler(Sampler):
    """Deterministic per-rank weighted group sampler over IndexedManifest rows."""

    def __init__(self, dataset, num_replicas=1, rank=0, seed=0, cfg=None, path_key='video_path'):
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.epoch = 0
        self.start_index = 0
        self.path_key = str(path_key)
        cfg = cfg or {}

        self.samples_per_epoch = int(cfg.get('samples_per_epoch', 640000))
        self.max_repeats_per_epoch = float(cfg.get('max_repeats_per_epoch', 25.0))
        weights_cfg = dict(DEFAULT_DATASET_WEIGHTS)
        weights_cfg.update({k: float(v) for k, v in (cfg.get('dataset_weights') or {}).items()})
        exclude_split1 = bool(cfg.get('exclude_split1', False))
        split_csv_dir = str(cfg.get('split_csv_dir', 'DATASET/splits-0901/csvs'))
        cache_dir = Path(cfg.get('cache_dir', 'ai_cache'))
        cache_dir.mkdir(parents=True, exist_ok=True)
        index_key = getattr(getattr(dataset, 'rows', None), 'directory', Path('manifest')).name
        clinical_cols = sorted(set(cfg.get('exclude_clinical_split_cols') or []))
        cache_sig = hashlib.sha1(repr((
            'v2', self.path_key, exclude_split1, clinical_cols, str(Path(split_csv_dir).expanduser().resolve()),
        )).encode('utf-8')).hexdigest()[:10]
        cache_file = cache_dir / f'va_group_buckets_{index_key}_{cache_sig}.pkl'

        import json
        import pickle
        if cache_file.is_file():
            with cache_file.open('rb') as f:
                cached = pickle.load(f)
            self.buckets = cached['buckets']
            self.clinical_subjects = cached['clinical_subjects']
            excluded_cnt = cached['excluded_cnt']
        else:
            excluded_paths = _collect_split1_paths(split_csv_dir, set(clinical_cols) or None) if exclude_split1 else set()
            buckets = defaultdict(list)
            clinical_subjects = defaultdict(list)
            excluded_cnt = 0
            jsonl_path = getattr(dataset.rows, 'directory', None)
            if jsonl_path is not None and (jsonl_path / 'records.jsonl').is_file():
                needle = f'["{self.path_key}", "'
                nlen = len(needle)
                with (jsonl_path / 'records.jsonl').open('r', encoding='utf-8') as f:
                    for idx, line in enumerate(f):
                        # Fast string extraction avoids json.loads overhead across 2.7M lines.
                        pos = line.find(needle)
                        if pos >= 0:
                            start = pos + nlen
                            end = line.find('"', start)
                            vp = line[start:end]
                        else:
                            vp = dict(json.loads(line))[self.path_key]
                        if excluded_paths and os.path.normpath(vp) in excluded_paths:
                            excluded_cnt += 1
                            continue
                        name = classify_dataset_name(vp)
                        buckets[name].append(idx)
                        if name == 'Clinical':
                            clinical_subjects[_clinical_subject_id(vp)].append(idx)
            else:
                for idx in range(len(dataset.rows)):
                    vp = dataset.rows[idx][self.path_key]
                    if excluded_paths and os.path.normpath(vp) in excluded_paths:
                        excluded_cnt += 1
                        continue
                    name = classify_dataset_name(vp)
                    buckets[name].append(idx)
                    if name == 'Clinical':
                        clinical_subjects[_clinical_subject_id(vp)].append(idx)

            self.buckets = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items() if v}
            self.clinical_subjects = [np.asarray(v, dtype=np.int64) for v in clinical_subjects.values() if v]
            if self.rank == 0:
                tmp = cache_file.with_name(f'{cache_file.name}.tmp.{os.getpid()}')
                with tmp.open('wb') as f:
                    pickle.dump({'buckets': self.buckets, 'clinical_subjects': self.clinical_subjects, 'excluded_cnt': excluded_cnt}, f)
                os.replace(tmp, cache_file)
        self.names = [k for k in self.buckets if weights_cfg.get(k, 0.0) > 0]
        self.valid_indices = (
            np.concatenate([self.buckets[k] for k in self.names]) if self.names else np.empty(0, dtype=np.int64)
        )
        raw_w = np.asarray([weights_cfg[k] for k in self.names], dtype=np.float64)
        self.probs = raw_w / raw_w.sum()
        self.num_samples = int(math.ceil(self.samples_per_epoch / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas

        if self.rank == 0:
            summary = ', '.join(f'{n}:{len(self.buckets[n])}({p*100:.1f}%)' for n, p in zip(self.names, self.probs))
            LOGGER.info('WeightedGroupSampler ready (exclude_split1=%s, dropped=%d): %s', exclude_split1, excluded_cnt, summary)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def set_start_index(self, start_index):
        self.start_index = max(0, int(start_index))

    def __len__(self):
        return max(0, self.num_samples - self.start_index)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch * 1009)
        counts = rng.multinomial(self.total_size, self.probs)
        if self.max_repeats_per_epoch > 0:
            caps = np.asarray(
                [max(1, int(math.ceil(len(self.buckets[n]) * self.max_repeats_per_epoch))) for n in self.names],
                dtype=np.int64,
            )
            if int(caps.sum()) >= self.total_size:
                counts = _apply_repeat_caps(counts, caps, self.probs, self.total_size)
        chosen = []
        for name, cnt in zip(self.names, counts):
            if cnt <= 0:
                continue
            if name == 'Clinical' and self.clinical_subjects:
                # Subject-balanced sampling: uniformly pick subject, then pick clip.
                subj_ids = rng.integers(0, len(self.clinical_subjects), size=cnt)
                picks = np.fromiter(
                    (self.clinical_subjects[s][rng.integers(0, len(self.clinical_subjects[s]))] for s in subj_ids),
                    dtype=np.int64, count=cnt,
                )
            else:
                pool = self.buckets[name]
                if cnt <= len(pool):
                    picks = rng.choice(pool, size=cnt, replace=False)
                else:
                    reps = cnt // len(pool)
                    rem = cnt % len(pool)
                    parts = [rng.permutation(pool) for _ in range(reps)]
                    if rem:
                        parts.append(rng.choice(pool, size=rem, replace=False))
                    picks = np.concatenate(parts)
            chosen.append(picks)
        all_indices = np.concatenate(chosen)
        rng.shuffle(all_indices)
        rank_indices = all_indices[self.rank:self.total_size:self.num_replicas]
        if self.start_index > 0:
            rank_indices = rank_indices[self.start_index:]
        return iter(rank_indices.tolist())
