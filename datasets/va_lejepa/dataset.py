import os
import pickle
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from datasets.common.indexed_manifest import IndexedManifest
from .va_manifest import iter_manifest
from .av_time_sampler import AVTimeSampler
from .av_decoder import AVDecoder
from .transforms import AVTransforms
from .collate import collate_va_lejepa
from .group_sampler import WeightedGroupDistributedSampler


def _load_landmarks_for_indices(video_path, frame_indices, target_frames):
    """Load (target_frames, 68, 2) float32 landmarks from sibling landmark/*.pkl if present."""
    zeros = torch.zeros(target_frames, 68, 2, dtype=torch.float32)
    if '/videos/' in video_path:
        cand = video_path.replace('/videos/', '/landmark/', 1).rsplit('.', 1)[0] + '.pkl'
    elif '/cncvs2/' in video_path:
        cand = video_path.replace('/cncvs2/', '/landmark/', 1).rsplit('.', 1)[0] + '.pkl'
    else:
        return zeros, torch.tensor(False)
    if not os.path.exists(cand):
        return zeros, torch.tensor(False)
    try:
        with open(cand, 'rb') as handle:
            raw = pickle.load(handle)
        if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) < 1:
            return zeros, torch.tensor(False)
        idx = frame_indices.detach().cpu().numpy().clip(0, len(raw) - 1)
        out = np.zeros((target_frames, 68, 2), dtype=np.float32)
        valid_any = False
        for t, src_i in enumerate(idx[:target_frames]):
            item = raw[int(src_i)]
            if item is None:
                continue
            arr = np.asarray(item, dtype=np.float32)
            if arr.shape == (68, 2) and np.isfinite(arr).all():
                out[t] = arr
                valid_any = True
        if not valid_any:
            return zeros, torch.tensor(False)
        return torch.from_numpy(out), torch.tensor(True)
    except Exception:
        return zeros, torch.tensor(False)


class VALeJEPADataset(Dataset):
    def __init__(self, cfg, training=True, decoder_factory=AVDecoder):
        self.cfg = dict(cfg)
        self.training = training
        # Shared-memory scalar so persistent DataLoader workers observe epoch updates.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.on_decode_error = cfg.get('on_decode_error', 'error')
        if self.on_decode_error not in {'error', 'skip'}:
            raise ValueError('on_decode_error must be error or skip')
        manifests = cfg.get('datasets', cfg.get('manifests', []))
        if isinstance(manifests, str):
            manifests = [manifests]
        root = cfg.get('root')
        if root is not None:
            from pathlib import Path
            root = str(Path(root).expanduser().resolve())
        from pathlib import Path
        from datasets.common.paths import dataset_roots
        registered = dataset_roots()
        roots = {str(Path(path).expanduser().resolve()):
                 root or registered.get(str(Path(path).expanduser().resolve()))
                 for path in manifests}
        self.rows = IndexedManifest(manifests,
            lambda path: iter_manifest(path, root=roots[str(path)], source_pattern=cfg.get('source_pattern')),
            kind='va-lejepa', options=dict(roots=roots, source_pattern=cfg.get('source_pattern')),
            unique_key='pair_id')
        self.sampler = AVTimeSampler(
            cfg.get('global_seconds', 6), cfg.get('local_seconds', 2), cfg.get('local_views', 4), training,
            cfg.get('short_policy', 'zero_pad'), cfg.get('minimum_seconds', .1),
            adaptive_local=bool(cfg.get('adaptive_local', False)),
        )
        self.load_landmarks = bool(cfg.get('load_landmarks', False))
        fps = float(cfg.get('video_fps', 8))
        if any(abs(cfg.get(f'video_frames_{mode}', default) - cfg.get(f'{mode}_seconds', seconds) * fps) > 1e-6
               for mode, default, seconds in (('global', 48, 6), ('local', 16, 2))):
            raise ValueError('video frame counts must match paired interval duration times target FPS')
        self.transforms = AVTransforms(cfg, training)
        self.decoder_factory = decoder_factory

    @property
    def epoch(self):
        return int(self._epoch.item())

    @epoch.setter
    def epoch(self, value):
        self._epoch.fill_(int(value))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        random_state = random.getstate()
        seed = int(self.cfg.get('seed', 0)) + self.epoch * len(self.rows) + index
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                random.seed(seed)
                return self._load_pair(index)
        finally:
            random.setstate(random_state)

    def _load_pair(self, index):
        row = self.rows[index]
        try:
            decoder = self.decoder_factory(row, int(self.cfg.get('sample_rate', 16000)), self.cfg.get('sync', {}))
            global_interval, local_intervals = self.sampler(decoder.video_duration, decoder.audio_duration)
            global_view = self._decode_view(decoder, global_interval, local=False, video_path=row['video_path'])
            locals_ = [self._decode_view(decoder, interval, local=True, video_path=row['video_path']) for interval in local_intervals]
            all_views = [global_view, *locals_]
            diagnostics = dict(decoder.diagnostics,
                padded=any(bool(v['video_padding_mask'].any() or v['audio_padding_mask'].any()) for v in all_views),
                valid_global_seconds=global_interval[1] - global_interval[0],
                max_frame_sampling_drift_seconds=max(float(v.get('video_sampling_drift_seconds', 0)) for v in all_views),
                max_audio_boundary_rounding_seconds=max(float(v.get('audio_rounding_delta_seconds', torch.zeros(2)).abs().max()) for v in all_views))
            return {'global': global_view, 'local': locals_, **{k: row[k] for k in ('pair_id', 'source_id', 'video_path', 'audio_path')},
                    'sync_diagnostics': diagnostics}
        except Exception as error:
            if self.on_decode_error == 'skip':
                return {'decode_error': {**{key: row[key] for key in
                    ('pair_id', 'source_id', 'video_path', 'audio_path')},
                    'reason': f'{type(error).__name__}: {error}'}}
            raise RuntimeError(f'paired decode failed pair_id={row["pair_id"]} source_id={row["source_id"]}: {error}') from error

    def _decode_view(self, decoder, interval, local=False, video_path=''):
        import math
        import torch.nn.functional as F
        mode = 'local' if local else 'global'
        seconds = float(self.cfg.get(f'{mode}_seconds', 2 if local else 6))
        target_frames = int(self.cfg.get(f'video_frames_{mode}', 16 if local else 48))
        duration = interval[1] - interval[0]
        source_fps = float(getattr(decoder, 'fps', self.cfg.get('video_fps', 8)))
        use_source_fps = bool(self.cfg.get('short_video_full_frames', False)) and duration < seconds
        sampling_fps = source_fps if use_source_fps else min(float(self.cfg.get('video_fps', 8)), source_fps)
        frames = min(target_frames, max(1, math.floor(duration * sampling_fps + 1e-8)))
        view = self.transforms(decoder.decode(interval, frames), local=local)
        length = int(view['audio_lengths'])
        target_samples = round(seconds * int(self.cfg.get('sample_rate', 16000)))
        if length > target_samples:
            raise ValueError('decoded audio exceeds configured view length')
        view['video'] = F.pad(view['video'], (0, 0, 0, 0, 0, target_frames - frames))
        view['audio'] = F.pad(view['audio'], (0, target_samples - length))
        view['video_lengths'] = torch.tensor(frames)
        view['video_padding_mask'] = torch.arange(target_frames) >= frames
        view['audio_padding_mask'] = torch.arange(target_samples) >= length
        for key in ('video_frame_times', 'video_frame_indices'):
            view[key] = F.pad(view[key], (0, target_frames - frames))
        if self.load_landmarks and not local:
            lmk, has_lmk = _load_landmarks_for_indices(video_path, view['video_frame_indices'][:frames], target_frames)
            view['landmarks'] = lmk
            view['has_landmark'] = has_lmk
        if frames < target_frames:
            last_time = view['video_frame_times'][frames - 1]
            end_time = view['end_time'].to(dtype=view['video_frame_times'].dtype)
            remaining = target_frames - frames
            fractions = torch.arange(1, remaining + 1, dtype=last_time.dtype) / (remaining + 1)
            view['video_frame_times'][frames:] = last_time + (end_time - last_time) * fractions
        return view


def make_va_lejepa_loader(cfg, rank=0, world_size=1):
    dataset = VALeJEPADataset(cfg)
    group_cfg = cfg.get('group_sampling')
    if isinstance(group_cfg, dict) and group_cfg.get('enabled', False):
        sampler = WeightedGroupDistributedSampler(
            dataset, num_replicas=world_size, rank=rank, seed=int(cfg.get('seed', 0)), cfg=group_cfg,
        )
    else:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=int(cfg.get('seed', 0)))
    workers = int(cfg.get('num_workers', 4))
    extra = dict(persistent_workers=True, prefetch_factor=int(cfg.get('prefetch_factor', 4))) if workers > 0 else {}
    loader = DataLoader(dataset, batch_size=int(cfg.get('batch_size', 1)), sampler=sampler,
        num_workers=workers, pin_memory=True, drop_last=True, collate_fn=collate_va_lejepa, **extra)
    return dataset, loader, sampler
