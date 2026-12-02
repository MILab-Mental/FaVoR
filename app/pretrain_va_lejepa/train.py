"""Step-based VA pretraining with shared encoders, DDP, AMP and full resume."""
import logging
import csv
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from app.pretrain_audio_lejepa.train import _state, _unwrap, _schedule, _reduce, _append_csv, _trim_history
from datasets.va_lejepa import make_va_lejepa_loader, to_device, synchronize_training_batch
from models.va_lejepa import build_va_lejepa, VABranchLoss, save_checkpoint, load_checkpoint
from models.va_lejepa.pretrain_v2 import VABranchLossV2, GPUTeacherEMA
from models.video_lejepa import ModelEMA, embedding_statistics
from utils.step_timing import StepTiming
from utils.pretrain_metric_eval import run_pretrain_metric_eval

LOGGER = logging.getLogger(__name__)


def _record_skipped(path, batch, epoch, batch_index):
    errors = batch.get('skipped_samples', [])
    if errors:
        with Path(path).open('a', encoding='utf-8') as handle:
            for error in errors:
                handle.write(json.dumps(dict(epoch=epoch, batch_index=batch_index, **error), ensure_ascii=False) + '\n')
    return len(errors)


def _optimizer(model, cfg):
    buckets = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        # Also handles finetune wrapper's va. prefix.
        normalized = name.removeprefix('va.')
        family = 'video' if normalized.startswith('video_encoder.') else 'audio' if normalized.startswith('audio_encoder.') else 'head' if not name.startswith('va.') and hasattr(model, 'va') else 'new'
        no_decay = parameter.ndim <= 1 or 'norm' in name.lower() or name.endswith('bias')
        buckets.setdefault((family, no_decay), []).append(parameter)
    lr_keys = {'video': 'lr_video_pretrained', 'audio': 'lr_audio_pretrained', 'new': 'lr_new', 'head': 'lr_head'}
    groups = []
    for (family, no_decay), parameters in buckets.items():
        lr = float(cfg.get(lr_keys[family], cfg.get('lr_new', 1.5e-4)))
        groups.append(dict(params=parameters, lr=lr, base_lr=lr, weight_decay=0 if no_decay else float(cfg.get('weight_decay', .04)),
                           group_name=family + ('_no_decay' if no_decay else '_decay')))
    return torch.optim.AdamW(
        groups, betas=tuple(cfg.get('betas', (.9, .98))), eps=float(cfg.get('eps', 1e-8)),
        fused=torch.cuda.is_available(),
    )


def _rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def _restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def _save_all(path, model, optimizer, scaler, ema, step, epoch, config, batch_offset, **extra):
    enabled, rank, world = _state()
    states = [None] * world
    local = _rng_state()
    if enabled:
        dist.all_gather_object(states, local)
    else:
        states[0] = local
    if rank == 0:
        save_checkpoint(path, model, optimizer, scaler, ema, step, epoch, config, rng_states=states,
                        batch_offset=batch_offset, world_size=world, **extra)


def _schedule_va(optimizer, step, cfg, freeze_until=0):
    _schedule(optimizer, step, cfg)
    if freeze_until <= 0:
        return
    enc_warmup = int(cfg.get('encoder_warmup_steps', cfg.get('warmup_steps', 0)))
    for group in optimizer.param_groups:
        gn = str(group.get('group_name', ''))
        is_enc = group.get('family') in {'video', 'audio'} or gn.startswith('video') or gn.startswith('audio')
        if not is_enc:
            continue
        if step < freeze_until:
            group['lr'] = 0.0
        elif enc_warmup > 0 and (step - freeze_until) < enc_warmup:
            group['lr'] *= (step - freeze_until + 1) / enc_warmup


def _grad_norm(parameters):
    grads = [p.grad.detach().float().norm().square() for p in parameters if p.grad is not None]
    return torch.stack(grads).sum().sqrt() if grads else torch.tensor(0.)


def _write_curves(path, output):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with Path(path).open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    fig, ax = plt.subplots(figsize=(9, 5))
    for key in rows[0]:
        if key == 'loss' or key.endswith('_loss') or key.startswith('loss_'):
            ax.plot([int(r['step']) for r in rows], [float(r[key]) for r in rows], label=key)
    ax.set(xlabel='optimizer step', ylabel='loss')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def main(args):
    distributed, rank, world = _state()
    meta, opt = args.get('meta', {}), args['optimization']
    profile_steps = int(meta.get('profile_steps', 0))
    if profile_steps < 0:
        raise ValueError('meta.profile_steps must be >= 0')
    total, accumulation = int(opt['total_steps']), int(opt.get('grad_accum_steps', 1))
    if total < 1 or accumulation < 1 or int(meta.get('save_every_steps', 5000)) < 0:
        raise ValueError('invalid step/accumulation/save configuration')
    seed = int(meta.get('seed', 0)) + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    folder = Path(args['folder'])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'logs').mkdir(exist_ok=True)
    history = folder / 'logs/history.csv'
    resume = meta.get('read_checkpoint') or (folder / 'latest.pt' if meta.get('auto_resume', True) and (folder / 'latest.pt').exists() else None)
    need_init_anchor = (
        args.get('model', {}).get('fusion', {}).get('bridge') == 'bicross_bottleneck'
        and float(args.get('loss', {}).get('w_anc', 0.0)) > 0
    )
    model = build_va_lejepa(
        args['model'], args['data'],
        initialize=(not resume or need_init_anchor) and (not distributed or rank == 0),
    ).to(device)
    is_v2 = (getattr(model, 'bridge', 'concat_transformer') == 'bicross_bottleneck')
    if distributed:
        # Broadcast before EMA initialization so every rank shadows identical weights.
        model = DDP(model, device_ids=[0] if device.type == 'cuda' else None, find_unused_parameters=is_v2)
    raw = _unwrap(model)
    if float(opt.get('llrd', 1.0)) < 1.0:
        from app.finetune_va.train import _llrd_optimizer
        optimizer = _llrd_optimizer(raw, opt)
    else:
        optimizer = _optimizer(raw, opt)
    dtype = str(meta.get('dtype', 'bfloat16'))
    mixed = device.type == 'cuda' and dtype in {'bfloat16', 'float16'}
    amp_dtype = torch.bfloat16 if dtype == 'bfloat16' else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=mixed and dtype == 'float16')
    ema_cfg = args.get('ema', {})
    loss_cfg = args.get('loss', {})
    pretrain_cfg = args.get('pretrain_v2', {})
    ema = None
    gpu_teacher = None
    init_encoders = None
    if is_v2:
        criterion = VABranchLossV2(loss_cfg).to(device)
        if ema_cfg.get('enabled', True):
            gpu_teacher = GPUTeacherEMA(
                raw, decay_start=float(ema_cfg.get('decay_start', 0.996)),
                decay_end=float(ema_cfg.get('decay_end', 0.9995)),
            )
        if float(loss_cfg.get('w_anc', 0.0)) > 0:
            import copy
            iv = copy.deepcopy(raw.video_encoder).eval().requires_grad_(False)
            ia = copy.deepcopy(raw.audio_encoder).eval().requires_grad_(False)
            if mixed:
                iv, ia = iv.to(dtype=amp_dtype), ia.to(dtype=amp_dtype)
            init_encoders = (iv, ia)
    else:
        ema = ModelEMA(raw, decay=float(ema_cfg.get('decay', .9999)), update_every=int(ema_cfg.get('update_every', 32)),
                       device=ema_cfg.get('device', 'cpu')) if ema_cfg.get('enabled', True) else None
        criterion = VABranchLoss(raw, loss_cfg).to(device)
    freeze_until = int(opt.get('freeze_encoders_until_step', 0))
    freeze_audio_cnn = bool(opt.get('freeze_audio_cnn', True))
    anchor_every = max(1, int(pretrain_cfg.get('anchor_every', 2)))
    base_req_grad = {name: param.requires_grad for name, param in raw.named_parameters()}
    opt_params = [param for group in optimizer.param_groups for param in group['params']]
    step = epoch = offset = 0
    pending_rng = None
    if resume:
        checkpoint = load_checkpoint(resume, raw, optimizer, scaler, ema)
        if gpu_teacher is not None:
            ema_blob = checkpoint.get('ema')
            if isinstance(ema_blob, dict) and ('shadow' in ema_blob or 'teacher' in ema_blob):
                gpu_teacher.load_state_dict(ema_blob)
            else:
                gpu_teacher.teacher.load_state_dict(raw.state_dict(), strict=True)
            gpu_teacher.teacher.eval().requires_grad_(False)
        if checkpoint.get('world_size', world) != world:
            raise ValueError('full resume requires unchanged world size')
        step, epoch, offset = int(checkpoint['step']), int(checkpoint['epoch']), int(checkpoint.get('batch_offset', 0))
        raw.initialization_report = checkpoint.get('initialization_report', {})
        pending_rng = checkpoint.get('rng_states', [None] * world)[rank]
        if rank == 0:
            _trim_history(history, step)
            _trim_history(folder / 'logs/data_skips.csv', step)
    if rank == 0 and history.exists() and history.stat().st_size:
        # Keep resumed histories readable after adding the timing column.
        with history.open(newline='', encoding='utf-8') as handle:
            reader = csv.DictReader(handle)
            fields, rows = list(reader.fieldnames), list(reader)
        if 'step_seconds' not in fields:
            fields.insert(fields.index('duration_delta'), 'step_seconds')
            with history.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    data_cfg = dict(args['data'])
    data_cfg['seed'] = int(meta.get('seed', 0))
    data_cfg.setdefault('audio_augmentation', args.get('audio_augmentation', {}))
    _, loader, sampler = make_va_lejepa_loader(data_cfg, rank, world)
    if not len(loader):
        raise ValueError('empty VA loader')
    if offset > len(loader):
        raise ValueError('resume batch_offset is outside current loader')
    model.train()
    optimizer.zero_grad(set_to_none=True)
    timing = StepTiming(device, enabled=profile_steps > 0)
    stop_step = min(total, step + profile_steps) if profile_steps else total
    timing_path = folder / f'logs/step_timing_rank{rank}.csv'
    profile_micros = profile_samples = 0
    if profile_steps and rank == 0:
        LOGGER.info('Step timing enabled: %d optimizer steps, synchronized CUDA phases; forward children overlap with forward. CSV: %s',
                    stop_step - step, folder / 'logs/step_timing_rank*.csv')
    micro = 0
    skipped_pairs = discarded_pairs = skipped_batches = 0
    skipped_report = folder / f'logs/skipped_pairs_rank{rank}.jsonl'
    started = time.perf_counter()
    while step < stop_step:
        sampler.set_epoch(epoch)
        loader.dataset.epoch = epoch
        fast_skip = offset > 0 and hasattr(sampler, 'set_start_index')
        if fast_skip:
            sampler.set_start_index(offset * int(data_cfg['batch_size']))
        elif hasattr(sampler, 'set_start_index'):
            sampler.set_start_index(0)
        attempted_batches = processed_batches = 0
        start_idx = offset if fast_skip else 0
        for batch_index, batch in enumerate(timing.batches(loader) if timing.enabled else loader, start=start_idx):
            if batch_index < offset:
                continue
            if pending_rng is not None:
                _restore_rng(pending_rng)
                pending_rng = None
            attempted_batches += 1
            skipped_pairs += _record_skipped(skipped_report, batch, epoch, batch_index)
            with timing.phase('batch_sync'):
                batch, discarded = synchronize_training_batch(batch, device)
            discarded_pairs += discarded
            if batch is None:
                skipped_batches += 1
                continue
            processed_batches += 1
            with timing.phase('to_device'):
                batch = to_device(batch, device)
            profile_micros += 1
            profile_samples += batch['global']['video'].shape[0]
            should_step = (micro + 1) % accumulation == 0
            sync = model.no_sync() if distributed and not should_step else nullcontext()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            encoders_frozen = is_v2 and step < freeze_until
            if is_v2:
                for name, param in raw.named_parameters():
                    if name.startswith('video_encoder.'):
                        param.requires_grad = base_req_grad[name] and (not encoders_frozen)
                    elif name.startswith('audio_encoder.'):
                        is_cnn = freeze_audio_cnn and name.startswith('audio_encoder.backbone.feature_extractor.')
                        param.requires_grad = base_req_grad[name] and (not encoders_frozen) and (not is_cnn)
                if encoders_frozen:
                    raw.video_encoder.eval()
                    raw.audio_encoder.eval()
                else:
                    if any(p.requires_grad for p in raw.video_encoder.parameters()):
                        raw.video_encoder.train()
                    else:
                        raw.video_encoder.eval()
                    if any(p.requires_grad for p in raw.audio_encoder.parameters()):
                        raw.audio_encoder.train()
                        if freeze_audio_cnn:
                            raw.audio_encoder.backbone.feature_extractor.eval()
                    else:
                        raw.audio_encoder.eval()
            use_anc = (init_encoders if (is_v2 and not encoders_frozen and init_encoders is not None and ((step + 1) % anchor_every == 0)) else None)
            with sync:
                with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                    with timing.phase('forward'):
                        if is_v2:
                            output = model(
                                batch, timing=timing if timing.enabled else None,
                                teacher_model=gpu_teacher.teacher if gpu_teacher is not None else None,
                                init_encoders=use_anc, pretrain_cfg=pretrain_cfg,
                            )
                        else:
                            output = model(batch, timing=timing) if timing.enabled else model(batch)
                    with timing.phase('loss'):
                        losses = criterion(output)
                forward_peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
                with timing.phase('loss_check'):
                    if not torch.isfinite(losses['loss']):
                        raise FloatingPointError('nonfinite VA loss')
                with timing.phase('backward'):
                    scaler.scale(losses['loss'] / accumulation).backward()
            backward_peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0
            micro += 1
            if not should_step:
                continue
            with timing.phase('grad_stats_clip'):
                _schedule_va(optimizer, step, opt, freeze_until=freeze_until if is_v2 else 0)
                scaler.unscale_(optimizer)
                norms = {family + '_grad_norm': _grad_norm(module.parameters()).to(device) for family, module in
                         [('video', raw.video_encoder), ('audio', raw.audio_encoder), ('fusion', raw.fusion_adapters)]}
                norms.update({mode + '_grad_norm': _grad_norm(raw.fusion_adapters[mode].parameters()).to(device) for mode in raw.enabled_modes})
                norm = torch.nn.utils.clip_grad_norm_(opt_params, float(opt.get('clip_grad_norm', 1)))
            with timing.phase('optimizer'):
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if scaler.get_scale() < old_scale:
                continue
            step += 1
            with timing.phase('ema'):
                if gpu_teacher is not None:
                    gpu_teacher.update(raw, step, total)
                elif ema:
                    ema.update(raw, step)
            with timing.phase('logging'):
                log_every = max(1, int(meta.get('log_every_steps', 50)))
                if step == 1 or step % log_every == 0 or step == total:
                    skip_summary = dict(step=step, epoch=epoch,
                        skipped_pairs=int(round(_reduce(torch.tensor(skipped_pairs, device=device)) * world)),
                        ddp_discarded_pairs=int(round(_reduce(torch.tensor(discarded_pairs, device=device)) * world)),
                        skipped_batches=skipped_batches)
                    row = dict(step=step, epoch=epoch, loss=_reduce(losses['loss']), grad_norm=_reduce(norm),
                               **{key: _reduce(value) for key, value in norms.items()})
                    if is_v2:
                        for key, val in losses.items():
                            if key != 'loss':
                                row[key] = _reduce(val)
                    else:
                        for mode, values in losses['branches'].items():
                            row.update({f'{mode}_{key}': _reduce(value) for key, value in values.items()})
                            embeddings = torch.cat((output[mode]['global'], output[mode]['local']), 1)
                            row.update({f'{mode}_{key}': _reduce(value) for key, value in embedding_statistics(embeddings.detach()).items()})
                    row.update({f'lr_{g["group_name"]}': g['lr'] for g in optimizer.param_groups})
                    step_seconds = time.perf_counter() - started
                    diagnostics = batch['sync_diagnostics']
                    row.update(step_seconds=step_seconds, duration_delta=max(d['duration_delta'] for d in diagnostics),
                               start_delta=max(d['start_delta'] for d in diagnostics),
                               max_frame_sampling_drift_seconds=max(d.get('max_frame_sampling_drift_seconds', 0) for d in diagnostics),
                               max_audio_boundary_rounding_seconds=max(d.get('max_audio_boundary_rounding_seconds', 0) for d in diagnostics),
                               repeat_ratio=sum(d['repeated'] for d in diagnostics) / len(diagnostics),
                               pad_ratio=sum(d['padded'] for d in diagnostics) / len(diagnostics),
                               forward_peak_bytes=forward_peak, backward_peak_bytes=backward_peak,
                               optimizer_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
                               samples_per_second=world * batch['global']['video'].shape[0] * accumulation / max(step_seconds, 1e-9))
                    if rank == 0:
                        _append_csv(history, row)
                        _append_csv(folder / 'logs/data_skips.csv', skip_summary)
                        if is_v2:
                            LOGGER.info(
                                'step=%d/%d loss=%.4f cmV=%.4f cmA=%.4f gl=%.4f invM=%.4f invT=%.4f sig=%.4f/%.4f anc=%.4f geom=%.4f pros=%.4f r2V=%.2f r2A=%.2f r2G=%.2f r2P=%.2f std=%.3f rnk=%.1f/%.1f clips/s=%.1f',
                                step, total, row['loss'], row['loss_cm_v'], row['loss_cm_a'], row['loss_gl'],
                                row.get('loss_inv_m', 0.0), row.get('loss_inv_tok', 0.0),
                                row['loss_sig_glob'], row['loss_sig_tok'], row['loss_anc'], row['loss_geom'], row['loss_pros'],
                                row['r2_cm_v'], row['r2_cm_a'], row['r2_geom'], row['r2_pros'],
                                row['embedding_std'], row['rankme_pooled'], row['rankme_tok'], row['samples_per_second'],
                            )
                        else:
                            modes = tuple(losses['branches'])
                            def branch_mean(metric):
                                return sum(row[f'{mode}_{metric}'] for mode in modes) / len(modes)
                            LOGGER.info(
                                'step=%d/%d loss=%.5f inv=%.5f sigreg=%.5f std=%.4f rank=%.2f lr=%.2e wd=%.3g grad=%.3f clips/s=%.2f',
                                step, total, row['loss'], branch_mean('invariance_loss'), branch_mean('sigreg_loss'),
                                branch_mean('embedding_std'), branch_mean('rankme'),
                                max(group['lr'] for group in optimizer.param_groups),
                                max(group['weight_decay'] for group in optimizer.param_groups),
                                row['grad_norm'], row['samples_per_second'])
            started = time.perf_counter()
            save_every = int(meta.get('save_every_steps', 5000))
            save_allowed = not profile_steps or meta.get('profile_save_checkpoint', False)
            if save_allowed and ((save_every and step % save_every == 0) or step == total):
                with timing.phase('checkpoint'):
                    ckpt_ema = gpu_teacher if (is_v2 and gpu_teacher is not None) else ema
                    _save_all(folder / 'latest.pt', model, optimizer, scaler, ckpt_ema, step, epoch, args, batch_index + 1)
                    if meta.get('save_intermediate_checkpoints', False):
                        _save_all(folder / f'step-{step}.pt', model, optimizer, scaler, ckpt_ema, step, epoch, args, batch_index + 1)
                    if rank == 0:
                        _write_curves(history, folder / 'logs/metrics_curves.png')
                run_pretrain_metric_eval(model, 'audio-video', args, folder, f'step-{step}', device, rank=rank, world_size=world)
            if timing.enabled:
                timing.report(timing_path, rank, step, epoch, profile_micros, profile_samples)
                timing.reset()
                profile_micros = profile_samples = 0
            if step >= stop_step:
                break
        if attempted_batches and not processed_batches:
            raise RuntimeError(f'no usable VA training batches in epoch {epoch}; see logs/skipped_pairs_rank*.jsonl')
        epoch += 1
        offset = 0
    if distributed:
        dist.barrier()
    return {'latest_checkpoint': folder / 'latest.pt' if not profile_steps or meta.get('profile_save_checkpoint', False) else None,
            'step': step}
