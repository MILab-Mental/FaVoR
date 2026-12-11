"""Paired VA downstream training; shared metrics and task-label conventions."""
import csv
import logging
import random
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from app.pretrain_audio_lejepa.train import _state, _unwrap, _schedule, _append_csv
from app.pretrain_va_lejepa.train import _optimizer, _save_all, _restore_rng, _grad_norm, _record_skipped
from app.finetune_a.train import _criterion, _regression_metrics
from datasets.va_lejepa.finetune_dataset import AVCSVDataset
from datasets.va_lejepa.pair_filter import filter_paired_datasets
from datasets.va_lejepa.sync_preflight import prepare_sync_metadata, sync_preflight_path
from datasets.va_lejepa import collate_va_lejepa, to_device, synchronize_training_batch
from models.va_lejepa import build_va_lejepa, load_checkpoint
from models.va_lejepa.finetune import VAFinetuner
from utils.classification_metrics import (
    classification_metrics, multilabel_metrics, save_metric_curves, write_history_csv,
    save_best_reports, save_multilabel_best_reports, write_predictions_csv,
    write_multilabel_predictions_csv, write_regression_best_reports,
)
from datasets.common.instances import as_sentence_instances
from datasets.common.instances import sentence_identity
from utils.instance_evaluation import predict_instance_batch
from utils.early_stopping import early_stopping_patience
from utils.progress import progress_ncols

LOGGER = logging.getLogger(__name__)


def _configure_file_logging(folder, rank):
    log_path = (folder / ('train.log' if rank == 0 else f'train-rank{rank}.log')).resolve()
    for handler in list(LOGGER.handlers):
        if isinstance(handler, logging.FileHandler):
            if Path(handler.baseFilename).resolve() == log_path:
                break
            LOGGER.removeHandler(handler)
            handler.close()
    else:
        handler = logging.FileHandler(log_path, encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = rank == 0


class EvaluationSampler(Sampler):
    """Evaluate each sample exactly once, without DistributedSampler padding."""
    def __init__(self, dataset, rank, world):
        self.indices = list(range(rank, len(dataset), world))
    def __iter__(self):
        return iter(self.indices)
    def __len__(self):
        return len(self.indices)


def task_metrics(truth, logits, task, classes):
    if task == 'classification':
        metrics, matrix, predictions, probabilities = classification_metrics(truth, logits, classes)
        return metrics, predictions, probabilities, matrix
    if task == 'multi_label_classification':
        metrics, predictions, probabilities = multilabel_metrics(truth, logits, classes)
        return metrics, predictions, probabilities, None
    predictions = np.asarray(logits).reshape(-1)
    metrics = _regression_metrics(predictions, truth)
    if np.std(predictions) > 0 and np.std(truth) > 0:
        metrics['pearson'] = float(np.corrcoef(predictions, truth)[0, 1])
    else:
        metrics['pearson'] = float('nan')
    return metrics, predictions, predictions, None


def _loss(output, labels, criterion, task, branch_weight=0.0, target_norm=None):
    target = labels
    if task == 'regression' and target_norm is not None:
        mean, std = target_norm
        target = (labels.float() - mean) / std
    def compute(logits):
        return criterion(logits.squeeze(-1) if task == 'regression' else logits, target)
    main = compute(output['logits'])
    # Transformer aggregation uses branch supervision to make per-branch metrics meaningful.
    if branch_weight:
        main = main + branch_weight * sum(compute(logits) for logits in output['branches'].values()) / len(output['branches'])
    return main


class _AsymmetricLoss(torch.nn.Module):
    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05):
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip = float(gamma_neg), float(gamma_pos), float(clip)

    def forward(self, logits, targets):
        x = logits.float()
        y = targets.float()
        xs_pos = torch.sigmoid(x)
        xs_neg = 1.0 - xs_pos
        if self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)
        los_pos = y * torch.nn.functional.logsigmoid(x)
        los_neg = (1.0 - y) * xs_neg.clamp_min(1e-8).log()
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            with torch.no_grad():
                pt = xs_pos * y + xs_neg * (1.0 - y)
                gamma = self.gamma_pos * y + self.gamma_neg * (1.0 - y)
                weight = (1.0 - pt).pow(gamma)
            los_pos = los_pos * weight
            los_neg = los_neg * weight
        return -(los_pos + los_neg).mean()


class _HuberCCCLoss(torch.nn.Module):
    def __init__(self, beta=1.0, ccc_weight=0.5):
        super().__init__()
        self.beta, self.ccc_weight = float(beta), float(ccc_weight)

    def forward(self, pred, target):
        p = pred.float().reshape(-1)
        y = target.float().reshape(-1)
        huber = torch.nn.functional.smooth_l1_loss(p, y, beta=self.beta)
        if p.numel() < 2 or self.ccc_weight <= 0:
            return huber
        y_var = y.var(unbiased=False)
        if y_var < 1e-8:
            return huber
        p_mean, y_mean = p.mean(), y.mean()
        p_var = p.var(unbiased=False)
        cov = ((p - p_mean) * (y - y_mean)).mean()
        ccc = (2.0 * cov) / (p_var + y_var + (p_mean - y_mean).square() + 1e-8)
        return huber + self.ccc_weight * (1.0 - ccc)


def _va_criterion(task, opt, train_dataset, classes, device):
    all_loss = opt.get('loss', {}) or {}
    cfg = all_loss.get(task, all_loss) if isinstance(all_loss, dict) else {}
    cfg = cfg or {}
    name = str(cfg.get('name', '')).lower()
    if task == 'multi_label_classification' and name == 'asl':
        return _AsymmetricLoss(cfg.get('gamma_neg', 4.0), cfg.get('gamma_pos', 0.0), cfg.get('clip', 0.05))
    if task == 'regression' and name == 'huber_ccc':
        return _HuberCCCLoss(cfg.get('beta', 1.0), cfg.get('ccc_weight', 0.5))
    return _criterion(task, opt, train_dataset, classes, device)


def _llrd_optimizer(model, opt):
    llrd = float(opt.get('llrd', 1.0))
    if llrd >= 1.0:
        return _optimizer(model, opt)
    va = model.va if hasattr(model, 'va') else model
    v_depth = len(getattr(va.video_encoder, 'blocks', ())) or 24
    a_backbone = getattr(va.audio_encoder, 'backbone', va.audio_encoder)
    a_ctx_depth = len(getattr(getattr(a_backbone, 'context_encoder', None), 'layers', ())) or 8
    a_pre_depth = len(getattr(getattr(a_backbone, 'modality_context_encoder', None), 'layers', ())) or 4
    a_total_depth = a_ctx_depth + a_pre_depth
    lr_keys = {'video': 'lr_video_pretrained', 'audio': 'lr_audio_pretrained', 'new': 'lr_new', 'head': 'lr_head'}
    buckets = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        norm_name = name.removeprefix('va.')
        if norm_name.startswith('video_encoder.'):
            family = 'video'
            rest = norm_name.removeprefix('video_encoder.')
            if rest.startswith('blocks.'):
                idx = int(rest.split('.')[1])
                depth_exp = max(0, (v_depth - 1) - idx)
            elif rest.startswith('norm.'):
                depth_exp = 0
            else:
                depth_exp = v_depth
        elif norm_name.startswith('audio_encoder.'):
            family = 'audio'
            rest = norm_name.removeprefix('audio_encoder.backbone.')
            if rest.startswith('context_encoder.layers.'):
                idx = int(rest.split('.')[2])
                depth_exp = max(0, (a_ctx_depth - 1) - idx)
            elif rest.startswith('modality_context_encoder.layers.'):
                idx = int(rest.split('.')[2])
                depth_exp = max(0, (a_total_depth - 1) - idx)
            else:
                depth_exp = a_total_depth
        elif not name.startswith('va.') and hasattr(model, 'va'):
            family, depth_exp = 'head', 0
        else:
            family, depth_exp = 'new', 0
        no_decay = param.ndim <= 1 or 'norm' in name.lower() or name.endswith('bias')
        buckets.setdefault((family, depth_exp, no_decay), []).append(param)
    groups = []
    for (family, depth_exp, no_decay), params in sorted(buckets.items()):
        scale = llrd ** depth_exp
        base = float(opt.get(lr_keys[family], opt.get('lr_new', 1.5e-4))) * scale
        groups.append(dict(
            params=params, lr=base, base_lr=base,
            weight_decay=0.0 if no_decay else float(opt.get('weight_decay', 0.04)),
            group_name=f'{family}_d{depth_exp}' + ('_nd' if no_decay else '_d'),
            family=family,
        ))
    return torch.optim.AdamW(
        groups, betas=tuple(opt.get('betas', (0.9, 0.999))), eps=float(opt.get('eps', 1e-8)),
        fused=torch.cuda.is_available(),
    )


def _amp_config(meta, device):
    dtype_name = str(meta.get('dtype', 'bfloat16')).lower()
    amp_dtype = {'bfloat16': torch.bfloat16, 'bf16': torch.bfloat16,
                 'float16': torch.float16, 'fp16': torch.float16}.get(dtype_name, torch.float32)
    mixed = device.type == 'cuda' and amp_dtype != torch.float32
    return amp_dtype, mixed


def _schedule_finetune(optimizer, step, opt, unfreeze_step=0):
    _schedule(optimizer, step, opt)
    if unfreeze_step <= 0:
        return
    import math
    total = max(1, int(opt['total_steps']))
    backbone_warm = int(opt.get('backbone_warmup_steps', opt.get('warmup_steps', 0)))
    final_scale = float(opt.get('final_lr_scale', 0.01))
    for group in optimizer.param_groups:
        is_head_g = group.get('family') == 'head' or str(group.get('group_name', '')).startswith('head')
        if is_head_g:
            continue
        if step < unfreeze_step:
            group['lr'] = 0.0
            continue
        # Independent warmup + cosine decay starting at unfreeze_step (no double warmup).
        local_step = step - unfreeze_step
        local_total = max(1, total - unfreeze_step)
        if backbone_warm > 0 and local_step < backbone_warm:
            scale = (local_step + 1) / backbone_warm
        else:
            progress = min(1.0, (local_step - backbone_warm) / max(1, local_total - backbone_warm))
            scale = final_scale + 0.5 * (1.0 - final_scale) * (1.0 + math.cos(math.pi * progress))
        group['lr'] = group['base_lr'] * scale


def _denorm_logits(values, task, target_norm):
    if task != 'regression' or target_norm is None:
        return values
    mean, std = target_norm
    return values * std + mean


def _fit_train_logit_bias(train_truth, train_probabilities, task, classes):
    """Leak-free threshold calibration: fit optimal F1 thresholds strictly on train split."""
    probs = np.asarray(train_probabilities, dtype=np.float64)
    truth = np.asarray(train_truth)
    grid = np.linspace(0.15, 0.85, 15)

    def _f1_bin(y_true, y_pred):
        tp = float(np.sum((y_true == 1) & (y_pred == 1)))
        fp = float(np.sum((y_true == 0) & (y_pred == 1)))
        fn = float(np.sum((y_true == 1) & (y_pred == 0)))
        denom = 2.0 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0

    if task == 'classification' and classes == 2 and probs.ndim == 2 and probs.shape[1] == 2:
        y = (truth.reshape(-1) == 1).astype(np.int32)
        p1 = probs[:, 1]
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            pred = (p1 >= t).astype(np.int32)
            f1 = 0.5 * (_f1_bin(y, pred) + _f1_bin(1 - y, 1 - pred))
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        shift = -float(np.log(best_t / (1.0 - best_t)))
        return np.asarray([0.0, shift], dtype=np.float64)
    if task == 'multi_label_classification' and probs.ndim == 2:
        y_mat = truth.astype(np.int32)
        shifts = np.zeros(probs.shape[1], dtype=np.float64)
        for c in range(probs.shape[1]):
            yc, pc = y_mat[:, c], probs[:, c]
            best_t, best_f1 = 0.5, -1.0
            for t in grid:
                f1 = _f1_bin(yc, (pc >= t).astype(np.int32))
                if f1 > best_f1:
                    best_f1, best_t = f1, float(t)
            shifts[c] = -float(np.log(best_t / (1.0 - best_t)))
        return shifts
    return None


def _swap_ema_weights(raw, ema_state):
    backup = {}
    with torch.no_grad():
        for name, param in raw.named_parameters():
            if name in ema_state:
                backup[name] = param.data.detach().clone()
                param.data.copy_(ema_state[name].to(device=param.device, dtype=param.dtype))
    return backup


def _restore_ema_weights(raw, backup):
    with torch.no_grad():
        for name, param in raw.named_parameters():
            if name in backup:
                param.data.copy_(backup[name])


@torch.no_grad()
def evaluate(model, loader, device, task, classes, epoch_number=None, total_epochs=None,
             criterion=None, branch_weight=0.0, target_norm=None, amp_dtype=torch.bfloat16, mixed=False,
             logit_bias=None):
    model.eval()
    raw = _unwrap(model)
    records = []
    skipped = 0
    loss_total = torch.zeros(2, dtype=torch.float64, device=device)
    enabled, rank, world = _state()
    description = f'val {epoch_number}/{total_epochs}' if epoch_number is not None else 'val'
    for batch in tqdm(loader, disable=rank != 0, desc=description, ncols=progress_ncols()):
        skipped += len(batch.get('skipped_samples', []))
        if 'instance_samples' in batch:
            if not batch['instance_samples']:
                continue
            def _predict_window(window):
                with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                    return raw(to_device(window, device))
            output, labels, identities = predict_instance_batch(batch, _predict_window, task)
            if criterion is not None:
                loss_total += torch.tensor([float(_loss(output, labels.to(device), criterion, task, branch_weight, target_norm)) * len(labels),
                                            len(labels)], dtype=torch.float64, device=device)
            logits_cpu = _denorm_logits(output['logits'].float().cpu(), task, target_norm)
            branches_cpu = {mode: _denorm_logits(value.float().cpu(), task, target_norm) for mode, value in output['branches'].items()}
            for i, (sample, identity) in enumerate(zip(batch['instance_samples'], identities)):
                first = sample['sentences'][0]
                records.append(dict(pair_id=identity, video_path=identity, audio_path=sentence_identity(first['audio_path'])[0],
                    truth=labels[i].tolist(), logits=logits_cpu[i].tolist(),
                    branches={mode: value[i].tolist() for mode, value in branches_cpu.items()}))
            continue
        if 'global' not in batch:
            continue
        with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
            output = raw(to_device(batch, device))
        if criterion is not None:
            labels = batch['label'].to(device)
            loss_total += torch.tensor([float(_loss(output, labels, criterion, task, branch_weight, target_norm)) * len(labels),
                                        len(labels)], dtype=torch.float64, device=device)
        logits_cpu = _denorm_logits(output['logits'].float().cpu(), task, target_norm)
        branches_cpu = {mode: _denorm_logits(value.float().cpu(), task, target_norm) for mode, value in output['branches'].items()}
        for i, pair_id in enumerate(batch['pair_id']):
            records.append(dict(pair_id=pair_id, video_path=batch['video_path'][i], audio_path=batch['audio_path'][i],
                truth=batch['label'][i].cpu().tolist(), logits=logits_cpu[i].tolist(),
                branches={mode: value[i].tolist() for mode, value in branches_cpu.items()}))
    if skipped:
        LOGGER.warning('VA evaluation rank=%d skipped %d invalid pairs', rank, skipped)
    if enabled:
        dist.all_reduce(loss_total)
        gathered = [None] * world
        dist.all_gather_object(gathered, records)
        records = [r for shard in gathered for r in shard]
    if not records:
        raise ValueError('empty validation split')
    eval_logits = [r['logits'] for r in records]
    if logit_bias is not None:
        eval_logits = (np.asarray(eval_logits, dtype=np.float64) + logit_bias).tolist()
    metrics, predictions, probabilities, matrix = task_metrics([r['truth'] for r in records], eval_logits, task, classes)
    for mode in raw.va.enabled_modes:
        branch_metrics, _, _, _ = task_metrics([r['truth'] for r in records], [r['branches'][mode] for r in records], task, classes)
        metrics.update({f'{mode}_{key}': value for key, value in branch_metrics.items()})
    val_loss = float(loss_total[0] / loss_total[1]) if criterion is not None and loss_total[1] else float('nan')
    return metrics, records, predictions, probabilities, matrix, val_loss


def _epoch_summary(epoch, task, row, best):
    fields = [f'epoch={epoch}', f'train_loss={row["train_loss"]:.4f}', f'val_loss={row["val_loss"]:.4f}']
    if task == 'regression':
        for key in ('mae', 'rmse'):
            fields.extend((f'train_{key}={row[f"train_{key}"]:.4f}', f'val_{key}={row[f"val_{key}"]:.4f}'))
    elif task == 'multi_label_classification':
        fields.extend((f'train_subset_acc={row["train_accuracy"]:.4f}',
                       f'val_subset_acc={row["val_accuracy"]:.4f}',
                       f'train_f1={row["train_f1_macro"]:.4f}',
                       f'val_f1={row["val_f1_macro"]:.4f}',
                       f'val_hamming={row["val_hamming_loss"]:.4f}'))
    else:
        for key, name in (('accuracy', 'acc'), ('f1_macro', 'f1')):
            fields.extend((f'train_{name}={row[f"train_{key}"]:.4f}', f'val_{name}={row[f"val_{key}"]:.4f}'))
    fields.append(f'best={best:.4f}')
    return ' '.join(fields)


def _write_best_reports(logs_dir, epoch, task, classes, train_paths, train_truth, train_logits,
                        train_predictions, train_probabilities, records, metrics, predictions,
                        probabilities, matrix, val_loss, enabled_modes):
    val_paths = [record['video_path'] for record in records]
    val_truth = [record['truth'] for record in records]
    val_logits = np.asarray([record['logits'] for record in records])
    base_metrics = {key: value for key, value in metrics.items()
                    if not any(key.startswith(f'{mode}_') for mode in enabled_modes)}
    if task == 'classification':
        save_best_reports(logs_dir, epoch, base_metrics, matrix)
        write_predictions_csv(logs_dir / 'train_best_predict.csv', train_paths, train_truth,
                              train_predictions, train_logits, train_probabilities)
        write_predictions_csv(logs_dir / 'eval_best_predict.csv', val_paths, val_truth,
                              predictions, val_logits, probabilities)
    elif task == 'multi_label_classification':
        save_multilabel_best_reports(logs_dir, epoch, base_metrics, classes)
        write_multilabel_predictions_csv(logs_dir / 'train_best_predict.csv', train_paths, train_truth,
                                         train_predictions, train_logits, train_probabilities)
        write_multilabel_predictions_csv(logs_dir / 'eval_best_predict.csv', val_paths, val_truth,
                                         predictions, val_logits, probabilities)
    else:
        write_regression_best_reports(
            logs_dir, epoch, train_paths, train_truth, train_predictions,
            val_paths, val_truth, predictions,
            {key: val_loss if key == 'val_loss' else base_metrics[key.removeprefix('val_')]
             for key in ('val_loss', 'val_mse', 'val_mae', 'val_rmse', 'val_r2', 'val_adjusted_r2')})


def _initialize_va(model_cfg, data_cfg, cfg, resume=None, rank=0):
    path = cfg.get('pretrained_checkpoint')
    weight_source = str(cfg.get('pretrained_weight_source', 'model'))
    va = build_va_lejepa(model_cfg, data_cfg, initialize=not resume and not path and rank == 0)
    if not resume and path:
        load_checkpoint(path, va, allow_new_branches=True, weight_source=weight_source)
    elif not resume and rank == 0:
        LOGGER.info('VA finetune initialized from separate backbone checkpoints; fusion and task layers are newly initialized')
    return va


def main(args):
    distributed, rank, world = _state()
    data, cfg, opt = dict(args['data']), dict(args.get('finetune', {})), dict(args['optimization'])
    patience = early_stopping_patience(args)
    if 'instance_aggregator' in args['model']:
        cfg['instance_aggregator'] = args['model']['instance_aggregator']
    if int(data.get('num_sentence', 0)) > 0 and 'instance_aggregator' not in cfg:
        raise ValueError('data.num_sentence > 0 requires model.instance_aggregator')
    meta = args.get('meta', {})
    save_latest = bool(meta.get('save_latest', False))
    data['seed'] = int(meta.get('seed', 0))
    task = data.get('task', 'classification')
    classes = int(data.get('num_class', 2))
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
    (folder / 'logs').mkdir(parents=True, exist_ok=True)
    _configure_file_logging(folder, rank)
    resume = meta.get('read_checkpoint')
    if not resume and meta.get('auto_resume', True):
        latest, best = folder / 'latest.pt', folder / 'best.pt'
        if latest.is_file():
            resume = latest
        elif save_latest and best.is_file():
            resume = best
    LOGGER.info('VA finetune rank=%d/%d task=%s output=%s resume=%s pretrained_checkpoint=%s',
                rank, world, task, folder, resume, cfg.get('pretrained_checkpoint'))
    va = _initialize_va(args['model'], data, cfg, resume, rank)
    model = VAFinetuner(va, 1 if task == 'regression' else classes, cfg).to(device)
    if distributed:
        model = DDP(model, device_ids=[0] if device.type == 'cuda' else None, find_unused_parameters=True)
    raw = _unwrap(model)
    base_lr = float(opt.get('lr', opt.get('lr_head', .001)))
    for family, scale in (('video_pretrained', 'video'), ('audio_pretrained', 'audio'), ('new', 'fusion'), ('head', 'head')):
        opt['lr_' + family] = base_lr * float(cfg.get(scale + '_lr_scale', 1))
    optimizer = _llrd_optimizer(raw, opt)
    opt_params = [param for group in optimizer.param_groups for param in group['params']]
    amp_dtype, mixed = _amp_config(meta, device)
    scaler = torch.amp.GradScaler('cuda', enabled=(mixed and amp_dtype == torch.float16))
    train_dataset, val_dataset = AVCSVDataset(data, 0, True), AVCSVDataset(data, 1, False)
    filter_paired_datasets((('train', train_dataset), ('validation', val_dataset)),
                           folder / 'logs' / 'filtered_pairs.csv',
                           workers=int(data.get('sync_preflight_workers', 8)),
                           minimum_seconds=float(data.get('minimum_seconds', .1)))
    count = prepare_sync_metadata((train_dataset, val_dataset), data,
        sync_preflight_path(data, folder), rank=rank,
        workers=int(data.get('sync_preflight_workers', 8)))
    if rank == 0:
        LOGGER.info('VA sync preflight checked %d train/validation pairs', count)
    train_dataset = as_sentence_instances(train_dataset, data, 'audio-video', True)
    val_dataset = as_sentence_instances(val_dataset, data, 'audio-video', False)
    target_norm = None
    if task == 'regression' and bool(opt.get('normalize_target', False)):
        tr_vals = np.asarray(train_dataset.labels, dtype=np.float64)
        t_mean, t_std = float(tr_vals.mean()), float(max(tr_vals.std(), 1e-6))
        target_norm = (t_mean, t_std)
        if rank == 0:
            LOGGER.info('VA regression target Z-score enabled: mean=%.4f std=%.4f', t_mean, t_std)
    sampler = DistributedSampler(train_dataset, num_replicas=world, rank=rank, shuffle=True)
    def loader(dataset, sample):
        workers = int(data.get('num_workers', 4))
        extra = dict(persistent_workers=True, prefetch_factor=int(data.get('prefetch_factor', 4))) if workers > 0 else {}
        return DataLoader(dataset, sampler=sample, batch_size=int(data.get('batch_size', 1)),
            num_workers=workers, collate_fn=getattr(dataset, 'collate_fn', collate_va_lejepa),
            pin_memory=True, **extra)
    train_loader = loader(train_dataset, sampler)
    val_loader = loader(val_dataset, EvaluationSampler(val_dataset, rank, world))
    if not len(train_loader):
        raise ValueError('empty train loader')
    criterion = _va_criterion(task, opt, train_dataset, classes, device)
    branch_weight = float(cfg.get('branch_loss_weight', .1 if raw.strategy == 'transformer' else 0))
    epochs = int(opt.get('epochs', 20))
    if epochs < 1:
        raise ValueError('optimization.epochs must be positive')
    head_warmup_epochs = int(cfg.get('head_warmup_epochs', 0))
    unfreeze_step = head_warmup_epochs * len(train_loader)
    opt['total_steps'] = epochs * len(train_loader)
    if int(opt.get('warmup_steps', 0)) == 0 and float(opt.get('warmup_ratio', 0.0)) > 0:
        opt['warmup_steps'] = max(1, int(opt['total_steps'] * float(opt['warmup_ratio'])))
    ema_enabled = bool(cfg.get('ema_enabled', False))
    ema_decay = float(cfg.get('ema_decay', 0.99))
    threshold_tuning = bool(cfg.get('threshold_tuning', False))
    ema_state = None
    if ema_enabled:
        ema_state = {name: param.data.detach().float().clone()
                     for name, param in raw.named_parameters() if param.is_floating_point()}
        if rank == 0:
            LOGGER.info('VA finetune EMA enabled (decay=%.4f)', ema_decay)
    if threshold_tuning and rank == 0:
        LOGGER.info('VA finetune train-calibrated threshold_tuning enabled (leak-free)')
    base_req_grad = {name: param.requires_grad for name, param in raw.named_parameters()}
    step, start_epoch, best_score, stale, history = 0, 0, -float('inf'), 0, []
    if resume:
        checkpoint = load_checkpoint(resume, raw, optimizer, scaler)
        step, start_epoch = int(checkpoint['step']), int(checkpoint['epoch'])
        best_score, stale, history = checkpoint['best_score'], checkpoint.get('stale_epochs', 0), checkpoint.get('history', [])
        if checkpoint.get('target_norm') is not None:
            target_norm = tuple(checkpoint['target_norm'])
        if checkpoint.get('world_size', world) != world:
            raise ValueError('full resume requires unchanged world size')
        if checkpoint.get('rng_states'):
            _restore_rng(checkpoint['rng_states'][rank])
        if ema_state is not None:
            ema_state = {name: param.data.detach().float().clone()
                         for name, param in raw.named_parameters() if param.is_floating_point()}
    def _apply_freeze(freeze_backbone):
        for name, param in raw.named_parameters():
            is_head = (not name.startswith('va.'))
            param.requires_grad = base_req_grad[name] and (is_head if freeze_backbone else True)
        model.train()

    for epoch in range(start_epoch, epochs):
        if patience > 0 and stale >= patience:
            LOGGER.info("Early stopping: %d consecutive validation evaluations without improvement (patience=%d)", stale, patience)
            break
        backbone_frozen = step < unfreeze_step
        _apply_freeze(backbone_frozen)
        sampler.set_epoch(epoch)
        train_dataset.epoch = epoch
        running, count = 0., 0
        train_paths, train_truth, train_logits = [], [], []
        progress = tqdm(train_loader, disable=rank != 0,
                        desc=f'train {epoch + 1}/{epochs}', ncols=progress_ncols())
        for batch_index, batch in enumerate(progress):
            _record_skipped(folder / f'logs/skipped_pairs_rank{rank}.jsonl', batch, epoch, batch_index)
            batch, _ = synchronize_training_batch(batch, device)
            if batch is None:
                continue
            if backbone_frozen and step >= unfreeze_step:
                backbone_frozen = False
                _apply_freeze(False)
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            _schedule_finetune(optimizer, step, opt, unfreeze_step=unfreeze_step)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=mixed):
                output = model(batch)
                loss = _loss(output, batch['label'], criterion, task, branch_weight, target_norm)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite downstream loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norms = {key: float(_grad_norm(module.parameters())) for key, module in
                [('video_grad_norm', raw.va.video_encoder), ('audio_grad_norm', raw.va.audio_encoder), ('fusion_grad_norm', raw.va.fusion_adapters)]}
            torch.nn.utils.clip_grad_norm_(opt_params, float(opt.get('clip_grad_norm', 1)))
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                step += 1
                if ema_state is not None:
                    with torch.no_grad():
                        for name, param in raw.named_parameters():
                            if name in ema_state:
                                ema_state[name].lerp_(param.data.detach().float(), 1.0 - ema_decay)
            running += float(loss.detach()) * batch['label'].shape[0]
            count += batch['label'].shape[0]
            train_paths.extend(batch['video_path'])
            train_truth.extend(batch['label'].detach().cpu().tolist())
            train_logits.extend(_denorm_logits(output['logits'].detach().float().cpu(), task, target_norm).tolist())
            if rank == 0:
                progress.set_postfix(loss=f'{running / count:.4f}')
        if not count:
            raise RuntimeError(f'no usable VA training batches in epoch {epoch}')
        if distributed:
            gathered = [None] * world
            dist.all_gather_object(gathered, (train_paths, train_truth, train_logits))
            train_paths = [item for paths, _, _ in gathered for item in paths]
            train_truth = [item for _, truths, _ in gathered for item in truths]
            train_logits = [item for _, _, logits in gathered for item in logits]
            totals = torch.tensor([running, count], dtype=torch.float64, device=device)
            dist.all_reduce(totals)
            running, count = totals.tolist()
        train_metrics, train_predictions, train_probabilities, _ = task_metrics(
            train_truth, train_logits, task, classes)
        logit_bias = _fit_train_logit_bias(train_truth, train_probabilities, task, classes) if threshold_tuning else None
        ema_backup = _swap_ema_weights(raw, ema_state) if ema_state is not None else None
        try:
            metrics, records, predictions, probabilities, matrix, val_loss = evaluate(
                model, val_loader, device, task, classes, epoch + 1, epochs, criterion, branch_weight, target_norm,
                amp_dtype=amp_dtype, mixed=mixed, logit_bias=logit_bias)
            score_key = cfg.get('best_metric', 'mae' if task == 'regression' else 'f1_macro')
            score_sign = -1 if cfg.get('best_metric_mode', 'min' if task == 'regression' else 'max') == 'min' else 1
            score = metrics[score_key] * score_sign
            improved = score > best_score
            if improved:
                best_score, stale = score, 0
            else:
                stale += 1
            row = dict(epoch=epoch + 1, step=step, train_loss=running / max(count, 1), val_loss=val_loss,
                       train_samples=len(train_truth), val_samples=len(records),
                       lr=float(max(g['lr'] for g in optimizer.param_groups)),
                       weight_decay=float(max(g.get('weight_decay', 0.0) for g in optimizer.param_groups)), **norms,
                       **{f'train_{key}': value for key, value in train_metrics.items() if not key.startswith('class_')},
                       **{f'val_{key}': value for key, value in metrics.items() if not key.startswith('class_')})
            if matrix is not None:
                row.update({f'cm_{i}_{j}': int(matrix[i, j]) for i in range(classes) for j in range(classes)})
            if raw.strategy == 'separate_logits':
                row.update({f'branch_weight_{mode}': float(raw.branch_weights[i]) for i, mode in enumerate(raw.va.enabled_modes)})
            history.append(row)
            if rank == 0:
                # The shared writer handles older checkpoint rows with fewer columns.
                write_history_csv(history, folder / 'logs/history.csv')
                with (folder / 'logs/predictions.csv').open('w', newline='') as handle:
                    writer = csv.DictWriter(handle, fieldnames=['pair_id', 'video_path', 'audio_path', 'truth', 'prediction', 'probabilities', 'branch_logits'])
                    writer.writeheader()
                    for index, record in enumerate(records):
                        writer.writerow({**{k: record[k] for k in ('pair_id', 'video_path', 'audio_path', 'truth')},
                            'prediction': np.asarray(predictions[index]).tolist(), 'probabilities': np.asarray(probabilities[index]).tolist(),
                            'branch_logits': record['branches']})
                if matrix is not None:
                    np.savetxt(folder / 'logs/confusion_matrix.csv', matrix, fmt='%d', delimiter=',')
                if improved:
                    _write_best_reports(folder / 'logs', epoch + 1, task, classes,
                                        train_paths, train_truth, np.asarray(train_logits),
                                        train_predictions, train_probabilities, records, metrics,
                                        predictions, probabilities, matrix, val_loss, raw.va.enabled_modes)
                save_metric_curves(history, folder / 'logs/metrics_curves.png')
                LOGGER.info(_epoch_summary(epoch + 1, task, row, best_score * score_sign))
            extra = dict(best_score=best_score, stale_epochs=stale, history=history, stage='finetune', task=task,
                         target_norm=list(target_norm) if target_norm is not None else None)
            if improved:
                _save_all(folder / 'best.pt', model, optimizer, scaler, None, step, epoch + 1, args, 0, **extra)
        finally:
            if ema_backup is not None:
                _restore_ema_weights(raw, ema_backup)
        if save_latest:
            _save_all(folder / 'latest.pt', model, optimizer, scaler, None, step, epoch + 1, args, 0, **extra)
        if patience > 0 and stale >= patience:
            LOGGER.info("Early stopping: %d consecutive validation evaluations without improvement (patience=%d)", stale, patience)
            break
    if distributed:
        dist.barrier()
    return {'latest_checkpoint': folder / 'latest.pt' if save_latest else None,
            'best_checkpoint': folder / 'best.pt'}
