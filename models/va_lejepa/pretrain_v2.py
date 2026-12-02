"""VA-LeJEPA v2 pretraining: cross-modal/temporal Predictor, pre-encoder masking, EMA teacher, dual SIGReg, anchor & physical losses."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from models.video_lejepa.projector import Projector
from models.video_lejepa.sigreg import SIGReg
from models.video_lejepa.loss import embedding_statistics
from .fusion_base import sincos
from .fusion_v2 import _AttnBlock, _FFN
from .physical_priors import (
    extract_bin_prosody, compute_landmark_targets, compute_pixel_motion_energy, spatial_query_diversity_loss,
)


class MultimodalJEPAPredictor(nn.Module):
    """Narrow-bottleneck Transformer Predictor (d=512, depth=4) for A<->V token & Global-Local prediction."""

    def __init__(self, in_dim=768, pred_dim=512, out_dim=256, depth=4, nhead=8, num_latents=8):
        super().__init__()
        self.pred_dim = int(pred_dim)
        self.num_latents = int(num_latents)
        self.in_v = nn.Linear(in_dim, pred_dim)
        self.in_a = nn.Linear(in_dim, pred_dim)
        self.in_m = nn.Linear(in_dim, pred_dim)
        self.mod_emb = nn.Parameter(torch.randn(3, pred_dim) * 0.02)
        self.mask_q_v = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)
        self.mask_q_a = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)

        self.blocks = nn.ModuleList([
            nn.ModuleDict({'sa': _AttnBlock(pred_dim, nhead), 'ffn': _FFN(pred_dim, mult=4)})
            for _ in range(int(depth))
        ])
        self.norm = nn.LayerNorm(pred_dim)
        self.head_v = nn.Linear(pred_dim, out_dim)
        self.head_a = nn.Linear(pred_dim, out_dim)

        # Conditional Global <-> Local predictors conditioned on rel_span = (start_rel, end_rel, dur_rel).
        self.span_mlp = nn.Sequential(nn.Linear(3, pred_dim), nn.GELU(), nn.Linear(pred_dim, pred_dim))
        self.glob_queries = nn.Parameter(torch.randn(1, num_latents, pred_dim) * 0.02)
        self.loc_query = nn.Parameter(torch.randn(1, 1, pred_dim) * 0.02)
        self.gl_ca = _AttnBlock(pred_dim, nhead)
        self.gl_ffn = _FFN(pred_dim, mult=2)
        self.head_m = nn.Sequential(nn.LayerNorm(pred_dim), nn.Linear(pred_dim, out_dim))

    def predict_masked_tokens(self, ctx_v, ctx_a, ctx_m, bin_centers, v_masked, a_masked, v_pad, a_pad):
        batch, t_len, _ = ctx_v.shape
        t_emb = sincos(bin_centers, self.pred_dim, ctx_v.dtype)

        v = self.in_v(ctx_v)
        v = torch.where(v_masked[..., None], self.mask_q_v.expand(batch, t_len, -1).to(v.dtype), v)
        v = v + self.mod_emb[0] + t_emb

        a = self.in_a(ctx_a)
        a = torch.where(a_masked[..., None], self.mask_q_a.expand(batch, t_len, -1).to(a.dtype), a)
        a = a + self.mod_emb[1] + t_emb

        m = self.in_m(ctx_m) + self.mod_emb[2]
        seq = torch.cat((m, v, a), dim=1)
        m_pad = torch.zeros(batch, self.num_latents, dtype=torch.bool, device=ctx_v.device)
        key_mask = torch.cat((m_pad, v_pad, a_pad), dim=1)

        for blk in self.blocks:
            seq = seq + blk['sa'](seq, key_mask=key_mask)
            seq = seq + blk['ffn'](seq)
        seq = self.norm(seq)
        v_out = seq[:, self.num_latents:self.num_latents + t_len]
        a_out = seq[:, self.num_latents + t_len:]
        return self.head_v(v_out), self.head_a(a_out)

    def predict_global_from_local(self, loc_latents, rel_span):
        cond = self.span_mlp(rel_span.to(loc_latents.dtype)).unsqueeze(1)
        kv = self.in_m(loc_latents) + cond
        q = self.glob_queries.expand(loc_latents.shape[0], -1, -1) + cond
        q = q + self.gl_ca(q, kv)
        q = q + self.gl_ffn(q)
        return self.head_m(q)  # [B, 8, out_dim]

    def predict_local_from_global(self, glob_latents, rel_span):
        cond = self.span_mlp(rel_span.to(glob_latents.dtype)).unsqueeze(1)
        kv = self.in_m(glob_latents)
        q = self.loc_query.expand(glob_latents.shape[0], -1, -1) + cond
        q = q + self.gl_ca(q, kv)
        q = q + self.gl_ffn(q)
        return self.head_m(q).squeeze(1)  # [B, out_dim]


def _sample_span_mask(valid_mask, weights, ratio_range, block_range=(4, 12)):
    """Sample contiguous span masks biased 50% by motion/VAD weights and 50% uniform."""
    batch, t_len = valid_mask.shape
    mask = torch.zeros_like(valid_mask)
    device = valid_mask.device
    for b in range(batch):
        valid_idx = torch.where(valid_mask[b])[0]
        n_valid = int(valid_idx.numel())
        if n_valid < 2:
            continue
        ratio = float(torch.empty(1).uniform_(*ratio_range))
        target = max(1, min(n_valid - 1, int(round(n_valid * ratio))))
        w = torch.ones(n_valid, device=device, dtype=torch.float32)
        if weights is not None:
            wb = weights[b, valid_idx].float().clamp_min(0.0)
            if wb.sum() > 1e-6:
                w = 0.5 + 0.5 * (wb / wb.mean().clamp_min(1e-6))
        probs = w / w.sum()
        covered = 0
        for _ in range(8):
            if covered >= target:
                break
            blk = int(torch.randint(block_range[0], block_range[1] + 1, (1,)).item())
            blk = min(blk, max(1, n_valid // 2))
            center = int(torch.multinomial(probs, 1).item())
            start = max(0, min(n_valid - blk, center - blk // 2))
            mask[b, valid_idx[start:start + blk]] = True
            covered = int(mask[b].sum().item())
        if covered >= n_valid:
            mask[b, valid_idx[0]] = False
    return mask


@torch.no_grad()
def sample_av_interleaved_mask(v_pad, a_bin_pad, assignment, v_weight=None, a_weight=None,
                               p_interleaved=0.55, p_drop_v=0.20, p_drop_a=0.20, span_ratio=(0.40, 0.55)):
    """Build non-leaking pre-encoder video/audio span masks & structured modality dropout."""
    batch, t_len = v_pad.shape
    device = v_pad.device
    v_valid = ~v_pad
    a_valid = ~a_bin_pad

    u = torch.rand(batch, device=device)
    interleaved = u < p_interleaved
    drop_v = (u >= p_interleaved) & (u < p_interleaved + p_drop_v)
    drop_a = (u >= p_interleaved + p_drop_v) & (u < p_interleaved + p_drop_v + p_drop_a)

    v_span = _sample_span_mask(v_valid, v_weight, span_ratio)
    # Anti-correlated audio span mask encourages cross-modal complementarity.
    a_pref = (~v_span).float() * 2.0 + 0.4
    if a_weight is not None:
        a_pref = a_pref * (0.4 + 0.6 * a_weight.float().clamp(0.0, 1.0))
    a_span = _sample_span_mask(a_valid, a_pref, span_ratio)

    v_frame_mask = v_span & interleaved[:, None]
    a_bin_mask = a_span & interleaved[:, None]
    v_masked_all = (v_frame_mask | drop_v[:, None]) & v_valid
    a_masked_all = (a_bin_mask | drop_a[:, None]) & a_valid

    # Map bin-level audio mask to 50Hz audio tokens BEFORE 95-wide conv & Transformers.
    t_a = assignment.shape[1]
    safe = assignment.clamp(0, t_len - 1)
    tok_masked = torch.gather(a_masked_all, 1, safe) & (assignment >= 0)
    pre_audio_token_mask = tok_masked | drop_a[:, None].expand(batch, t_a)

    return dict(
        v_frame_mask=v_frame_mask,
        a_bin_mask=a_bin_mask,
        drop_v=drop_v,
        drop_a=drop_a,
        v_target_eval_mask=v_masked_all,
        a_target_eval_mask=a_masked_all,
        pre_audio_token_mask=pre_audio_token_mask,
    )


class GPUTeacherEMA:
    """Keep EMA state in FP32 while the target forward can use autocast."""

    def __init__(self, model, decay_start=0.996, decay_end=0.9995):
        self.decay_start = float(decay_start)
        self.decay_end = float(decay_end)
        self.teacher = copy.deepcopy(model).float()
        self.teacher.eval()
        self.teacher.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step, total_steps):
        frac = min(1.0, max(0.0, step / max(1, total_steps)))
        tau = self.decay_end - 0.5 * (self.decay_end - self.decay_start) * (1.0 + math.cos(math.pi * frac))
        for p_t, p_s in zip(self.teacher.parameters(), model.parameters()):
            p_t.lerp_(p_s.float(), 1.0 - tau)

    def state_dict(self):
        return {'shadow': {k: v.detach().cpu() for k, v in self.teacher.state_dict().items()},
                'decay_start': self.decay_start, 'decay_end': self.decay_end}

    def load_state_dict(self, state):
        if isinstance(state, dict):
            sd = state.get('shadow', state.get('teacher'))
            if sd is not None:
                if len(self.teacher.loss_projectors) == 0:
                    sd = {k: v for k, v in sd.items() if not k.startswith('loss_projectors.')}
                self.teacher.load_state_dict(sd, strict=True)


class VALeJEPAV2Modules(nn.Module):
    """Pretraining-only modules (Predictor, target projectors, initial-encoder anchor adapters)."""

    def __init__(self, common_dim=768, proj_dim=256, pred_dim=512, pred_depth=4, num_latents=8,
                 v_layers=5, a_layers=5, enc_dim=1024, v_enc_dim=None, a_enc_dim=None):
        super().__init__()
        v_dim = int(enc_dim if v_enc_dim is None else v_enc_dim)
        a_dim = int(enc_dim if a_enc_dim is None else a_enc_dim)
        self.proj_dim = int(proj_dim)
        self.predictor = MultimodalJEPAPredictor(common_dim, pred_dim, proj_dim, depth=pred_depth, num_latents=num_latents)
        self.proj_v = Projector(common_dim, common_dim * 2, proj_dim, norm_layer=nn.LayerNorm)
        self.proj_a = Projector(common_dim, common_dim * 2, proj_dim, norm_layer=nn.LayerNorm)
        self.proj_m = Projector(common_dim, 2048, proj_dim, norm_layer=nn.LayerNorm)
        self.anchor_v = nn.ModuleList([nn.Linear(v_dim, v_dim, bias=False) for _ in range(v_layers)])
        self.anchor_a = nn.ModuleList([nn.Linear(a_dim, a_dim, bias=False) for _ in range(a_layers)])
        for m in list(self.anchor_v) + list(self.anchor_a):
            nn.init.eye_(m.weight)


class VABranchLossV2(nn.Module):
    """Unified VA-LeJEPA v2 loss: cross-modal token + Global-Local + dual SIGReg + anchor + physical priors."""

    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or {}
        sig_cfg = cfg.get('sigreg', {})
        self.sigreg_glob = SIGReg(knots=int(sig_cfg.get('knots', 17)), num_proj=int(sig_cfg.get('num_proj', 1024)), normalize_by_n=True)
        self.sigreg_tok = SIGReg(knots=int(sig_cfg.get('knots', 17)), num_proj=int(sig_cfg.get('num_proj', 1024)), normalize_by_n=True)
        self.w_gl = float(cfg.get('w_gl', 0.5))
        self.w_inv_m = float(cfg.get('w_inv_m', 0.10))
        self.w_inv_tok = float(cfg.get('w_inv_tok', 0.05))
        self.w_sig_glob = float(cfg.get('w_sig_glob', 0.05))
        self.w_sig_tok = float(cfg.get('w_sig_tok', 0.02))
        self.w_anc = float(cfg.get('w_anc', 0.20))
        self.w_geom = float(cfg.get('w_geom', 0.05))
        self.w_pros = float(cfg.get('w_pros', 0.05))
        self.w_div = float(cfg.get('w_div', 0.01))
        self.anc_alpha_a = float(cfg.get('anc_alpha_a', 1.0))
        self.anc_alpha_v = float(cfg.get('anc_alpha_v', 0.5))
        self.anc_beta_std = float(cfg.get('anc_beta_std', 0.5))

    @staticmethod
    def _r2(pred, target):
        if pred.numel() < 2:
            return torch.tensor(0.0, device=pred.device)
        var = target.var(dim=0, unbiased=False).mean()
        if var < 1e-8:
            return torch.tensor(0.0, device=pred.device)
        mse = (pred - target).square().mean()
        return (1.0 - mse / var).clamp(-1.0, 1.0)

    @staticmethod
    def _subsample_valid(tokens, valid_mask, k=16):
        flat = tokens[valid_mask]
        if flat.shape[0] == 0:
            return tokens.reshape(-1, tokens.shape[-1])[:1]
        max_n = min(flat.shape[0], tokens.shape[0] * k)
        if flat.shape[0] > max_n:
            idx = torch.randperm(flat.shape[0], device=flat.device)[:max_n]
            flat = flat[idx]
        return flat

    def _anchor_loss(self, anchor_pack):
        if anchor_pack is None:
            return None
        def _mod_loss(cur_layers, aligned_layers, init_layers):
            acc = 0.0
            for cur, aligned, ref in zip(cur_layers, aligned_layers, init_layers):
                c = cur.float()
                a = aligned.float()
                r = ref.detach().float()
                r_ln = F.layer_norm(r, (r.shape[-1],))
                cos_l = (1.0 - F.cosine_similarity(a, r_ln, dim=-1)).mean()
                std_ratio = (c.std(dim=-1) / r.std(dim=-1).clamp_min(1e-4) - 1.0).square().mean()
                acc = acc + cos_l + self.anc_beta_std * std_ratio
            return acc / max(1, len(cur_layers))

        la = _mod_loss(anchor_pack['cur_a'], anchor_pack['aligned_a'], anchor_pack['init_a'])
        lv = _mod_loss(anchor_pack['cur_v'], anchor_pack['aligned_v'], anchor_pack['init_v'])
        return self.anc_alpha_a * la + self.anc_alpha_v * lv

    def forward(self, out):
        with torch.autocast(out['pred_v'].device.type, enabled=False):
            mv = out['mask_spec']['v_target_eval_mask']
            ma = out['mask_spec']['a_target_eval_mask']
            zero = out['pred_v'].sum() * 0.0
            loss_v = F.smooth_l1_loss(out['pred_v'][mv].float(), out['target_v'][mv].float()) if mv.any() else zero
            loss_a = F.smooth_l1_loss(out['pred_a'][ma].float(), out['target_a'][ma].float()) if ma.any() else zero
            loss_cm_tok = loss_v + loss_a

            r2_v = self._r2(out['pred_v'][mv].detach().float(), out['target_v'][mv].detach().float()) if mv.any() else zero
            r2_a = self._r2(out['pred_a'][ma].detach().float(), out['target_a'][ma].detach().float()) if ma.any() else zero

            # Conditional Global-Local loss (skip clips shorter than 1.0s where global==local).
            loss_gl = zero
            gl_mask = out.get('gl_valid_mask')
            if out['pred_glob_from_loc'] and (gl_mask is None or gl_mask.any()):
                acc_gl = 0.0
                for p_g, p_l, t_l in zip(out['pred_glob_from_loc'], out['pred_loc_from_glob'], out['target_locs']):
                    if gl_mask is not None:
                        lg = F.smooth_l1_loss(p_g[gl_mask].float(), out['target_m'][gl_mask].float())
                        ll = F.smooth_l1_loss(p_l[gl_mask].float(), t_l[gl_mask].float())
                    else:
                        lg = F.smooth_l1_loss(p_g.float(), out['target_m'].float())
                        ll = F.smooth_l1_loss(p_l.float(), t_l.float())
                    acc_gl = acc_gl + 0.5 * (lg + ll)
                loss_gl = acc_gl / len(out['pred_glob_from_loc'])

            # Lightweight cross-view invariance on proj_m so it receives both invariance and SIGReg gradients.
            loss_inv_m = zero
            if self.w_inv_m > 0 and out['z_loc_m']:
                views_m = torch.stack(
                    [out['z_ctx_m'].mean(dim=1), *(z.mean(dim=1) for z in out['z_loc_m'])], dim=1,
                ).float()
                loss_inv_m = (views_m - views_m.mean(dim=1, keepdim=True)).square().mean()

            # Visible-token consistency on proj_v/proj_a so target projectors always receive invariance gradients.
            loss_inv_tok = zero
            if self.w_inv_tok > 0:
                vis_v = out['valid_masks']['video'] & (~mv)
                vis_a = out['valid_masks']['audio'] & (~ma)
                inv_parts = []
                if vis_v.any():
                    zv_ln = F.layer_norm(out['z_tok_v'][vis_v].float(), (out['z_tok_v'].shape[-1],))
                    inv_parts.append(F.smooth_l1_loss(zv_ln, out['target_v'][vis_v].float()))
                if vis_a.any():
                    za_ln = F.layer_norm(out['z_tok_a'][vis_a].float(), (out['z_tok_a'].shape[-1],))
                    inv_parts.append(F.smooth_l1_loss(za_ln, out['target_a'][vis_a].float()))
                if inv_parts:
                    loss_inv_tok = sum(inv_parts) / len(inv_parts)

            # Dual SIGReg (global multi-latent + frame-level V/A tokens).
            all_m = torch.cat([out['z_ctx_m'], *out['z_loc_m']], dim=1).float().permute(1, 0, 2)  # [V*8, B, D]
            loss_sig_glob = self.sigreg_glob(all_m)

            tok_v_sub = self._subsample_valid(out['z_tok_v'].float(), out['valid_masks']['video'], k=16)
            tok_a_sub = self._subsample_valid(out['z_tok_a'].float(), out['valid_masks']['audio'], k=16)
            loss_sig_tok = 0.5 * (self.sigreg_tok(tok_v_sub.unsqueeze(0)) + self.sigreg_tok(tok_a_sub.unsqueeze(0)))

            # Anchor loss to frozen initial encoders (Stage 2+).
            loss_anc_val = self._anchor_loss(out.get('anchor_pack'))
            loss_anc = loss_anc_val if loss_anc_val is not None else zero

            # Physical interpretable auxiliary losses.
            lmk_m = out['lmk_valid'] & out['valid_masks']['video']
            loss_geom = F.smooth_l1_loss(out['face_geom_pred'][lmk_m].float(), out['face_geom_target'][lmk_m].float()) if (self.w_geom > 0 and lmk_m.any()) else zero
            r2_geom = self._r2(out['face_geom_pred'][lmk_m].detach().float(), out['face_geom_target'][lmk_m].detach().float()) if lmk_m.any() else zero

            va_m = out['valid_masks']['audio']
            loss_pros = F.smooth_l1_loss(out['prosody_pred'][va_m].float(), out['prosody_target'][va_m].float()) if (self.w_pros > 0 and va_m.any()) else zero
            r2_pros = self._r2(out['prosody_pred'][va_m].detach().float(), out['prosody_target'][va_m].detach().float()) if va_m.any() else zero

            loss_div = spatial_query_diversity_loss(out['v_spatial_attn'], out['valid_masks']['video']) if self.w_div > 0 else zero

            total = (
                loss_cm_tok
                + self.w_gl * loss_gl
                + self.w_inv_m * loss_inv_m
                + self.w_inv_tok * loss_inv_tok
                + self.w_sig_glob * loss_sig_glob
                + self.w_sig_tok * loss_sig_tok
                + self.w_anc * loss_anc
                + self.w_geom * loss_geom
                + self.w_pros * loss_pros
                + self.w_div * loss_div
            )
            stats_glob = embedding_statistics(all_m.detach())
            stats_tok = embedding_statistics(torch.cat((tok_v_sub.detach(), tok_a_sub.detach()), dim=0))

        return dict(
            loss=total, loss_cm_tok=loss_cm_tok, loss_cm_v=loss_v, loss_cm_a=loss_a,
            loss_gl=loss_gl, loss_inv_m=loss_inv_m, loss_inv_tok=loss_inv_tok,
            loss_sig_glob=loss_sig_glob, loss_sig_tok=loss_sig_tok,
            loss_anc=loss_anc, loss_geom=loss_geom, loss_pros=loss_pros, loss_div=loss_div,
            r2_cm_v=r2_v, r2_cm_a=r2_a, r2_geom=r2_geom, r2_pros=r2_pros,
            embedding_std=stats_glob['embedding_std'], rankme_pooled=stats_glob['rankme'],
            rankme_tok=stats_tok['rankme'],
        )
