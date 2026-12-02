"""Bi-directional time-windowed cross-attention + shared bottleneck latent fusion."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .fusion_base import sincos


def _safe_mha(q_proj, k_proj, v_proj, o_proj, q_in, kv_in, nhead, key_mask=None, attn_bias=None):
    """Multi-head attention safe under all-masked keys (zero NaN in forward & backward)."""
    batch, lq, dim = q_in.shape
    lk = kv_in.shape[1]
    hd = dim // nhead
    q = q_proj(q_in).view(batch, lq, nhead, hd).transpose(1, 2)
    k = k_proj(kv_in).view(batch, lk, nhead, hd).transpose(1, 2)
    v = v_proj(kv_in).view(batch, lk, nhead, hd).transpose(1, 2)

    has_valid = None
    mask_bias = None
    if key_mask is not None:
        has_valid = (~key_mask).any(dim=-1)  # [B]
        safe_mask = key_mask.clone()
        safe_mask[:, 0] &= has_valid
        mask_bias = torch.zeros(batch, 1, 1, lk, device=q.device, dtype=q.dtype)
        mask_bias = mask_bias.masked_fill(safe_mask[:, None, None, :], -1e4)

    total_bias = mask_bias
    if attn_bias is not None:
        b = attn_bias.to(q.dtype)
        total_bias = b if total_bias is None else (total_bias + b)

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=total_bias)
    out = o_proj(out.transpose(1, 2).reshape(batch, lq, dim))
    if has_valid is not None:
        out = out * has_valid[:, None, None].to(out.dtype)
    return out


class _AttnBlock(nn.Module):
    def __init__(self, dim, nhead):
        super().__init__()
        self.nhead = nhead
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, q_in, kv_in=None, key_mask=None, attn_bias=None):
        qn = self.norm_q(q_in)
        kvn = qn if kv_in is None else self.norm_kv(kv_in)
        return _safe_mha(self.q, self.k, self.v, self.o, qn, kvn, self.nhead, key_mask=key_mask, attn_bias=attn_bias)


class _FFN(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * mult), nn.GELU(), nn.Linear(dim * mult, dim)
        )

    def forward(self, x):
        return self.net(x)


class BiCrossBottleneckBlock(nn.Module):
    """Single block: intra-modal SA -> time-biased bi-directional CA -> latent bottleneck -> FFN."""

    def __init__(self, dim, nhead, inject_back=False, init_scale=1e-2):
        super().__init__()
        self.inject_back = inject_back
        self.v_sa = _AttnBlock(dim, nhead)
        self.a_sa = _AttnBlock(dim, nhead)
        self.v2a_ca = _AttnBlock(dim, nhead)
        self.a2v_ca = _AttnBlock(dim, nhead)
        self.m_ca = _AttnBlock(dim, nhead)
        self.m_sa = _AttnBlock(dim, nhead)
        self.m_ffn = _FFN(dim)
        self.v_ffn = _FFN(dim)
        self.a_ffn = _FFN(dim)

        self.g_v2a = nn.Parameter(torch.full((dim,), init_scale))
        self.g_a2v = nn.Parameter(torch.full((dim,), init_scale))
        # Per-head learnable physical time decay alpha_h > 0 (via softplus).
        self.raw_alpha_v2a = nn.Parameter(torch.linspace(-1.0, 1.5, nhead))
        self.raw_alpha_a2v = nn.Parameter(torch.linspace(-1.0, 1.5, nhead))

        if inject_back:
            self.v_from_m = _AttnBlock(dim, nhead)
            self.a_from_m = _AttnBlock(dim, nhead)
            self.g_vm = nn.Parameter(torch.full((dim,), init_scale))
            self.g_am = nn.Parameter(torch.full((dim,), init_scale))

    def forward(self, v, a, m, v_mask, a_mask, dt_v2a):
        # 1. Intra-modal self-attention
        v = v + self.v_sa(v, key_mask=v_mask)
        a = a + self.a_sa(a, key_mask=a_mask)

        # 2. Time-windowed bi-directional cross-attention
        bias_v2a = -F.softplus(self.raw_alpha_v2a)[None, :, None, None] * dt_v2a[:, None, :, :]
        bias_a2v = -F.softplus(self.raw_alpha_a2v)[None, :, None, None] * dt_v2a.transpose(-1, -2)[:, None, :, :]
        v_new = v + self.g_v2a * self.v2a_ca(v, a, key_mask=a_mask, attn_bias=bias_v2a)
        a_new = a + self.g_a2v * self.a2v_ca(a, v, key_mask=v_mask, attn_bias=bias_a2v)
        v, a = v_new, a_new

        # 3. Shared latent bottleneck
        va = torch.cat((v, a), dim=1)
        va_mask = torch.cat((v_mask, a_mask), dim=1)
        m = m + self.m_ca(m, va, key_mask=va_mask)
        m = m + self.m_sa(m)
        m = m + self.m_ffn(m)

        if self.inject_back:
            v = v + self.g_vm * self.v_from_m(v, m)
            a = a + self.g_am * self.a_from_m(a, m)

        # 4. Intra-modal FFN
        v = v + self.v_ffn(v)
        a = a + self.a_ffn(a)
        return v, a, m


class BiCrossBottleneckFusion(nn.Module):
    """Multi-output VA fusion with AV synchrony/incongruence & physical auxiliary heads."""

    def __init__(self, common_dim=768, cfg=None):
        super().__init__()
        cfg = cfg or {}
        self.dim = int(common_dim)
        self.depth = int(cfg.get('depth', 4))
        self.nhead = int(cfg.get('nhead', 12))
        self.num_latents = int(cfg.get('num_latents', 8))
        self.use_av_sync = bool(cfg.get('use_av_sync', True))
        self.checkpointing = bool(cfg.get('gradient_checkpointing', True))

        self.mod_emb = nn.Parameter(torch.randn(2, self.dim) * 0.02)
        self.latents = nn.Parameter(torch.randn(1, self.num_latents, self.dim) * 0.02)

        if self.use_av_sync:
            self.sync_proj = nn.Linear(self.dim, 256)
            self.sync_mlp = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, self.dim))
            self.sync_gamma = nn.Parameter(torch.full((self.dim,), 0.05))

        self.blocks = nn.ModuleList([
            BiCrossBottleneckBlock(self.dim, self.nhead, inject_back=(i % 2 == 1))
            for i in range(self.depth)
        ])
        self.v_norm = nn.LayerNorm(self.dim)
        self.a_norm = nn.LayerNorm(self.dim)
        self.m_norm = nn.LayerNorm(self.dim)
        self.v_reduce = nn.Linear(self.dim, 1)
        self.a_reduce = nn.Linear(self.dim, 1)
        self.pool_gate = nn.Linear(self.dim, 1)
        # Zero-init so untrained pretrain/linear-probe pooled output equals exact uniform latent mean.
        nn.init.zeros_(self.pool_gate.weight)
        nn.init.zeros_(self.pool_gate.bias)

        # Lightweight linear physical heads (0 external dependency at inference).
        self.face_geom_head = nn.Linear(self.dim, 16)
        self.prosody_head = nn.Linear(self.dim, 6)

    def forward(self, v_queries, a_queries, bin_centers, v_mask, a_mask, v_bypass, a_bypass,
                v_spatial_attn=None, v_motion_map=None):
        """
        v_queries: [B, T, K_v, D], a_queries: [B, T, K_a, D],
        bin_centers: [B, T] (seconds), v_mask/a_mask: [B, T] (True=invalid/masked).
        """
        batch, temporal, kv, dim = v_queries.shape
        ka = a_queries.shape[2]
        time_emb = sincos(bin_centers, dim, v_queries.dtype)  # [B, T, D]

        v = v_queries + self.mod_emb[0] + time_emb[:, :, None, :]
        a = a_queries + self.mod_emb[1] + time_emb[:, :, None, :]

        # Frame-level AV synchrony & incongruence signal [s_t, d_t].
        both_valid = (~v_mask) & (~a_mask)  # [B, T]
        av_sync = torch.zeros(batch, temporal, device=v.device, dtype=torch.float32)
        m = self.latents.expand(batch, -1, -1)
        if self.use_av_sync:
            vp = self.sync_proj(v_bypass['frame'])
            ap = self.sync_proj(a_bypass['frame'])
            s_t = F.cosine_similarity(vp.float(), ap.float(), dim=-1).clamp(-1.0, 1.0)
            d_t = (F.layer_norm(vp.float(), (256,)) - F.layer_norm(ap.float(), (256,))).norm(dim=-1) / math.sqrt(256.0)
            av_sync = s_t.masked_fill(~both_valid, 0.0)
            sync_pair = torch.stack((s_t, d_t), dim=-1).masked_fill(~both_valid[..., None], 0.0).to(v.dtype)
            sync_emb = (self.sync_gamma * self.sync_mlp(sync_pair)) * both_valid[..., None].to(v.dtype)  # [B, T, D]
            v = v + sync_emb[:, :, None, :]
            a = a + sync_emb[:, :, None, :]
            sync_summary = (sync_emb * both_valid[..., None].to(v.dtype)).sum(1, keepdim=True) / both_valid.sum(1, keepdim=True).clamp_min(1).unsqueeze(-1).to(v.dtype)
            m = m + sync_summary

        v_seq = v.reshape(batch, temporal * kv, dim)
        a_seq = a.reshape(batch, temporal * ka, dim)
        v_seq_mask = v_mask[:, :, None].expand(batch, temporal, kv).reshape(batch, temporal * kv)
        a_seq_mask = a_mask[:, :, None].expand(batch, temporal, ka).reshape(batch, temporal * ka)
        v_seq = v_seq.masked_fill(v_seq_mask[..., None], 0.0)
        a_seq = a_seq.masked_fill(a_seq_mask[..., None], 0.0)

        t_v = bin_centers[:, :, None].expand(batch, temporal, kv).reshape(batch, temporal * kv)
        t_a = bin_centers[:, :, None].expand(batch, temporal, ka).reshape(batch, temporal * ka)
        dt_v2a = (t_v[:, :, None] - t_a[:, None, :]).abs().float()  # [B, T*K_v, T*K_a]

        for blk in self.blocks:
            if self.checkpointing and self.training and torch.is_grad_enabled():
                v_seq, a_seq, m = checkpoint(blk, v_seq, a_seq, m, v_seq_mask, a_seq_mask, dt_v2a, use_reentrant=False)
            else:
                v_seq, a_seq, m = blk(v_seq, a_seq, m, v_seq_mask, a_seq_mask, dt_v2a)

        v_q_out = self.v_norm(v_seq).reshape(batch, temporal, kv, dim).masked_fill(v_mask[:, :, None, None], 0.0)
        a_q_out = self.a_norm(a_seq).reshape(batch, temporal, ka, dim).masked_fill(a_mask[:, :, None, None], 0.0)
        m_out = self.m_norm(m)

        vw = self.v_reduce(v_q_out).float().softmax(dim=2).to(v_q_out.dtype)
        aw = self.a_reduce(a_q_out).float().softmax(dim=2).to(a_q_out.dtype)
        v_tok = (v_q_out * vw).sum(dim=2)
        a_tok = (a_q_out * aw).sum(dim=2)

        pw = self.pool_gate(m_out).float().softmax(dim=1).to(m_out.dtype)
        pooled = (m_out * pw).sum(dim=1)

        return dict(
            pooled=pooled,
            latents=m_out,
            video_tokens=v_tok,
            audio_tokens=a_tok,
            video_queries=v_q_out,
            audio_queries=a_q_out,
            unimodal_bypass={'v_seq': v_bypass['frame'], 'a_seq': a_bypass['frame']},
            valid_masks={'video': ~v_mask, 'audio': ~a_mask},
            bin_centers=bin_centers,
            face_geom_pred=self.face_geom_head(v_tok),
            prosody_pred=self.prosody_head(a_tok),
            av_sync=av_sync,
            v_spatial_attn=v_spatial_attn,
            v_motion_map=v_motion_map,
        )
