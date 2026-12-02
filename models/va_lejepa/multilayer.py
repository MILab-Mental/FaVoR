"""Read-only multi-layer encoder taps and facial/audio query compressors."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .fusion_base import sincos
from .temporal_alignment import audio_token_times
from .temporal_types import TemporalTokenOutput
from .physical_priors import extract_waveform_soft_vad


def extract_video_multilayers(encoder, clips, out_layers):
    """Read-only multi-layer extraction via VisionTransformer.out_layers."""
    prev = encoder.out_layers
    try:
        encoder.out_layers = list(out_layers)
        outputs = encoder(clips, return_tokens=True)
    finally:
        encoder.out_layers = prev
    return outputs  # list of L tensors, each [B, 1 + T*S, D]


def extract_audio_multilayers(encoder, waveforms, lengths, out_layers, checkpointing=False, pre_mask=None):
    """Read-only multi-layer extraction from emotion2vec AudioBackbone.

    ``out_layers`` indexes ``[0=prenet, 1..8=context_encoder blocks]``.
    Optional ``pre_mask`` ([B, T_a] bool) zeroes audio tokens *after* CNN and
    *before* 95-wide conv positional encoding & Transformers (zero leakage).
    """
    backbone = encoder.backbone
    selected = tuple(int(i) for i in out_layers)

    def _run(waves, lens, mask_arg):
        tokens = backbone._project_waveform(waves)
        token_lens = backbone.token_lengths(lens)
        padding_mask = None
        if token_lens is not None:
            positions = torch.arange(tokens.shape[1], device=tokens.device)[None]
            padding_mask = positions >= token_lens[:, None]
        if mask_arg is not None:
            m = mask_arg[:, :tokens.shape[1]]
            tokens = tokens.masked_fill(m.unsqueeze(-1), 0.0)
            padding_mask = m if padding_mask is None else (padding_mask | m)
        tokens = tokens + backbone.relative_positional_encoder(tokens)
        from models.audio_jepa.emotion2vec import alibi_bias
        bias = alibi_bias(tokens.shape[0], tokens.shape[1], backbone.num_heads, dtype=torch.float32, device=tokens.device)
        scale = backbone.alibi_scale.clamp_min(0)
        if scale.shape[0] == 1:
            bias = bias * scale.squeeze(0).to(bias.dtype)
            scale = None
        if backbone.num_extra_tokens:
            tokens = torch.cat((backbone.extra_tokens.expand(tokens.shape[0], -1, -1), tokens), dim=1)
            if padding_mask is not None:
                padding_mask = F.pad(padding_mask, (backbone.num_extra_tokens, 0))
            bias = F.pad(bias, (backbone.num_extra_tokens, 0, backbone.num_extra_tokens, 0))
        prenet_out = backbone.modality_context_encoder(
            tokens, key_padding_mask=padding_mask, alibi_bias=bias, alibi_scale=scale, return_all_layers=False
        )
        _, ctx_layers, out_mask = backbone.encode_transformer(
            prenet_out, padding_mask, bias, scale,
            return_all_layers=True, remove_extra_tokens=False, return_block_outputs=True,
        )
        all_layers = [prenet_out, *ctx_layers]
        chosen = torch.stack([all_layers[idx] for idx in selected], dim=0)  # [L, B, extra+T_a, D]
        count = backbone.num_extra_tokens
        if out_mask is None:
            tok_mask = torch.zeros(prenet_out.shape[0], prenet_out.shape[1] - count, dtype=torch.bool, device=prenet_out.device)
        else:
            tok_mask = out_mask[:, count:]
        return chosen, tok_mask

    if checkpointing and encoder.training and torch.is_grad_enabled():
        if pre_mask is None:
            chosen, tok_mask = checkpoint(lambda w, l: _run(w, l, None), waveforms, lengths, use_reentrant=False)
        else:
            chosen, tok_mask = checkpoint(_run, waveforms, lengths, pre_mask, use_reentrant=False)
    else:
        chosen, tok_mask = _run(waveforms, lengths, pre_mask)
    return [chosen[i] for i in range(chosen.shape[0])], tok_mask


class LayerWeightedMix(nn.Module):
    """Per-layer LayerNorm followed by learnable softmax weighted sum."""

    def __init__(self, num_layers, dim):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_layers)])
        self.logits = nn.Parameter(torch.zeros(num_layers))

    def forward(self, layers):
        weights = self.logits.float().softmax(dim=0)
        mixed = None
        for i, (layer, norm) in enumerate(zip(layers, self.norms)):
            term = norm(layer) * weights[i].to(layer.dtype)
            mixed = term if mixed is None else (mixed + term)
        return mixed


class DynamicSpatialQueryCompressor(nn.Module):
    """Temporal delta + identity-centering residual + 2D-Gaussian-biased K_v spatial queries."""

    def __init__(self, in_dim=1024, out_dim=768, num_queries=4, nhead=8, use_dynamic_delta=True, use_spatial_prior=True):
        super().__init__()
        self.num_queries = int(num_queries)
        self.nhead = int(nhead)
        self.out_dim = int(out_dim)
        self.use_dynamic_delta = bool(use_dynamic_delta)
        self.use_spatial_prior = bool(use_spatial_prior)

        if self.use_dynamic_delta:
            self.delta_norm = nn.LayerNorm(in_dim)
            self.delta_proj = nn.Linear(in_dim, in_dim)
            self.center_norm = nn.LayerNorm(in_dim)
            self.center_proj = nn.Linear(in_dim, in_dim)
            self.gamma_delta = nn.Parameter(torch.full((in_dim,), 0.05))
            self.gamma_center = nn.Parameter(torch.full((in_dim,), 0.05))

        self.in_proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim))
        self.queries = nn.Parameter(torch.randn(1, self.num_queries, out_dim) * 0.02)
        self.q_proj = nn.Linear(out_dim, out_dim)
        self.k_proj = nn.Linear(out_dim, out_dim)
        self.v_proj = nn.Linear(out_dim, out_dim)
        self.o_proj = nn.Linear(out_dim, out_dim)
        self.norm1 = nn.LayerNorm(out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.ffn = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2), nn.GELU(), nn.Linear(out_dim * 2, out_dim)
        )
        self.frame_gate = nn.Linear(out_dim, 1)

        # Learnable 2D Gaussian spatial prior centers in [-1, 1]^2 (y, x):
        # upper face/brows, mid face/nose, lower face/mouth, global face.
        init_centers = torch.tensor([[-0.45, 0.0], [0.0, 0.0], [0.48, 0.0], [0.0, 0.0]])
        if self.num_queries != 4:
            ys = torch.linspace(-0.5, 0.5, self.num_queries)
            init_centers = torch.stack((ys, torch.zeros_like(ys)), dim=-1)
        self.prior_mu = nn.Parameter(init_centers)
        init_log_sigma = torch.full((self.num_queries,), math.log(0.45))
        if self.num_queries >= 4:
            init_log_sigma[-1] = math.log(1.2)
        self.prior_log_sigma = nn.Parameter(init_log_sigma)

    @staticmethod
    def _grid_coords_and_pe(spatial, dim, device, dtype):
        side = int(round(math.sqrt(spatial)))
        ys = torch.linspace(-1.0, 1.0, side, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, side, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        coords = torch.stack((gy.reshape(-1), gx.reshape(-1)), dim=-1)  # [S, 2]
        half = dim // 2
        pe = torch.cat((sincos(coords[:, 0], half, dtype), sincos(coords[:, 1], dim - half, dtype)), dim=-1)
        return coords, pe

    def forward(self, v_tokens, padding_mask):
        """v_tokens: [B, T, S, in_dim], padding_mask: [B, T] (True=pad)."""
        batch, temporal, spatial, dim = v_tokens.shape
        valid = (~padding_mask).to(v_tokens.dtype)  # [B, T]
        delta = torch.zeros_like(v_tokens)
        if temporal > 1:
            pair_valid = valid[:, 1:] * valid[:, :-1]
            delta[:, 1:] = (v_tokens[:, 1:] - v_tokens[:, :-1]) * pair_valid[:, :, None, None]
        motion_map = delta.detach().float().norm(dim=-1)  # [B, T, S]

        x = v_tokens
        if self.use_dynamic_delta:
            v_mean = (x * valid[:, :, None, None]).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1.0)[:, :, None, None]
            centered = (x - v_mean) * valid[:, :, None, None]
            x = x + self.gamma_delta * self.delta_proj(self.delta_norm(delta)) + self.gamma_center * self.center_proj(self.center_norm(centered))

        coords, pe = self._grid_coords_and_pe(spatial, self.out_dim, x.device, x.dtype)
        kv = self.in_proj(x).reshape(batch * temporal, spatial, self.out_dim) + pe.unsqueeze(0)
        q_in = self.queries.expand(batch * temporal, -1, -1)

        head_dim = self.out_dim // self.nhead
        q = self.q_proj(self.norm1(q_in)).view(batch * temporal, self.num_queries, self.nhead, head_dim).transpose(1, 2)
        k = self.k_proj(kv).view(batch * temporal, spatial, self.nhead, head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(batch * temporal, spatial, self.nhead, head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)  # [BT, H, K, S]
        if self.use_spatial_prior:
            dist2 = (coords[None, :, :] - self.prior_mu[:, None, :]).square().sum(-1)  # [K, S]
            sigma2 = self.prior_log_sigma.exp().clamp(0.15, 3.0).square()[:, None]
            bias = (-0.5 * dist2 / sigma2).to(logits.dtype)
            logits = logits + bias[None, None, :, :]

        attn = logits.float().softmax(dim=-1).to(logits.dtype)  # [BT, H, K, S]
        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch * temporal, self.num_queries, self.out_dim)
        q_out = q_in + self.o_proj(out)
        q_out = q_out + self.ffn(self.norm2(q_out))
        v_queries = q_out.reshape(batch, temporal, self.num_queries, self.out_dim)
        v_queries = v_queries.masked_fill(padding_mask[:, :, None, None], 0.0)

        w_frame = self.frame_gate(v_queries).float().softmax(dim=2).to(v_queries.dtype)
        v_frame = (v_queries * w_frame).sum(dim=2)
        spatial_attn = attn.mean(dim=1).reshape(batch, temporal, self.num_queries, spatial)
        return v_queries, v_frame, spatial_attn, motion_map


class VADAwareAudioQueryCompressor(nn.Module):
    """Vectorized segment-softmax K_a-query compression inside physical video time bins."""

    def __init__(self, in_dim=1024, out_dim=768, num_queries=2, use_vad_bias=True):
        super().__init__()
        self.num_queries = int(num_queries)
        self.out_dim = int(out_dim)
        self.use_vad_bias = bool(use_vad_bias)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim))
        self.scorer = nn.Linear(out_dim, self.num_queries)
        self.vad_scale = nn.Parameter(torch.tensor(2.0))
        self.out_norm = nn.LayerNorm(out_dim)
        self.frame_gate = nn.Linear(out_dim, 1)

    def forward(self, audio_tokens, assignment, bin_edges, audio_times, audio_vad=None):
        """audio_tokens: [B, T_a, in_dim], assignment: [B, T_a] in {-1, 0..T_v-1}."""
        batch, t_a, _ = audio_tokens.shape
        t_v = bin_edges.shape[1] - 1
        valid = (assignment >= 0) & (assignment < t_v)
        safe = assignment.clamp(0, t_v - 1)

        # Intra-bin relative offset delta_i in [0, 1).
        starts = torch.gather(bin_edges[:, :-1], 1, safe)
        widths = (torch.gather(bin_edges[:, 1:], 1, safe) - starts).clamp_min(1e-5)
        rel = ((audio_times - starts) / widths).clamp(0.0, 1.0)
        x = self.in_proj(audio_tokens) + sincos(rel, self.out_dim, audio_tokens.dtype)
        scores = self.scorer(x).float()  # [B, T_a, K_a]
        if self.use_vad_bias and audio_vad is not None:
            scores[..., 0] = scores[..., 0] + self.vad_scale.float() * audio_vad.squeeze(-1).float()
        scores = scores.masked_fill(~valid[..., None], -1e4)

        # Vectorized segment softmax over seg_id = b * T_v + safe[b, i].
        seg_id = (torch.arange(batch, device=x.device)[:, None] * t_v + safe).reshape(-1)  # [B*T_a]
        num_segs = batch * t_v
        scores_flat = scores.reshape(-1, self.num_queries)  # [B*T_a, K_a]
        valid_flat = valid.reshape(-1)

        seg_max = torch.full((num_segs, self.num_queries), -1e4, device=x.device, dtype=torch.float32)
        seg_max.scatter_reduce_(0, seg_id[:, None].expand_as(scores_flat), scores_flat, reduce='amax', include_self=True)
        exp_s = torch.exp((scores_flat - seg_max[seg_id]).clamp(-30.0, 0.0)) * valid_flat[:, None].float()
        seg_sum = torch.zeros(num_segs, self.num_queries, device=x.device, dtype=torch.float32)
        seg_sum.scatter_add_(0, seg_id[:, None].expand_as(exp_s), exp_s)
        weights = exp_s / seg_sum[seg_id].clamp_min(1e-6)  # [B*T_a, K_a]

        x_flat = x.float().reshape(-1, self.out_dim)
        weighted = (weights[:, :, None] * x_flat[:, None, :]).reshape(-1, self.num_queries * self.out_dim)
        pooled = torch.zeros(num_segs, self.num_queries * self.out_dim, device=x.device, dtype=torch.float32)
        pooled.scatter_add_(0, seg_id[:, None].expand_as(weighted), weighted)
        a_queries = self.out_norm(pooled.reshape(batch, t_v, self.num_queries, self.out_dim).to(x.dtype))

        counts = torch.zeros(num_segs, device=x.device, dtype=torch.long)
        counts.scatter_add_(0, seg_id, valid_flat.long())
        bin_pad = counts.reshape(batch, t_v) == 0
        a_queries = a_queries.masked_fill(bin_pad[:, :, None, None], 0.0)

        w_frame = self.frame_gate(a_queries).float().softmax(dim=2).to(a_queries.dtype)
        a_frame = (a_queries * w_frame).sum(dim=2)
        return a_queries, a_frame, bin_pad


def extract_paired_multilayer(video_encoder, audio_encoder, view, sample_rate,
                              video_layers=(7, 11, 15, 19, 23), audio_layers=(0, 2, 4, 6, 8),
                              audio_checkpointing=False, pre_audio_mask=None):
    """Run both encoders read-only and return multi-layer TemporalTokenOutputs + soft VAD."""
    clips = view['video']
    batch, _, temporal, height, width = clips.shape
    spatial = (height // video_encoder.patch_size) * (width // video_encoder.patch_size)
    v_outs = extract_video_multilayers(video_encoder, clips, video_layers)
    v_cls_layers = [t[:, 0] for t in v_outs]
    v_tok_layers = [t[:, 1:].reshape(batch, temporal, spatial, -1) for t in v_outs]
    v_times = view['video_frame_times'].to(device=clips.device, dtype=torch.float64) - view['start_time'].to(clips.device)[:, None]
    v_pad = view.get('video_padding_mask')
    if v_pad is None:
        v_pad = torch.zeros_like(v_times, dtype=torch.bool)

    a_outs, a_pad = extract_audio_multilayers(
        audio_encoder, view['audio'], view['audio_lengths'], audio_layers,
        checkpointing=audio_checkpointing, pre_mask=pre_audio_mask,
    )
    extra_cnt = audio_encoder.backbone.num_extra_tokens
    a_extra_layers = [t[:, :extra_cnt] for t in a_outs]
    a_tok_layers = [t[:, extra_cnt:] for t in a_outs]
    a_times = audio_token_times(
        audio_encoder.backbone.feature_extractor, a_tok_layers[-1].shape[1], sample_rate,
        view['audio_sample_range'][:, 0].double() / sample_rate, clips.device,
    )
    if 'audio_time_origin' in view:
        a_times = a_times - view['audio_time_origin'].to(clips.device)[:, None]
    a_times = a_times - view['start_time'].to(clips.device)[:, None]
    a_vad = extract_waveform_soft_vad(view['audio'], view['audio_lengths'], a_times, sample_rate)

    v_last = TemporalTokenOutput(v_tok_layers[-1], v_times, v_pad, v_cls_layers[-1], temporal, spatial)
    a_last = TemporalTokenOutput(a_tok_layers[-1], a_times, a_pad, a_extra_layers[-1][:, 0], a_tok_layers[-1].shape[1])
    return dict(
        v_last=v_last, a_last=a_last,
        v_tok_layers=v_tok_layers, v_cls_layers=v_cls_layers,
        a_tok_layers=a_tok_layers, a_extra_layers=a_extra_layers,
        a_vad=a_vad,
    )
