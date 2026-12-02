import torch
from torch import nn
from models.instance_aggregator import InstanceAggregator
from .fusion_v2 import _AttnBlock, _FFN


class AttentiveGatedReader(nn.Module):
    """Unified multi-token readout: Q learnable queries + gated unimodal skip connection."""

    def __init__(self, dim=768, num_queries=4, nhead=8, depth=2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, int(num_queries), dim) * 0.02)
        self.layers = nn.ModuleList([
            nn.ModuleDict({'ca': _AttnBlock(dim, nhead), 'ffn': _FFN(dim, mult=2)})
            for _ in range(int(depth))
        ])
        self.out_proj = nn.Sequential(nn.LayerNorm(dim * int(num_queries)), nn.Linear(dim * int(num_queries), dim))
        self.v_norm = nn.LayerNorm(dim)
        self.a_norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(dim * 3, dim // 2), nn.GELU(), nn.Linear(dim // 2, 2))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    @staticmethod
    def _masked_mean(seq, valid_mask):
        w = valid_mask.to(seq.dtype).unsqueeze(-1)
        return (seq * w).sum(1) / w.sum(1).clamp_min(1.0)

    def forward(self, fused):
        latents = fused['latents']                 # [B, 8, D]
        v_tok = fused['video_tokens']              # [B, T, D]
        a_tok = fused['audio_tokens']              # [B, T, D]
        v_valid = fused['valid_masks']['video']    # [B, T]
        a_valid = fused['valid_masks']['audio']    # [B, T]

        seq = torch.cat((latents, v_tok, a_tok), dim=1)
        m_pad = torch.zeros(latents.shape[:2], dtype=torch.bool, device=latents.device)
        key_mask = torch.cat((m_pad, ~v_valid, ~a_valid), dim=1)

        q = self.queries.expand(seq.shape[0], -1, -1)
        for layer in self.layers:
            q = q + layer['ca'](q, seq, key_mask=key_mask)
            q = q + layer['ffn'](q)
        h_av = self.out_proj(q.flatten(1))

        v_has = v_valid.any(dim=1, keepdim=True).to(h_av.dtype)
        a_has = a_valid.any(dim=1, keepdim=True).to(h_av.dtype)
        h_v = self.v_norm(self._masked_mean(fused['unimodal_bypass']['v_seq'], v_valid)) * v_has
        h_a = self.a_norm(self._masked_mean(fused['unimodal_bypass']['a_seq'], a_valid)) * a_has
        gates = torch.sigmoid(self.gate(torch.cat((h_av, h_v, h_a), dim=-1)))  # [B, 2]
        return h_av + gates[:, 0:1] * h_v + gates[:, 1:2] * h_a


class VAFinetuner(nn.Module):
    def __init__(self, va, num_outputs, cfg):
        super().__init__()
        self.va = va
        self.head_type = str(cfg.get('head_type', 'linear'))
        if self.head_type not in {'linear', 'attentive_gated'}:
            raise ValueError('finetune.head_type must be linear or attentive_gated')
        if self.head_type == 'attentive_gated' and va.bridge != 'bicross_bottleneck':
            raise ValueError("finetune.head_type='attentive_gated' requires fusion.bridge='bicross_bottleneck'")
        self.modality_dropout_p = float(cfg.get('modality_dropout_p', 0.0))
        self.instance_enabled = 'instance_aggregator' in cfg
        if self.head_type == 'attentive_gated':
            self.readers = nn.ModuleDict({
                mode: AttentiveGatedReader(
                    va.common_dim,
                    num_queries=int(cfg.get('reader_queries', 4)),
                    nhead=int(cfg.get('reader_nhead', 8)),
                    depth=int(cfg.get('reader_depth', 2)),
                )
                for mode in va.enabled_modes
            })
        if self.instance_enabled:
            self.instance_aggregators = nn.ModuleDict({mode: InstanceAggregator(va.common_dim, cfg['instance_aggregator'])
                                                       for mode in va.enabled_modes})
        self.strategy = cfg.get('branch_aggregation', 'separate_logits')
        if self.strategy not in {'separate_logits', 'transformer'}:
            raise ValueError('branch_aggregation must be separate_logits or transformer')
        head_drop = float(cfg.get('head_dropout', cfg['instance_aggregator'].get('head_dropout', 0) if self.instance_enabled else 0))
        self.heads = nn.ModuleDict({mode: (
            nn.Sequential(nn.LayerNorm(va.common_dim), nn.Dropout(head_drop), nn.Linear(va.common_dim, num_outputs))
            if (self.instance_enabled or self.head_type == 'attentive_gated')
            else nn.Linear(va.common_dim, num_outputs)) for mode in va.enabled_modes})
        weights = cfg.get('branch_weights', {mode: 1 for mode in va.enabled_modes})
        weight_values = torch.tensor([float(weights.get(mode, 1)) for mode in va.enabled_modes])
        if (weight_values < 0).any() or weight_values.sum() <= 0:
            raise ValueError('aggregation weights must be nonnegative with positive sum')
        self.register_buffer('branch_weights', weight_values / weight_values.sum())
        if self.strategy == 'transformer' and len(va.enabled_modes) > 1:
            self.branch_embedding = nn.Parameter(torch.randn(len(va.enabled_modes), va.common_dim) * .02)
            self.task_token = nn.Parameter(torch.randn(1, 1, va.common_dim) * .02)
            self.aggregator = nn.TransformerEncoder(nn.TransformerEncoderLayer(va.common_dim,
                int(cfg.get('aggregator_nhead', 12)), dropout=0, batch_first=True, norm_first=True),
                int(cfg.get('aggregator_depth', 2)), enable_nested_tensor=False)
            self.head = nn.Linear(va.common_dim, num_outputs)
        if cfg.get('freeze_video_encoder', False):
            va.video_encoder.requires_grad_(False)
        if cfg.get('freeze_audio_encoder', False):
            va.audio_encoder.requires_grad_(False)
        self.freeze_fusion = bool(cfg.get('freeze_fusion_adapter', False))
        for module in (va.input_adapters, va.fusion_adapters):
            module.requires_grad_(not self.freeze_fusion)
        va.loss_projectors.requires_grad_(False)
        if getattr(va, 'v2_pretrain', None) is not None:
            va.v2_pretrain.requires_grad_(False)
        if self.strategy == 'transformer' and len(va.enabled_modes) > 1 and float(cfg.get('branch_loss_weight', .1)) == 0:
            self.heads.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.va.train(mode)
        if self.freeze_fusion:
            self.va.input_adapters.eval()
            self.va.fusion_adapters.eval()
        return self

    def _sample_modality_dropout(self, batch_size, device):
        if not self.training or self.modality_dropout_p <= 0 or self.va.bridge != 'bicross_bottleneck':
            return None
        u = torch.rand(batch_size, device=device)
        drop_v = u < (self.modality_dropout_p * 0.5)
        drop_a = (u >= (self.modality_dropout_p * 0.5)) & (u < self.modality_dropout_p)
        return {'drop_v': drop_v, 'drop_a': drop_a}

    def _encode_clips(self, view):
        mask_spec = self._sample_modality_dropout(view['video'].shape[0], view['video'].device)
        if self.head_type == 'attentive_gated':
            encoded = self.va.encode_view(view, return_dict=True, mask_spec=mask_spec)
            return {mode: self.readers[mode](encoded[mode]) for mode in self.va.enabled_modes}
        return self.va.encode_view(view, mask_spec=mask_spec)

    def forward(self, batch):
        view = batch['global']
        if self.instance_enabled:
            if view['video'].ndim == 6:
                instances, sentences = view['video'].shape[:2]
                view = {key: value.flatten(0, 1) for key, value in view.items()}
            else:
                instances, sentences = view['video'].shape[0], 1
            encoded = self._encode_clips(view)
            sentence_pad = batch.get('sentence_padding_mask')
            representations = {
                mode: self.instance_aggregators[mode](value.reshape(instances, sentences, -1), padding_mask=sentence_pad)
                for mode, value in encoded.items()
            }
        else:
            representations = self._encode_clips(view)
        branches = {mode: self.heads[mode](representations[mode]) for mode in self.va.enabled_modes}
        if len(branches) == 1:
            logits = next(iter(branches.values()))
        elif self.strategy == 'separate_logits':
            logits = sum(self.branch_weights[i] * branches[mode] for i, mode in enumerate(self.va.enabled_modes))
        else:
            tokens = torch.stack([representations[mode] for mode in self.va.enabled_modes], 1) + self.branch_embedding
            seq = torch.cat((self.task_token.expand(tokens.shape[0], -1, -1), tokens), 1)
            logits = self.head(self.aggregator(seq)[:, 0])
        return {'logits': logits, 'branches': branches}
