"""Feature aggregation over sentences, before downstream task prediction."""
import torch
from torch import nn


class InstanceAggregator(nn.Module):
    def __init__(self, feature_dim, cfg):
        super().__init__()
        self.pooling = cfg.get('pooling', 'attention')
        if self.pooling not in {'mean', 'attention', 'transformer_stats'}:
            raise ValueError('model.instance_aggregator.pooling must be mean, attention, or transformer_stats')
        if self.pooling in {'attention', 'transformer_stats'}:
            hidden = int(cfg.get('hidden_dim', 256))
            self.attention = nn.Sequential(nn.Linear(feature_dim, hidden), nn.Tanh(),
                nn.Dropout(float(cfg.get('dropout', 0))), nn.Linear(hidden, 1))
        if self.pooling == 'transformer_stats':
            depth = int(cfg.get('depth', 2))
            nhead = int(cfg.get('nhead', 8))
            drop = float(cfg.get('dropout', 0.2))
            layer = nn.TransformerEncoderLayer(
                feature_dim, nhead, dim_feedforward=feature_dim * 2,
                dropout=drop, batch_first=True, norm_first=True, activation='gelu',
            )
            self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
            self.stats_proj = nn.Sequential(nn.LayerNorm(feature_dim * 3), nn.Linear(feature_dim * 3, feature_dim))

    def forward(self, features, padding_mask=None):
        if features.ndim != 3 or features.shape[1] < 1:
            raise ValueError('instance features must be [B,N,feature] with N >= 1')
        pad = None
        if padding_mask is not None:
            pad = padding_mask.to(device=features.device, dtype=torch.bool)
            if pad.shape != features.shape[:2]:
                raise ValueError(f'padding_mask must be {tuple(features.shape[:2])}, got {tuple(pad.shape)}')
            all_pad = pad.all(dim=1)
            pad = pad.clone()
            pad[:, 0] &= ~all_pad
        if self.pooling == 'mean':
            if pad is None:
                return features.mean(1)
            valid = (~pad).to(features.dtype).unsqueeze(-1)
            return (features * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        if self.pooling == 'transformer_stats':
            h = self.encoder(features, src_key_padding_mask=pad) if pad is not None else self.encoder(features)
            logits = self.attention(h).float()
            if pad is not None:
                logits = logits.masked_fill(pad[..., None], float('-inf'))
            weights = logits.softmax(dim=1).to(h.dtype)
            att_p = (weights * h).sum(1)
            if pad is None:
                max_p = h.max(dim=1).values
                if h.shape[1] > 1:
                    std_p = (h.float().var(dim=1, unbiased=False) + 1e-12).sqrt().to(h.dtype)
                else:
                    std_p = torch.zeros_like(att_p)
            else:
                max_p = h.float().masked_fill(pad[..., None], float('-inf')).max(dim=1).values.to(h.dtype)
                valid_f = (~pad).float().unsqueeze(-1)
                n_valid = valid_f.sum(1)
                mean_h = (h.float() * valid_f).sum(1, keepdim=True) / n_valid.unsqueeze(1).clamp_min(1.0)
                var_h = ((h.float() - mean_h).square() * valid_f).sum(1) / n_valid.clamp_min(1.0)
                std_p = torch.where(n_valid > 1.0, (var_h + 1e-12).sqrt(), torch.zeros_like(var_h)).to(h.dtype)
            return self.stats_proj(torch.cat((att_p, max_p, std_p), dim=-1))
        logits = self.attention(features).float()
        if pad is not None:
            logits = logits.masked_fill(pad[..., None], float('-inf'))
        weights = logits.softmax(dim=1).to(features.dtype)
        return (weights * features).sum(1)


class InstancePredictionHead(nn.Module):
    def __init__(self, feature_dim, outputs, cfg):
        super().__init__()
        self.instance_aggregator = InstanceAggregator(feature_dim, cfg)
        self.task_head = nn.Sequential(nn.LayerNorm(feature_dim),
                                      nn.Dropout(float(cfg.get('head_dropout', 0))),
                                      nn.Linear(feature_dim, outputs))

    def forward(self, sentence_features):
        return self.task_head(self.instance_aggregator(sentence_features))
