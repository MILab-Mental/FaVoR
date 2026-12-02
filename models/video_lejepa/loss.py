import math

import torch
from torch import nn

from .sigreg import SIGReg


class LeJEPALoss(nn.Module):
    def __init__(self, sigreg_weight=0.02, **sigreg_kwargs):
        super().__init__()
        self.sigreg_weight = float(sigreg_weight)
        self.sigreg = SIGReg(**sigreg_kwargs)

    def forward(self, embeddings):
        """Compute LeVJEPA objective from ``[batch, views, dim]`` embeddings."""
        if embeddings.ndim != 3 or embeddings.shape[1] < 1:
            raise ValueError(f"expected [batch,views,dim], got {tuple(embeddings.shape)}")
        global_embedding = embeddings[:, :1]  # deliberately not detached
        invariance = (global_embedding - embeddings).pow(2).mean()
        sigreg = self.sigreg(embeddings.permute(1, 0, 2))
        return {
            "loss": invariance + self.sigreg_weight * sigreg,
            "invariance_loss": invariance,
            "sigreg_loss": sigreg,
        }


@torch.no_grad()
def embedding_statistics(embeddings):
    flat = embeddings.float().reshape(-1, embeddings.shape[-1])
    centered = flat - flat.mean(0, keepdim=True)
    std = centered.std(dim=0, unbiased=False).mean()
    singular = torch.linalg.svdvals(centered)
    probs = singular / singular.sum().clamp_min(1e-12)
    rankme = torch.exp(-(probs * probs.clamp_min(1e-12).log()).sum())
    return {"embedding_std": std, "rankme": rankme}


class RankMeBuffer:
    """Rolling window of detached embeddings so small-batch RankMe isn't capped at B."""

    def __init__(self, max_samples=256):
        self.max_samples = int(max_samples)
        self._chunks = []
        self._total = 0

    @torch.no_grad()
    def append(self, embeddings):
        x = embeddings.detach().float().cpu().reshape(-1, embeddings.shape[-1])
        self._chunks.append(x)
        self._total += x.shape[0]
        while self._total > self.max_samples and len(self._chunks) > 1:
            self._total -= self._chunks.pop(0).shape[0]

    @torch.no_grad()
    def compute(self, device=None):
        if not self._chunks:
            zero = torch.tensor(0.0, device=device)
            return {"embedding_std": zero, "rankme": zero}
        all_x = torch.cat(self._chunks, dim=0)[-self.max_samples:]
        stats = embedding_statistics(all_x)
        if device is not None:
            stats = {k: v.to(device=device) for k, v in stats.items()}
        return stats

    @torch.no_grad()
    def update(self, embeddings, device=None):
        self.append(embeddings)
        return self.compute(device=device)
