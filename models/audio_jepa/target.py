import torch
import torch.nn.functional as F


def topk_average(layer_outputs, topk_layers=8):
    """
    与 topk_instance_average 的区别：不对每层做 instance_norm（不强制沿时间维零均值），
    只是简单地取最后 k 层输出并在层维度上取平均。
    用于下游特征提取（linear probe / MLP probe / UMAP 等），保留样本间可区分的统计信息；
    topk_instance_average 仅用于 JEPA 训练时构造 target，不要在特征提取路径里复用。
    """
    k = min(topk_layers, len(layer_outputs))
    top_layers = layer_outputs[-k:]
    stacked = torch.stack(top_layers, dim=0)  # [k, B, N, D]
    return stacked.mean(dim=0)                # [B, N, D]


def topk_instance_average(layer_outputs, topk_layers=8, padding_mask=None):
    """
    WavJEPA / emotion2vec style target construction.

    layer_outputs: List[Tensor]
        Each tensor has shape [B, N, D].
    padding_mask: Optional bool Tensor [B, N], True means padded.

    For each of top-k layers:
      1. instance normalize over valid time positions
      2. then average across layers
    """
    k = min(topk_layers, len(layer_outputs))
    top_layers = layer_outputs[-k:]

    normed = []
    valid = (~padding_mask).unsqueeze(-1) if padding_mask is not None else None
    for x in top_layers:
        if valid is None:
            if x.shape[1] <= 1:
                y = torch.zeros_like(x)
            else:
                y = F.instance_norm(x.transpose(1, 2)).transpose(1, 2)
        else:
            xf = x.float()
            vf = valid.to(xf.dtype)
            cnt = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean = (xf * vf).sum(dim=1, keepdim=True) / cnt
            var = ((xf - mean).square() * vf).sum(dim=1, keepdim=True) / cnt
            y = ((xf - mean) / (var + 1e-5).sqrt()).masked_fill(~valid, 0.0).to(x.dtype)
        normed.append(y)

    stacked = torch.stack(normed, dim=0)  # [k, B, N, D]
    return stacked.mean(dim=0)            # [B, N, D]
