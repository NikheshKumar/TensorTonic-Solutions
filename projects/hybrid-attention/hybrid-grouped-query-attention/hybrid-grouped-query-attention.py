import math
import torch


def grouped_query_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Returns causal attention where groups of query heads share one key and value head.
    """
    Hq, seq_q, d = q.shape
    Hkv, seq_k, d = k.shape

    g = Hq//Hkv

    k = k.repeat_interleave(g, dim=0)
    v = v.repeat_interleave(g, dim=0)

    scores = q @ k.transpose(-2,-1) / math.sqrt(d)

    mask = torch.triu(torch.ones((seq_q, seq_k), dtype=bool), diagonal=1)

    scores = scores.masked_fill(mask, value=-float("inf"))

    weights = torch.softmax(scores, dim=-1)

    att = weights @ v 

    return att
