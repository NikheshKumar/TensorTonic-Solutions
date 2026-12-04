import math
import torch


def multi_head_causal_attention(x: torch.Tensor, w_qkv: torch.Tensor, b_qkv: torch.Tensor,
                                w_proj: torch.Tensor, b_proj: torch.Tensor, heads: int) -> torch.Tensor:
    """
    Returns a (B, T, D) tensor: causal self-attention with several heads, merged and projected.
    """
    B, T, D = x.shape
    qkv = x @ w_qkv + b_qkv

    h_width = D // heads

    q,k,v = qkv.split(D, dim=-1)

    q = q.reshape(B,T,heads,h_width).transpose(1,2)
    k = k.reshape(B,T,heads,h_width).transpose(1,2)
    v = v.reshape(B,T,heads,h_width).transpose(1,2)

    scores = q @ k.transpose(-2,-1) / (h_width**0.5)

    mask = torch.triu(torch.ones((T, T), dtype=torch.bool), diagonal=1)

    scores = scores.masked_fill(mask, value=-float("inf"))

    weights = torch.softmax(scores, dim=-1)

    att = weights @ v

    out = att.transpose(1, 2).reshape(B, T, D) @ w_proj + b_proj

    return out

    

    
