import math
import torch

def llada_bidirectional_attention(queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the attention output and the attention weights as a tuple.
    """
    dtype = queries.dtype
    device = queries.device

    z1 = torch.full_like(attention_mask, 0.0, dtype=dtype, device=device)
    z2 = torch.full_like(attention_mask, torch.finfo(dtype).min, dtype=dtype, device=device)

    bias = torch.where(attention_mask==1, z1, z2)

    scores = queries @ keys.transpose(-2,-1) / math.sqrt(keys.shape[-1])

    scores = scores.masked_fill(bias.to(dtype=torch.bool).unsqueeze(1).unsqueeze(1), value=torch.finfo(dtype).min) # (B,1,1,L) is the shape of bias here

    weights = torch.softmax(scores, dim=-1)

    att_out = weights @ values

    return att_out, weights
