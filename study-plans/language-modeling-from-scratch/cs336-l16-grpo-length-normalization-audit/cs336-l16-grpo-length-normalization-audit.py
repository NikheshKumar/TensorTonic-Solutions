import torch

def grpo_length_normalization_audit(
    token_log_probs: torch.Tensor, advantages: torch.Tensor, token_mask: torch.Tensor,
) -> dict:
    """
    Returns a dict: sequence_summed and token_averaged (tensors), magnitude_ratio (scalar tensor).
    """
    dtype = token_log_probs.dtype
    device = token_log_probs.device

    token_log_probs = token_log_probs.double()

    advantages = advantages.double()

    token_mask = token_mask.to(token_log_probs.dtype)
    
    g_seq = advantages * (token_mask * token_log_probs).sum(dim=-1)

    n = token_mask.sum(dim=-1)

    g_token = torch.where(n>0, g_seq/n, 0.0)

    den = (torch.abs(g_token)).sum(dim=-1)
    
    r = (torch.abs(g_seq)).sum(dim=-1) / den

    ratio = torch.where(den!=0, r, torch.zeros_like(den)) 

    return {"sequence_summed":g_seq.to(dtype), "token_averaged":g_token.to(dtype), "magnitude_ratio":ratio.to(dtype)}
