import torch

def llada_forward_masking(clean_ids: torch.Tensor, mask_ratios: torch.Tensor, uniform_draws: torch.Tensor, prompt_lengths: torch.Tensor, mask_id: int, eps: float = 1e-3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the noisy token IDs, the boolean mask indicator, and the per-sequence mask probabilities.
    """
    B, L = clean_ids.shape
    dt = uniform_draws.dtype
    
    p = (1.0 - eps) * mask_ratios + eps

    i = torch.arange(L, dtype=clean_ids.dtype)

    mask = ((uniform_draws < p[:, None]).to(dt) * (i >= prompt_lengths[:, None])).bool()

    x = torch.where(mask.to(dt)==1, mask_id, clean_ids)

    return x, mask, p
