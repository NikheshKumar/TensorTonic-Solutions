import torch

def speculative_sampling(
    draft_tokens: torch.Tensor, draft_probabilities: torch.Tensor,
    target_probabilities: torch.Tensor, acceptance_random_values: torch.Tensor,
    residual_random_value: int | float,
) -> dict:
    """
    Returns a dict: tokens (int64 tensor), accepted_count (int), rejected_at (int or None).
    """
    res = {}
    K, V = target_probabilities.shape

    idx = draft_tokens[:, None]

    p = torch.gather(target_probabilities, 1, idx).squeeze(1).double() 

    q = torch.gather(draft_probabilities, 1, idx).squeeze(1).double()  

    mask = q!=0.0
    
    q_hat = torch.clamp(q, min=1e-12)
    a = torch.clamp(p / q_hat, max=1.0)
    a = torch.where(q > 0, a, (p > 0).double())

    accepted_mask = acceptance_random_values.double() < a

    if bool(torch.all(accepted_mask)):
        res = {"tokens":draft_tokens, "accepted_count":K, "rejected_at":None}
        return res
        
    
    j = int(torch.argmin(accepted_mask.long()).item())

    residual = torch.clamp(target_probabilities[j].double() - draft_probabilities[j].double(), min=0.0)

    residual = residual / torch.sum(residual, dim=-1)

    cumulative = torch.cumsum(residual, dim=0)

    dt = cumulative.dtype

    token_new = int(torch.searchsorted(cumulative, torch.tensor(float(residual_random_value), dtype=dt), right=True).item())

    token_new = min(token_new, V-1)

    token_new = torch.tensor([token_new], dtype=draft_tokens.dtype)

    res["tokens"] = torch.cat([draft_tokens[:j], token_new])

    res["accepted_count"] = j

    res["rejected_at"] = j
    
    return res

    
    