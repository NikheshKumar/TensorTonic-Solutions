import torch

def gated_delta_online_updates(state: torch.Tensor, key: torch.Tensor, value: torch.Tensor, decay: torch.Tensor, write_strength: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the five next states and their retrieval residuals.
    """

    alpha = decay.view(-1,1,1)
    beta = write_strength.view(-1,1,1)

    vk = value.unsqueeze(2) @ key.unsqueeze(1)
    
    Skk = (state@ key.unsqueeze(2)) @ key.unsqueeze(1)

    k_norm_sq = (key * key).sum(dim=-1, keepdim=True).unsqueeze(-1)
    
    S_la = state + vk

    S_mamba2 = alpha * state + vk

    eps = beta / (1.0 + beta * (k_norm_sq) )

    S_longhorn = state - eps * Skk + eps * vk

    S_dn = state - beta * Skk  + beta * vk

    S_gdn = alpha * state - alpha * (beta * Skk) + beta * vk

    S_dash = torch.stack([S_la, S_mamba2, S_longhorn, S_dn, S_gdn], dim=0)

    r = torch.linalg.norm((S_dash @ key.unsqueeze(-1)).squeeze(-1) - value.unsqueeze(0), dim=-1)


    return S_dash, r
