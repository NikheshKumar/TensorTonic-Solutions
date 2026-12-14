import torch

def normalize_branches(branches: torch.Tensor, norm_weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return branches * torch.rsqrt(branches.pow(2).mean(dim=-1, keepdim=True) + eps) * (1 + norm_weight)

def gated_residual_write(branches: torch.Tensor, norm_weight: torch.Tensor, write_weight: torch.Tensor, sublayer_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns a tuple of the updated branches shaped (batch, seq_len, branches, d) and the write scales shaped (batch, seq_len, branches).
    """
    R_hat = normalize_branches(branches, norm_weight, eps=1e-6)

    vec_R_hat = R_hat.flatten(start_dim=-2)

    scaled = vec_R_hat @ write_weight.T

    scaled = 2.0*torch.sigmoid(scaled/write_weight.shape[0])

    R_dash = branches + scaled[:,:, :, None] * sublayer_output[:, :, None, :]

    return R_dash, scaled
