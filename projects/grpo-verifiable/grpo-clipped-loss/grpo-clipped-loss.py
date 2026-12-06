import torch


def grpo_loss(logp: torch.Tensor, old_logp: torch.Tensor, ref_logp: torch.Tensor, advantages: torch.Tensor, mask: torch.Tensor, clip_eps: float, beta: float) -> torch.Tensor:
    """
    Returns the clipped GRPO loss with a KL penalty, as a 0-dimensional tensor.
    """
    rho = torch.exp(logp - old_logp)

    d = ref_logp - logp

    l = -torch.minimum(rho * advantages[:, None], torch.clip(rho, 1.0-clip_eps, 1.0+clip_eps)*advantages[:, None]) + beta * (torch.exp(d) - d - 1.0)

    num = torch.sum(mask*l, dim=-1)

    den = torch.sum(mask, dim=-1)

    loss = torch.mean(num/den, dim=0)

    return loss
