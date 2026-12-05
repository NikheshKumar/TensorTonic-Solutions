import torch


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Returns the mean cross-entropy over every position whose target is not -1.
    """
    
    l = torch.log_softmax(logits, dim=-1)
    l = l.reshape(-1, l.shape[-1])

    targets = targets.flatten()

    mask = targets==-1.0

    vals = torch.gather(l[~mask], index=targets[~mask].unsqueeze(-1), dim=-1)
    loss = -torch.mean(vals)

    return loss
