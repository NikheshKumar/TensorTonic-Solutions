import torch
import torch.nn.functional as F


def sequence_logprob(logits: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    Returns the total log-probability of the masked tokens of every sequence.
    """
    logits = logits[:, :-1, :]
    tokens = (tokens[:, 1:]).unsqueeze(2)

    l = torch.log_softmax(logits, dim=-1)
    l = mask[:, 1:] * torch.gather(l, index=tokens, dim=2).squeeze(2)

    res = torch.sum(l, dim=-1)

    return res
