import torch


def router_losses(logits: torch.Tensor, k: int) -> dict:
    """
    Returns {"balance": float, "z": float}.
    """
    T, E = logits.shape
    
    f = (torch.topk(logits, k, dim=-1).indices).flatten()
    f = torch.bincount(f, minlength=E) / (T*k)
    f = f.to(logits.dtype)
    
    p = torch.softmax(logits, dim=-1)

    P = torch.mean(p, dim=0)

    balance = float(E * torch.sum(f*P, dim=-1))

    z = torch.logsumexp(logits, dim=-1)
    z = float(torch.mean(z**2, dim=0).item())

    return {"balance":balance, "z":z }
