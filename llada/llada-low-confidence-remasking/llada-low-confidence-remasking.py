import torch

def llada_low_confidence_remasking(prompt: torch.Tensor, gen_length: int, steps: int, step_logits: torch.Tensor, mask_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the final sequence, the step at which each response position was revealed, and the transfer schedule.
    """
    B, P = prompt.shape
    N, B, L, V = step_logits.shape

    x = torch.full((B, L), mask_id, dtype=prompt.dtype, device=prompt.device)
    x = torch.cat([prompt, x], dim=1)

    reveal_step = torch.full((B, gen_length), -1, dtype=torch.long, device=prompt.device)
    schedule = []

    for k in range(steps):

        c_k = gen_length // steps + (1 if k < gen_length % steps else 0)
        schedule.append(c_k)

        confidence, y_hat = torch.softmax(step_logits, dim=-1).max(dim=-1)

        new_mask = (x[:, P:] == mask_id)
 
        kappa = torch.where(new_mask, confidence[k], -torch.inf)

        idx = torch.topk(kappa, c_k, dim=-1).indices

        revealed = torch.zeros_like(new_mask)

        revealed = revealed.scatter_(dim=-1, index=idx, value=True)

        x[:, P:] = torch.where(revealed, y_hat[k], x[:, P:])

        reveal_step = torch.where(revealed, torch.full_like(reveal_step, k), reveal_step)


    return x, reveal_step, torch.tensor(schedule, dtype=torch.long, device=prompt.device)


    
