import torch

def llada_masked_diffusion_loss(logits: torch.Tensor, clean_ids: torch.Tensor, mask: torch.Tensor, mask_prob: torch.Tensor, prompt_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the scalar masked diffusion loss and the weighted per-token losses.
    """
    B, L, V = logits.shape
    dt = logits.dtype
    
    resp_len = torch.full_like(prompt_lengths, L)
    resp_len = resp_len - prompt_lengths

    weighted_loss = -torch.log_softmax(logits, dim=-1)

    weighted_loss = torch.gather(weighted_loss, dim=-1, index=clean_ids.unsqueeze(-1))

    weighted_loss = weighted_loss.squeeze(-1) * mask / mask_prob.unsqueeze(-1)

    batch_loss = weighted_loss.sum(dim=-1, keepdim=True).squeeze(-1) / resp_len

    batch_loss = batch_loss.mean(dim=0).to(dt)


    return batch_loss, weighted_loss

    
