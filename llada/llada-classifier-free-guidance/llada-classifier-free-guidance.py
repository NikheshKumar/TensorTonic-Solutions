import torch

def tiny_mask_predictor(ids: torch.Tensor, embedding: torch.Tensor, readout: torch.Tensor) -> torch.Tensor:
    """
    Returns logits of shape (rows, length, vocabulary) for token IDs of shape (rows, length).
    """
    hidden = embedding[ids]
    context = hidden.mean(dim=1, keepdim=True)
    return (hidden + context) @ readout

def llada_classifier_free_guidance(x: torch.Tensor, prompt_length: int, mask_id: int, w: float, embedding: torch.Tensor, readout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the prompt-masked IDs, the guided logits, and the guided log-probabilities.
    """
    unconditional_x = x.clone()
    unconditional_x[:, :prompt_length] = mask_id

    preds = tiny_mask_predictor(torch.cat([x,unconditional_x], dim=0), embedding, readout)

    z_c, z_u = torch.chunk(preds, 2, dim=0)

    guided_logits = z_u + (1.0+w)*(z_c - z_u)

    guided_log_probs = torch.log_softmax(guided_logits, dim=-1)

    return unconditional_x, guided_logits, guided_log_probs

    
