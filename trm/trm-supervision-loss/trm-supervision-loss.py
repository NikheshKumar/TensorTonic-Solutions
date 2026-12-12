import torch
import torch.nn.functional as F

def trm_supervision_loss(logits: torch.Tensor, labels: torch.Tensor, halt_logits: torch.Tensor, loss_type: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the total loss, the answer loss, the halting loss and the boolean halting targets.
    """
    B, L, V = logits.shape
    dt = logits.dtype

    if loss_type == "softmax":

        class_probs= torch.softmax(logits, dim=-1)

    if loss_type == "stablemax":

        u = torch.clamp(logits, max=0.0)
        
        stable_logits = torch.where(logits>=0, logits+1, 1.0/(1.0 - u))
    
        class_probs = stable_logits / torch.sum(stable_logits, dim=-1, keepdim=True)


    valid_mask = (labels != (-100))
    safe_labels = labels.clone()
    safe_labels[~valid_mask] = 0

    target_probs = torch.gather(class_probs, -1, safe_labels.unsqueeze(-1)).squeeze(-1)

    token_loss = -torch.log(target_probs) * valid_mask

    per_seq_ans_loss = torch.sum(token_loss, dim=-1) / (torch.sum(valid_mask.to(dt), dim=-1)).clamp_min(1.0)

    halting_target = ( (torch.argmax(logits, dim=-1)==labels) | ~valid_mask).all(dim=1)

    per_item_halting_loss = F.binary_cross_entropy_with_logits(halt_logits, halting_target.to(dt), reduction = "none")

    answer_loss_avg = torch.mean(per_seq_ans_loss, dim=0)

    halting_loss_avg = torch.mean(per_item_halting_loss, dim=0)

    total_avg_loss = answer_loss_avg + 0.5 * halting_loss_avg

    return total_avg_loss, answer_loss_avg, halting_loss_avg, halting_target
    
