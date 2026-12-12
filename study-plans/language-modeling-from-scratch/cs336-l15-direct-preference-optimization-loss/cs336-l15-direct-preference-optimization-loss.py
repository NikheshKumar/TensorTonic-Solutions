import torch
import torch.nn.functional as F

def direct_preference_optimization_loss(
    policy_chosen: torch.Tensor, policy_rejected: torch.Tensor,
    reference_chosen: torch.Tensor, reference_rejected: torch.Tensor,
    beta: int | float, label_smoothing: int | float = 0.0,
) -> dict:
    """
    Returns a dict: loss, per_example_loss, chosen_rewards, rejected_rewards, preference_accuracy (tensors).
    """
    dt = policy_chosen.dtype
    
    policy_diff = policy_chosen - policy_rejected
    ref_diff = reference_chosen - reference_rejected
    
    z = beta * (policy_diff - ref_diff)

    pp_loss = -(1.0 - label_smoothing) * F.logsigmoid(z) - label_smoothing * F.logsigmoid(-z)

    rew_chosen = beta * (policy_chosen - reference_chosen)

    rew_rejected = beta * (policy_rejected - reference_rejected)

    L = torch.mean(pp_loss, dim=-1).to(dt)

    mask = (rew_chosen > rew_rejected).to(dt)

    preference_acc = torch.mean(mask).to(dt)

    return {"loss":L, "per_example_loss":pp_loss, "chosen_rewards":rew_chosen, "rejected_rewards":rew_rejected, "preference_accuracy":preference_acc}

    
