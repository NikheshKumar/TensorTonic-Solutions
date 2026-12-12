import torch
import torch.nn.functional as F


def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor, ref_chosen: torch.Tensor, ref_rejected: torch.Tensor, beta: float) -> tuple:
    """
    Returns (loss, chosen_rewards, rejected_rewards).
    """
    def implicit_reward(p,r):
        return beta * (p - r)

    chosen_rewards = implicit_reward(policy_chosen, ref_chosen)
    rejected_rewards = implicit_reward(policy_rejected,ref_rejected)

    log_probs = F.logsigmoid(chosen_rewards - rejected_rewards)

    l = -torch.mean(log_probs, dim=-1)

    return l, chosen_rewards, rejected_rewards

    
