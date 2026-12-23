import torch

def kl_regularized_policy_objective(
    policy_log_probs: torch.Tensor, reference_log_probs: torch.Tensor,
    rewards: torch.Tensor, response_mask: torch.Tensor, beta: int | float,
) -> dict:
    """
    Returns a dict: objective (scalar), penalized_rewards and sampled_divergences (float32 tensors).
    """
    B, T = policy_log_probs.shape
    device = policy_log_probs.device
    
    ssd = torch.sum(response_mask * (policy_log_probs.double() - reference_log_probs.double()), dim=-1)

    penalized_reward = rewards.double() - beta * ssd

    J = torch.tensor(0.0, dtype=torch.float64, device=device)

    if B>0:
        J = torch.mean(penalized_reward, dim=-1)

    return {"objective":J.to(torch.float32), "penalized_rewards":penalized_reward.to(torch.float32), "sampled_divergences":ssd.to(torch.float32)}
