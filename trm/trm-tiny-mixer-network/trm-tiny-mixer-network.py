import torch
import torch.nn.functional as F

def tiny_mixer_network(h: torch.Tensor, token_gate: torch.Tensor, token_up: torch.Tensor, token_down: torch.Tensor, channel_gate: torch.Tensor, channel_up: torch.Tensor, channel_down: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    Returns the hidden states after every attention-free TRM layer.
    """
    def gain_free_rms(x):
        return x * torch.rsqrt(torch.mean(x**2, dim=-1, keepdim=True) + eps)

    B, L, D = h.shape
    dt = h.dtype
    
    h_dd = h
    num_layers = token_gate.shape[0]

    for l in range(num_layers):

        A = h_dd.transpose(1,2)

        A_dash = A + (F.silu(A @ token_gate[l]) * (A @ token_up[l])) @ token_down[l]
    
        A_dash = gain_free_rms(A_dash)
    
        h_dash = A_dash.transpose(1,2)
    
        h_dd = h_dash + (F.silu(h_dash @ channel_gate[l]) * (h_dash @ channel_up[l])) @ channel_down[l]
    
        h_dd = gain_free_rms(h_dd)

    return h_dd.to(dt)
    