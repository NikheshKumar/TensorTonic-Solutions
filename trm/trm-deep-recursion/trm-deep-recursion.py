import torch

def tiny_net(h: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Returns the stand-in TRM network output with the same shape as h.
    """
    for layer in range(params["w_gate"].shape[0]):
        gate = torch.nn.functional.silu(h @ params["w_gate"][layer])
        up = h @ params["w_up"][layer]
        h = h + (gate * up) @ params["w_down"][layer]
        h = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-5)
    return h

def latent_recursion(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, n: int, params: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the refined answer and the final latent after one recursion process.
    """
    for _ in range(n):
        z = tiny_net(x + y + z, params)
    y = tiny_net(y + z, params)
    return y, z

def deep_recursion(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, n: int, T: int, params: dict[str, torch.Tensor], prefix_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the detached answer carry, the detached latent carry, the answer logits, and the halting logits.
    """
    
    with torch.no_grad():
        for i in range(T-1):
            y,z = latent_recursion(x, y, z, n, params)

   
    y, z = latent_recursion(x,y,z, n, params)

    Y_hat = y[:, prefix_len:] @ params["w_out"]

    halting_logits = y[:, 0] @ params["w_halt"] + params["b_halt"]

    return y.detach(), z.detach(), Y_hat, halting_logits
            
            
