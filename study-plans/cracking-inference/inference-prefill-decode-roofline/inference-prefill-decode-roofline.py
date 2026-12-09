import torch

def analyze_prefill_decode_roofline(
    d_model: int,
    num_layers: int,
    batch_size: int,
    prompt_length: int,
    generated_length: int,
    element_size: int,
    peak_flops: float,
    memory_bandwidth: float,
) -> torch.Tensor:
    """
    Returns a float64 (2, 5) tensor: prefill/decode rows; FLOPs, bytes, FLOP/byte, FLOP/s, seconds.
    """
    def compute(k, l):
        
        N = 12*num_layers*(d_model**2)

        T = batch_size * l
    
        F = 2*N*T

        M = k * N * element_size
    
        I = F / M 
    
        A = min(peak_flops, memory_bandwidth * I)
    
        t = F / A

        return torch.tensor([F, M, I, A, t], dtype=torch.float64)

    prefill = compute(k=1.0, l=prompt_length)
    decode = compute(k=generated_length, l=generated_length)

    out = torch.stack([prefill, decode], dim=0)

    return out

    
    
