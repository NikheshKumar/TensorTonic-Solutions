import torch

def token_log_probs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Returns the log-softmax probability of each target token.
    """
    return torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

def llada_conditional_log_likelihood(sequence: torch.Tensor, prompt_length: int, mask_counts: torch.Tensor, permutations: torch.Tensor, logits: torch.Tensor, mask_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the noisy copies, the per-sample estimates and their mean.
    """
    P = prompt_length
    L = sequence.shape[0] - P
    K = mask_counts.shape[0]

    m = permutations < mask_counts[:, None]

    prompt   = sequence[:P]                                    
    response = sequence[P:]                                    

    prompt_rep = prompt.unsqueeze(0).expand(K, P)              
    response_rep = response.unsqueeze(0).expand(K, L)          

    response_noisy = torch.where(m, torch.full_like(response_rep, mask_id), response_rep)
    noisy = torch.cat([prompt_rep, response_noisy], dim=1)     
    
    targets = response_rep                                 
    response_logits = logits[:, P:]                                
    tlp = token_log_probs(response_logits, targets)  
 
    masked_lp = m.to(tlp.dtype) * tlp            
    sum_lp = masked_lp.sum(dim=-1)                          

    c = mask_counts.to(tlp.dtype).clamp_min(1.0)            
    e = (L / c) * sum_lp                               

    est_final = e.mean() 

    return noisy, e, est_final
