import numpy as np

def compute_perplexity(token_ids: list, logits: list) -> dict:
    """
    Returns a dictionary with token_probabilities, token_nlls, avg_nll, perplexity, and sequence_log_prob.
    """
    token_ids = np.asarray(token_ids, dtype=int)
    z = np.asarray(logits, dtype=np.float64)

    m = np.max(z, axis=1, keepdims=True)
    p = np.exp(z - m) / np.sum(np.exp(z - m), axis=1, keepdims=True)
    p = p[np.arange(z.shape[0]), token_ids[1:]]

    eps = 1e-12
    token_nll = -np.log(p+eps)

    l_avg = np.mean(token_nll)

    perp = np.exp(l_avg)

    slp = -np.sum(token_nll, axis=0)

    return {"token_probabilities": p.tolist(), "token_nlls": token_nll.tolist(), "avg_nll": float(l_avg), "perplexity": perp.tolist(), "sequence_log_prob": float(slp)}

    
    