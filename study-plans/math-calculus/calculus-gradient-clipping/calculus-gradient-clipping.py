import numpy as np

def gradient_clipping(gradients: list, max_norm: float) -> dict:
    """
    Returns clipped gradients, norms, and clipping checks.
    """
    def converter(g):
        return np.asarray(g, dtype=np.float64)

    sum_sq = sum(float((converter(g)**2).sum()) for g in gradients)
    global_norm = float(np.sqrt(sum_sq))

    if global_norm > 1e-12:
        scale = min(1.0, max_norm/global_norm)
    else:
        scale = 1.0

    clipped_g = [converter(g) * scale for g in gradients]

    clipped_global_norm = float(global_norm * scale)

    was_clipped = bool(global_norm > max_norm)

    if clipped_global_norm > 0.0 and global_norm > 0.0:
        flat_clipped_g = np.concatenate([c.ravel() for c in clipped_g])
        flat_gradients = np.concatenate([converter(g).ravel() for g in gradients])
        
        dp = bool(np.allclose(flat_clipped_g/clipped_global_norm, flat_gradients/global_norm, 1e-6))
    else:
        dp = True

    return { "clipped_global_norm": clipped_global_norm , "clipped_gradients":[c.tolist() for c in clipped_g] , "direction_preserved":dp, "original_global_norm": global_norm, "was_clipped":was_clipped }
    
