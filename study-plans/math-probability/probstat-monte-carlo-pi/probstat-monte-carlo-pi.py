import numpy as np

def monte_carlo_pi(n_points: int, seed: int) -> dict:
    """
    Returns the pi estimate and its absolute error.
    """
    rng = np.random.default_rng(seed)
    
    arr = rng.random((n_points,2), dtype=np.float64)

    mask = (arr ** 2).sum(axis=1) <= 1.0
    count = int(np.sum(mask))

    est = 4*count/n_points

    err = abs(est-np.pi)

    return {"error":float(err), "estimate":float(est)}

    
