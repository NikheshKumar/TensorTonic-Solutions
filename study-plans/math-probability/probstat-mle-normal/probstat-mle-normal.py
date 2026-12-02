import numpy as np

def mle_normal(data: list) -> dict:
    """
    Returns the normal-distribution MLEs mu_mle and sigma_mle.
    """
    x = np.asarray(data, dtype=np.float64)

    mu = np.mean(x)

    sigma = np.std(x, ddof=0)

    return {"mu_mle":mu, "sigma_mle":sigma}
