import numpy as np
from scipy.stats import norm

def clt_confidence_interval(data: list, confidence: float) -> list:
    """
    Returns the sample mean, standard error, and confidence-interval endpoints.
    """
    x = np.asarray(data, dtype=np.float64)
    n = x.shape[0]

    s = np.std(x, ddof=1)

    se = s/np.sqrt(n)

    z = norm.ppf((1.0 + confidence) / 2)

    mu = np.mean(x)

    lower, upper = mu - z*se, mu + z*se

    return [mu, se, lower, upper]
