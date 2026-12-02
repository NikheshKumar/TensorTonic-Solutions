from scipy.stats import norm

def normal_distribution(mu: float, sigma: float, x: float) -> dict:
    """
    Returns the z-score, CDF, PDF, and one-standard-deviation probability.
    """
    z = (x - mu) / sigma

    cdf = norm.cdf(z)

    pdf = norm.pdf(z) / sigma

    prob = norm.cdf(1.0) - norm.cdf(-1.0)

    return {"cdf":cdf, "pdf":pdf, "prob_within_1_std":prob, "z_score":z}

    
