from scipy.stats import norm

def normal_distribution(mu: float, sigma: float, x: float) -> dict:
    """
    Returns the z-score, CDF, PDF, and one-standard-deviation probability.
    """
    z = (x - mu) / sigma

    cdf = norm.cdf(z)

    pdf = norm.pdf(z) / sigma

    prob = norm.cdf(mu+sigma, loc=mu, scale=sigma) - norm.cdf(mu-sigma, loc=mu, scale=sigma)

    def f(z):
        return round(float(z), 4)

    return {"cdf":f(cdf), "pdf":f(pdf), "prob_within_1_std":f(prob), "z_score":f(z)}

    
