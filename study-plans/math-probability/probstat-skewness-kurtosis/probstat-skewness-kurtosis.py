import numpy as np

def skewness_kurtosis(data: list) -> dict:
    """
    Returns adjusted statistics and their interpretations in a dictionary.
    """
    x = np.asarray(data, dtype=np.float64)
    n = x.shape[0]

    mu = np.mean(x)
    s = np.std(x, ddof=1)

    g1 = n/((n-1)*(n-2)) * np.sum(((x-mu)/s)**3)
    g1 = round(float(g1),4)

    g2 = n*(n+1)/((n-1)*(n-2)*(n-3)) * np.sum(((x-mu)/s)**4)

    g2 = g2 - 3.0*(n-1)**2/((n-2)*(n-3))
    g2 = round(float(g2),4)

    i1 = "right-skewed" if g1 > 0.5 else "left-skewed" if g1<-0.5 else "approximately symmetric"

    i2 = "leptokurtic" if g2>1.0 else "platykurtic" if g2<-1.0 else "mesokurtic"

    return {"skewness":g1, "kurtosis":g2, "skew_interpretation":i1, "kurtosis_interpretation":i2}