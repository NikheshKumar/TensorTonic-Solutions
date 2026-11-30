import numpy as np

def discrete_moments(values: list, probabilities: list) -> list:
    """
    Returns the first moment, second moment, variance, and standard deviation.
    """
    values = np.asarray(values, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    m1 = np.sum(values*probabilities)

    m2 = np.sum((values**2)*probabilities)

    var = max(0.0, m2 - m1**2)

    return [np.round(t,4) for t in [m1, m2, var, np.sqrt(var)]]
    
