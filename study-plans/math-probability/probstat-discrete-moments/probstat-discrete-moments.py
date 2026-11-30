import numpy as np

def discrete_moments(values: list, probabilities: list) -> list:
    """
    Returns the first moment, second moment, variance, and standard deviation.
    """
    values = np.asarray(values, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    m1 = np.sum(values*probabilities)

    m2 = np.sum((values**2)*probabilities)

    var = m2 - m1**2

    return [m1, m2, var, np.sqrt(var)]
    
