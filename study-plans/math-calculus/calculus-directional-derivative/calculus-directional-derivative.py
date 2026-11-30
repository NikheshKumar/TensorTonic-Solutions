import numpy as np

def directional_derivative_analysis(w: list, v: list) -> dict:
    """
    Returns gradient and directional steepest-descent data.
    """
    w = np.asarray(w, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)

    grad = np.asarray([2.0 * w[0], 6.0 * w[1]], dtype=np.float64)

    d = np.dot(grad, v)

    norm = np.linalg.norm(grad)
    
    steep = - grad / norm if norm >1e-12 else np.zeros_like(grad)

    m = -norm if np.linalg.norm(grad)>1e-12 else 0.0

    return {"gradient":grad, "directional_derivative":d, "steepest_descent_direction":steep, "max_descent_rate":m}