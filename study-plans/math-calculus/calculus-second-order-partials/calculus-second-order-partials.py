import numpy as np

def second_order_partials(x: float, y: float) -> dict:
    """
    Returns the two pure second-order partial derivatives.
    """
    d2fx = -(y**2)*np.sin(x*y)
    d2fy = -(x**2)*np.sin(x*y)

    return {"d2f_dx2":float(d2fx), "d2f_dy2":float(d2fy)}

    