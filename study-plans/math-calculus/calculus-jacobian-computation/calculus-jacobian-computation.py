def jacobian_3d(x: float, y: float, z: float) -> list:
    """
    Returns the 3 by 3 Jacobian as a nested list.
    """
    row0 = [2.0*x*y, x**2, 0.0]
    row1 = [0.0, 2.0*y, 1.0]
    row2 = [z**2, 0.0, 2.0*x*z]

    J = [row0, row1, row2]

    return J