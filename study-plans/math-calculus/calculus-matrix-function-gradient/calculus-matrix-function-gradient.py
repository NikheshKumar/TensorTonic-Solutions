def matrix_polynomial_gradient(x: float) -> list:
    """
    Returns the 3 by 3 entrywise derivative matrix.
    """
    M = [[0] * 3 for _ in range(3)]
    
    for i in range(1,4):
        for j in range(1,4):
            M[i-1][j-1] = (i+j-1)*(x**(i+j-2))

    return M