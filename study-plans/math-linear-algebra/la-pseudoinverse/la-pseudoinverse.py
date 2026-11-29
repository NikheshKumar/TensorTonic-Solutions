import numpy as np

def pseudoinverse(A: list) -> np.ndarray:
    """
    Returns the Moore-Penrose pseudoinverse as a float64 array.
    """
    A = np.asarray(A, dtype=np.float64)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)

    m, n = A.shape
    k = S.shape[0]

    eps = 1e-10
    S = np.where(S>=eps, 1.0/S, 0.0)
    sigma = np.diag(S)

    A_inv = Vt.T @ sigma.T @ U.T

    return A_inv

    