import numpy as np

def pca_project(X: list, n_components: int) -> np.ndarray:
    """
    Returns the projected samples as a float64 array.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]

    Xc = X - np.mean(X, axis=0)

    C = Xc.T @ Xc / (n-1)

    evals, evecs = np.linalg.eigh(C)

    idx = np.argsort(evals)[::-1][:n_components]
    Vk = evecs[:, idx]

    Z = Xc @ Vk

    return Z

    