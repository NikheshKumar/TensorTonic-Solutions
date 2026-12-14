def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    # Write code here
    import numpy as np

    return (np.asarray(X) @ np.asarray(W) + np.asarray(b)).tolist()
            