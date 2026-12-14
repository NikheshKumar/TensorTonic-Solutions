def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    # Write code here
    Y = [[0]*len(W[0]) for _ in range(len(X))]

    cols = list(zip(*W))
    
    for i in range(len(X)):
        for j in range(len(W[0])):
            Y[i][j] = sum(x*w for x,w in zip(X[i], cols[j])) + b[j]


    return Y
            