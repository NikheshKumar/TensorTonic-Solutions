import numpy as np

def scaled_dot_product_attention(Q: list, K: list, V: list, mask: list | None = None, mode: str = 'forward', d_output: list | None = None) -> dict:
    """
    Returns forward results and optional backward gradients as a dictionary of lists.
    """
    def _softmax(z):
        z_max = np.max(z, axis=-1, keepdims=True)
        
        return np.exp(z - z_max) / np.sum(np.exp(z - z_max), axis=-1, keepdims=True)
        
    Q = np.asarray(Q, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)

    T, d_k = Q.shape
    S = K.shape[0]

    scores = Q @ K.T/np.sqrt(d_k)

    if mask:
        mask = np.asarray(mask, dtype=bool)
        scores = np.where(~mask, -1e9, scores)

    weights = _softmax(scores)

    out = weights @ V

    res = {"output":out.tolist(), "attention_weights":weights.tolist()}

    if mode == "backward":
        if d_output is None:
            raise ValueError

        d_out = np.asarray(d_output, dtype=np.float64)     

        dW = d_out @ V.T                             
        dV = weights.T @ d_out
        dS = weights * (dW - np.sum(weights * dW, axis=-1, keepdims=True))/np.sqrt(d_k)

        dQ = dS @ K
        dK = dS.T @ Q

        res["dQ"] = dQ.tolist()
        res["dK"] = dK.tolist()
        res["dV"] = dV.tolist()

    return res
