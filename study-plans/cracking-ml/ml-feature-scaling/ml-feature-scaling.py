import numpy as np

def feature_scale(X: list, method: str = "minmax") -> list:
    """
    Returns the independently scaled feature columns.
    """
    x = np.asarray(X, dtype=np.float64)
    
    if method=="minmax":
        num = x - np.min(x, axis=0, keepdims=True)
        den = np.max(x, axis=0, keepdims=True) - np.min(x, axis=0, keepdims=True)
        return np.round(np.where(den!=0, num/den, 0.0),4).tolist()


    if method=="standard":
        mu = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True, ddof=0)

        return np.round(np.where(std!=0, (x-mu)/std, 0.0),4).tolist()



        
