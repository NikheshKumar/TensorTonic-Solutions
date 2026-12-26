import math

def distance_metric(x: list, y: list, metric: str, p: float = 2) -> float:
    """
    Returns the selected distance as a float. Rounding it is optional.
    """
    if metric=="euclidean":
        d = sum((a-b)**2 for a,b in zip(x,y))
        d = math.sqrt(d)
        return d

    if metric=="manhattan":
        d = sum(abs(a-b) for a,b in zip(x,y))
        return d

    if metric=="cosine":
        x_norm = math.sqrt(sum(a**2 for a in x))
        y_norm = math.sqrt(sum(b**2 for b in y))
        if x_norm == 0.0 or y_norm == 0.0:
            return 0.0

        else:
            return 1.0 - sum(a*b for a,b in zip(x,y)) / (x_norm * y_norm)

    if metric=="chebyshev":
        return max([abs(a-b) for a,b in zip(x,y)])

    if metric=="minkowski":
        d = sum(abs((a-b)**p) for a,b in zip(x,y))
        d = math.pow(d, 1.0/p)
        return d
        
