import numpy as np

def softmax_stability_analysis(z: list) -> dict:
    """
    Returns direct and stable softmax results with an issue flag.
    """
    z = np.asarray(z, dtype=np.float64)

    max_vals_per_row = np.max(z, axis=0)

    num = np.exp(z-max_vals_per_row)

    den = np.sum(num, axis=-1)

    naive = np.exp(z)/np.sum(np.exp(z), axis=-1)

    res = {"naive":naive, "stable":num/den}
                             
    if np.isnan(naive).any() or (not np.isfinite(naive).all()) or np.abs(np.sum(naive, axis=-1) - 1.0)>1e-6:
        res["naive_has_issues"]=True
    else:
        res["naive_has_issues"]=False

    return res
        
                             

    
