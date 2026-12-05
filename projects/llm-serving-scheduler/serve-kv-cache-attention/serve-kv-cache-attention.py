import math
import torch


def attend_with_cache(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      cache_k: torch.Tensor, cache_v: torch.Tensor) -> dict:
    """
    Returns the attention output for the new token and the caches with its key and value added.
    """
    T,d = cache_k.shape

    cache_k = torch.cat([cache_k, k[None, :]], dim=0) #(T+1,)
    cache_v = torch.cat([cache_v,v[None, :]], dim=0) #(T+1,)

    scores = cache_k @ q /math.sqrt(d)  #  (T+1,d) x (d,) = (T+1,)

    weights = torch.softmax(scores, dim=-1)

    output = weights @ cache_v # (T+1,) x (T+1,d) = (d,)

    return {"output":output, "cache_k":cache_k, "cache_v":cache_v}
