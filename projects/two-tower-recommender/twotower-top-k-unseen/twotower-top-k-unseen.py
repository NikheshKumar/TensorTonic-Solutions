import torch


def top_k_unseen(scores: torch.Tensor, seen_items: list[list[int]], k: int) -> list[list[int]]:
    """
    Returns each user's k highest-scoring items that are not in their seen list.
    """
    res = []
    I = scores.shape[1]
    for i, s in enumerate(seen_items):
        seen = set(s)
        unseen = [i for i in range(I) if i not in seen]
        unseen = sorted(unseen, key = lambda x:(float(-scores[i][x].item()), x))
        res.append(unseen[:k])

    return res
        
        
    
