def merge_most_frequent(ids: list, new_id: int) -> tuple:
    """
    Returns (pair, new_ids): the most frequent neighbouring pair and the list with it merged.
    """
    vocab = {}
    n = len(ids)
    
    for i in range(n-1):
        vocab[(ids[i],ids[i+1])] = vocab.get((ids[i],ids[i+1]),0) + 1

    mf_pair = max(vocab, key=vocab.get)

    res = []

    i=0
    while i < n-1:
        if (ids[i], ids[i+1]) == mf_pair:
            res.append(new_id)
            i += 2

        else:
            res.append(ids[i])
            i += 1

    if i==n-1:
        res.append(ids[i])

    return mf_pair, res
