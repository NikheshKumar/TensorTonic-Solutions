def build_vocabulary(corpus: list, max_vocab_size: int) -> dict:
    """
    Returns a dictionary with vocab (token IDs) and encoded (integer lists).
    """
    from collections import Counter

    UNK = "<unk>"
    PAD = "<pad>"

    f = Counter(word for doc in corpus for word in doc)
    ranked = sorted(f.items(), key=lambda k: (-k[1], k[0]))
    ranked = [(word, count) for word, count in ranked if word not in [PAD,UNK]]
    ranked = ranked[:max_vocab_size-2]

    vocab = {PAD:0, UNK:1}
    
    for word, i in ranked:
        vocab[word] = len(vocab)

    enc = [[vocab.get(word,1) for word in doc] for doc in corpus]
 

    return {"vocab":vocab, "encoded":enc}