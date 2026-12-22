def bag_of_words(corpus: list) -> dict:
    """
    Returns a dictionary with vocab (token indices) and vectors (integer count lists).
    """
    words = set(w for sentences in corpus for w in sentences)

    new = [w for w in words]
    new.sort()

    vocab = {w:i for i,w in enumerate(new)}

    vectors = []

    for sentence in corpus:
        v = [0]*len(vocab)
        for i in range(len(sentence)):
            v[vocab[sentence[i]]]+=1
        vectors.append(v)

    return {"vocab":vocab, "vectors":vectors}
        