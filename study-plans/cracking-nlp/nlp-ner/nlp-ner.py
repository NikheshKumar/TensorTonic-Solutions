def named_entity_recognition(sentences: list, entity_dict: dict) -> list:
    """
    Returns one list of tag strings per sentence.
    """
    res = []
    for s in sentences:
        temp = []
        for c in s:
            if c in entity_dict:
                temp.append(entity_dict[c])
            else:
                temp.append("O")

        res.append(temp)

    return res