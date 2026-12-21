def ordinal_encoding(values: list, ordering: list) -> list:
    """
    Returns the ordinal index of every input value.
    """
    # Write code here
    dictionary = {c:i for i,c in enumerate(ordering)}

    ans = []

    for v in values:
        ans.append(dictionary[v])

    return ans
        