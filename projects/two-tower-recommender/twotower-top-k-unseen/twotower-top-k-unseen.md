## Why mask seen items

The held-out items in an offline test are, by construction, items the user did not choose in training. If the training items stay in the ranking, they take up slots that could never count as hits, and the model looks worse than it is. In a product, showing someone what they just bought or watched is rarely helpful either.

## How this runs at scale

Here every score is computed and sorted. With millions of items, production systems store the item vectors in an approximate nearest neighbor index that finds high dot products without scoring every item, and they usually ask for more than k results so that enough remain after filtering. YouTube's 2016 system served its candidate generator this way.

## Ties

Tied scores are common when scores are rounded or when a baseline gives many items the same value. A fixed tie rule makes results reproducible, so two runs of the same model return the same list.