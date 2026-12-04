## Why subwords

A model that reads characters needs long sequences for short texts. A model that reads whole words cannot handle a word it never saw. Subword tokens sit between the two, because common words become one token and rare words are spelled with a few pieces.

## Where it comes from

Sennrich, Haddow and Birch (2016) adapted byte pair encoding, an old compression method, to build subword vocabularies for translation. GPT-2 runs the same merges on raw bytes, so every string can be encoded. Training a tokenizer is this one step repeated until the vocabulary has the size you want.