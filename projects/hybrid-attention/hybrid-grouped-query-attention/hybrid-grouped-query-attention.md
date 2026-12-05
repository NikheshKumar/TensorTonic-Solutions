## Why share keys and values

When generating text, the cost of each new token is mostly reading the KV cache from memory, and the cache holds one key and one value vector per head per token. Sharing them across query heads shrinks the cache, and the reading, by the group size.

## How much it saves

Llama 3.1 8B has 32 query heads but 8 key and value heads, so its cache is 4 times smaller than with 32 of each, at 128 KB per token instead of 512 KB. Multi-query attention, with a single key and value head, would be 32 times smaller, but Ainslie et al. found it can cost quality; GQA gets close to multi-head quality at close to multi-query speed.

## Order matters

The grouping must match how the model was trained. Query heads 0 to g - 1 belong to key head 0, which is what repeat_interleave produces. PyTorch's scaled_dot_product_attention with enable_gqa=True uses the same convention.