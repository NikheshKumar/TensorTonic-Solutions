## The KV cache is the memory bottleneck

The vLLM paper (SOSP 2023) works out 800 KB per token for OPT 13B, or up to 1.6 GB for one 2048-token request. Weights are fixed, but the cache grows with every token of every request, so it decides how large the batch can be.

## Why reserving wastes memory

Systems that reserve room for the longest possible output leave most of it empty. vLLM measured that only 20.4% to 38.2% of KV cache memory held real tokens in such systems. Fixed-size blocks handed out on demand, the idea behind vLLM's PagedAttention, waste at most one partly filled block per request.