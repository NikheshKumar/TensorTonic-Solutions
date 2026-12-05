import math


def kv_cache_capacity(num_layers: int, num_kv_heads: int, head_dim: int, bytes_per_value: int,
                      memory_bytes: int, max_seq_len: int, block_size: int, request_lengths: list[int]) -> dict:
    """
    Returns the KV cache bytes per token and how many requests fit with reserved and with paged memory.
    """
    bpt = int(2.0 * num_layers * num_kv_heads * head_dim * bytes_per_value)
    max_seq_memory = max_seq_len * bpt
    rf = min(int(memory_bytes // max_seq_memory), len(request_lengths))

    tot = 0
    pf = 0
    
    for r in request_lengths:
        tot += math.ceil(r/block_size) * block_size * bpt
        if tot > memory_bytes:
            break
        pf += 1
        
    
    return {"bytes_per_token": bpt, "reserved_fit": rf, "paged_fit": pf}
