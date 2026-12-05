## Prefill and decode

A request is served in two phases. The prefill runs the whole prompt through the model at once and produces the first output token. Each decode step after that runs only the newest token and produces the next one.

## Why the cache gives the same answer

In a decoder, an earlier token never looks at later tokens, so its key and value never change once computed. Storing them and reusing them gives exactly the same attention result as recomputing the whole sequence, with far less work per token. The price is memory, because the cache grows by one key row and one value row per token, in every layer.