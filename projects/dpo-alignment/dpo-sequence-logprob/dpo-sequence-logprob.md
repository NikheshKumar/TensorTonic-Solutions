## Why sum log-probabilities

The probability of a whole reply is the product of its token probabilities, which quickly becomes too small for floating point numbers. The log of a product is the sum of the logs, so models work with log-probabilities instead.

## Why mask the prompt

In a preference pair both replies follow the same prompt. Including the prompt would add the same number to both scores, so it would cancel in DPO anyway, but it would still blur the numbers you log and waste work. Padding must be removed for a stronger reason, because it is not part of the reply at all. The Hugging Face TRL library builds the same mask, with zeros over prompt and padding tokens.