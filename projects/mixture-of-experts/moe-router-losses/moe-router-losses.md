## Why the product f times P

f counts hard choices and has no gradient, while P is smooth. Their product is smallest when both are even, and its gradient pushes down the probability of experts that receive too many tokens. Switch Transformer used a weight of 0.01 on this loss.

## Why a z-loss

Large logits make the softmax's exponentials sensitive to rounding, and ST-MoE found that this caused training to diverge. Penalizing the squared log-sum-exp keeps the logits small without changing which expert wins; ST-MoE used a weight of 0.001.