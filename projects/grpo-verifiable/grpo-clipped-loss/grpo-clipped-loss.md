## Why clip

Taking several gradient steps on answers sampled by an older model is only safe while the model stays close to that older model. PPO (Schulman et al., 2017) bounds the step by clipping the probability ratio, so tokens whose ratio already moved past 1 + epsilon (for a positive advantage) or below 1 - epsilon (for a negative one) stop contributing. GRPO keeps this clipped objective and replaces PPO's learned value baseline with the group average.

## Per answer, then per batch

The original GRPO averages tokens within each answer before averaging answers. Dr. GRPO and DAPO argue this weighting is biased by answer length, which the length normalization problem explores.