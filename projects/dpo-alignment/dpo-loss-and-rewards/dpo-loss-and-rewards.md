## From RLHF to one loss

RLHF maximizes reward minus beta times the KL divergence from the reference. Its best policy is the reference reweighted by e to the power (reward / beta). Solving that for the reward gives reward = beta times the log ratio of policy to reference, plus a term that depends only on the prompt. In the Bradley-Terry model that prompt term cancels between the two replies, which leaves the DPO loss.

## What the gradient does

The gradient raises the log-probability of the chosen reply and lowers the rejected one, weighted by beta times sigmoid(rejected reward - chosen reward). Pairs the model still gets wrong count most, and once a pair's reward gap is several units its push fades away. Because of the beta factor, the size of each update also depends on the learning rate you pair with beta. Nothing in the loss says the chosen log-probability must go up, only that the gap must grow, so both can fall together, which is often seen in practice.