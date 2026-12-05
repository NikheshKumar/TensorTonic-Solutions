## Why this loss

Radford et al. (2018) trained the first GPT to maximize the probability of each token given the tokens before it. Minimizing cross-entropy is the same thing written as a loss, and averaging it over every position means one window of T tokens gives T training examples.

## A useful baseline

An untrained model with tiny random weights gives every token nearly the same score, so its loss starts near log V. For a vocabulary of 65 characters that is about 4.17. Any loss below that means the model has learned something.