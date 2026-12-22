# Softmax Numerical Stability & Log-Sum-Exp

Softmax turns a group of scores, called logits, into probabilities by assigning each score an exponential weight and dividing by the total weight. Only score differences affect the probabilities. The absolute sizes of the scores still matter to a computer with limited numerical range.

## A common shift cancels

Let $z_i$ be the score for class $i$, and let $c$ be any shared shift. The weight after shifting is

$$
e^{z_i-c}=e^{-c}e^{z_i}.
$$

Every weight acquires the same positive factor, so the total weight acquires it too. The factor cancels in every probability.

For scores $b$ and $b+\log 3$, with natural logarithm and any real baseline $b$, the second weight is three times the first. Subtracting the larger score gives weights $1/3$ and $1$. Their total is $4/3$, producing probabilities $1/4$ and $3/4$ regardless of the original baseline.

## When the denominator fails

If $b=800$, both direct weights exceed the largest finite number in double precision. Dividing infinity by infinity produces an undefined value. If $b=-800$, both weights round to zero and the ratio becomes zero divided by zero.

Even if every weight is finite, adding large weights can overflow. Dividing each weight by an infinite total gives a row of zeros. Each entry looks plausible on its own, but together they assign no probability to any class.

Choosing the largest logit as the shift makes at least one weight exactly one and every other weight at most one. Some tiny weights may still round to zero, but the denominator stays positive. A zero probability alone is a finite result.

When comparing the two methods, keep their arithmetic independent. Correcting the direct calculation before observing its result would hide the very failure being studied.

## Why log-sum-exp adds the shift back

The log of the total weight appears in classification loss. Let $m$ be the largest score and $S$ the sum of the shifted weights. The original total is $e^m S$, so its logarithm is $m+\log S$. The shift cancels in normalized probabilities but survives in the logarithm of the total. This distinction lets a loss remain finite even when a rounded probability would give an undefined logarithm.