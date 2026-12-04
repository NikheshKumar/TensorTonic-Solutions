## Why several heads

Vaswani et al. (2017) found that several attention heads of width D / H work better than one head of width D, for about the same cost, because each head can learn its own attention pattern. Studies of trained models find heads that, for example, mostly look at the previous token.

## The two reshapes are the whole trick

The heads are not separate layers. They are slices of the same D numbers, so splitting is a reshape and a transpose, and merging is the reverse. Most bugs in hand-written attention are a reshape without its transpose, which runs without error and silently mixes positions together.