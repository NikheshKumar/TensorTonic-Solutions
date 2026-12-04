## Why not accuracy?

In a typical recording most frames are not speech. A detector that always says no speech is right on most frames and still useless. Precision and recall look only at speech, from the detector's side and from the truth's side, so a detector cannot score well by ignoring one of them.

## Frame scores and segment scores

This problem scores every frame on its own, which is how many voice activity detection papers report results. Real systems often care about whole segments as well, for example whether every word was found at all. A detector can have a good frame F1 and still split one word into many short pieces, which the notebook shows and then fixes.