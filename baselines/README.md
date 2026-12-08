# Baselines: how much loss does 2x or 0.25x the best learning rate cost, and how does that cost change with steps and width?

Score on this pack's test: each rule predicts the extra loss over the best rate at a longer run (or a wider model) from the extra loss at the shortest run (or narrowest model) of the same family. Score = mean absolute error over 109 steps predictions in 39 families (102 width predictions in 35 families). Lower is better. Computed by analysis/forgiveness.py, stored in runs/summary.json.

| # | Method or rule | Source | What it predicts | How to score it here | 2x | 0.5x | 0.25x |
|---|---|---|---|---|---|---|---|
| 1 | Shape transfer (constant cost) | Yang et al. 2022, muP (arXiv:2203.03466); Wortsman et al. 2023 (arXiv:2309.14322) | The loss-against-rate curve keeps its shape, so the extra loss at c x best stays the same with steps and width | Predict the shortest run's cost for every longer run | 0.041 | 0.031 | 0.089 |
| 2 | Convex bound, steps^-1/2 | Schaipp et al. 2025 (arXiv:2501.18965) | Suboptimality of a misset rate falls as one over the square root of steps, the same on both sides | cost(T) = cost(T0) (T/T0)^-0.5 | 0.027 | 0.039 | 0.161 |
| 3 | Learning-rate area law | Tissue et al. 2024 (arXiv:2408.11029) | Loss depends on the summed rate; a rate c x best acts like c x the steps | cost(T) = L*(cT) - L*(T), with L*(T) interpolated from the family's best losses (log-log, extrapolated at the ends) | 0.056 | 0.235 | 0.340 |
| 4 | Effective-step rescaling | steps term of Kaplan et al. 2020 (arXiv:2001.08361) | A misset rate multiplies the effective steps by one fitted factor k per side | cost(T) from the same power law in effective steps, k fitted over all families | 0.033 | 0.025 | 0.084 |
| 5 | Best rate falls with training length | Bjorck et al. 2024 (arXiv:2409.19913) | The best rate drifts down as runs get longer, so a rate tuned short becomes "too high" | Not a cost predictor; checked instead: within our 39 steps families the best rate falls as steps^-0.25 (90% interval -0.32 to -0.16), in 95% of families | n/a | n/a | n/a |
| | Knee-then-power rule (this paper, in-sample) | this pack | Flat until K steps, then (T/K)^b; K = 51 / 75 / 120 steps, b = -0.70 / -0.61 / -0.54 for 2x / 0.5x / 0.25x | Anchored at the shortest run like the others | 0.023 | 0.026 | 0.083 |

Width (102 predictions): constant in width (rule 1) scores 0.028 / 0.046 / 0.107 for 2x / 0.5x / 0.25x; a fitted width exponent (0.03 / 0.26 / 0.19) scores 0.028 / 0.038 / 0.068.

Control (not a rule): holding the output and embedding Adam rates fixed cuts the median 0.25x cost from 0.30 to 0.013 in 43 matched pairs.
