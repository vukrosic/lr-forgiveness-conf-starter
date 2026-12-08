# Closest published work

Closest paper: Wortsman et al. 2023 (arXiv 2309.14322, "Small-scale proxies for large-scale Transformer training instabilities"): defines learning-rate sensitivity as the mean loss gap to the best rate over a range of rates, and measures how it changes with model size and with fixes such as QK-layernorm, z-loss, warmup and muP. It does not split a too-high rate from a too-low rate, does not fit the gap against training steps, and does not split the gap by optimizer group.

Verdict: PARTLY KNOWN. Loss-vs-rate curves with a wide basin are common (Wortsman et al. 2023; Yang et al. 2022, arXiv 2203.03466, muP keeps the basin shape across width). The best rate falling with training length is known (Bjorck et al. 2024, arXiv 2409.19913). The convex-optimization bound predicts a gap that falls as steps^-1/2 and is symmetric in log rate (Schaipp et al. 2025, arXiv 2501.18965). The learning-rate area law (Tissue et al. 2024, arXiv 2408.11029) treats a lower rate as fewer effective steps.

Gap this starter takes: the extra loss of 2x, 0.5x and 0.25x the best rate measured against training steps (25-4,096) and width (8-128) on 148 + 137 reused sweeps, a fitted knee-then-power rule for each side, and a control that holds the output and embedding rates fixed and moves only the hidden-matrix rate. Not tested here: Adam alone, models above 7.4M parameters, GPU runs.
