# Research direction

- Question (one sentence): How much loss does 2x or 0.25x the best learning rate cost, and how fast does that cost shrink with steps and width?
- One-sentence result: A rate 2x too high costs little and fades as steps^-0.5 from the start; a rate 4x too low costs about four times more, stays flat until about 120 steps, grows with width, and comes mostly from the Adam-trained output layer.
- Findings (numbers, runs, how they were checked):
  - 744 shared-rate sweeps (7,340 runs) from the run index, 18k-7.4M parameters, 25-4,096 steps; 0 new training runs.
  - 0.25x costs more than 2x in 97% of sweeps; median ratio 2.9-6.3 across step ranges (3.4-5.6 below 160 steps).
  - Steps slopes (fixed effects, 39 families, 90% family bootstrap): 2x -0.50 [-0.62, -0.38]; 0.25x -0.13 overall, -0.08 in 33 families that end by 300 steps, -0.64 [-0.86, -0.46] in the 6 families that go past 300 steps.
  - Width slopes (35 families, widths 8-128): 2x 0.03 [-0.07, 0.13]; 0.25x 0.19 [0.14, 0.23].
  - Control: output and embedding rates held fixed, 0.25x cost 0.30 to 0.013 (43 pairs, all lower); output alone 0.38 to 0.11 (12 pairs); embedding alone no change (4 pairs).
  - Rule scores in baselines/README.md. Reproduce: 12 logged runs rerun on a CPU server, 12/12 exact.
- Who it is for (one sentence): Anyone who tunes the learning rate on a short or narrow run and must decide which way to round and how far to trust it at longer runs.
- What is not shown yet: GPU check, sizes above 7.4M parameters, Adam on every layer, more long-run families (the knee at 120 steps is the weakest number), width families past 300 steps.
