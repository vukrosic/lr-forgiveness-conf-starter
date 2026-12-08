# Longer Runs Forgive a Too-High Learning Rate Sooner Than a Too-Low One

## Abstract

A learning rate twice too high and one four times too low both cost loss, but the two mistakes fade differently as training gets longer. We reuse 744 learning-rate sweeps of a small transformer in which one rate drives Muon on the hidden matrices and Adam on the embedding, output head and norms. The extra loss of a rate twice too high starts small, falls from the first runs on, roughly as one over the square root of steps, and does not change with width. The extra loss of a rate four times too low is about four times larger, stays flat until roughly 120 steps, and grows with width. Holding the output and embedding rates fixed removes most of the low-rate cost. Wortsman et al. (2023) measured one averaged sensitivity against model size; we split the two sides, fit them against steps and width, and compare five published rules. Main limit: the late fall of the low-rate cost rests on few long-run families, and all runs are small CPU runs with no Adam-only or GPU check.

![](figs/fig1.png)

**Figure 1.** A rate four times too low costs more than a rate twice too high, and stays costly for longer. (a) Extra loss over the best rate of the same sweep, against training steps, both axes logarithmic. Each thin line is one family: sweeps that share every setting except the number of steps. Red is a rate 2x the best, blue is 0.25x. Thick lines are the fitted rule of Section 3.1, drawn through the median of the 80-160-step sweeps; the dotted line is the steps^-1/2 convex bound. The lines show the within-family shape; families that reach long runs sit higher than the median. Weakest setting: beyond 300 steps only 6 families remain. (b) Control. Median extra loss at 0.25x the best rate, in sweeps where one rate is shared by every layer (grey) and in matched sweeps where the output rate, or the output and embedding rates, are held at a fixed value while the shared rate moves (colour). The embedding-only pairs are only 4.

## 1 Introduction

The learning rate is the size of each update step. A one-GPU researcher usually tunes it on a short run and then trains longer, or tunes it on a small model and then makes the model wider. Two questions follow: if the tuned rate is off by a factor of 2 or 4, how much loss does that cost, and does the cost grow or shrink when the run gets longer or the model wider? The common working belief is that the loss-against-rate curve has a wide flat bottom, so a factor of 2 hardly matters (Wortsman et al., 2023; Yang et al., 2022). The convex-optimization bound of Schaipp et al. (2025) predicts that the cost of a wrong rate shrinks as one over the square root of steps and is the same on both sides of the best rate.

We measure the extra loss at 2x, 0.5x and 0.25x the best rate in 744 reused sweeps and find:

1. **The two sides differ.** In 97% of sweeps a rate 4x too low costs more than a rate 2x too high. Before 120 steps the median low-rate cost is 3 to 6 times the high-rate cost (Section 3.1).
2. **The high side fades from the start; the low side waits.** The 2x cost falls as steps^-0.50 (90% interval -0.62 to -0.38, 39 families). The 0.25x cost is flat until about 120 steps (slope -0.08 in the 33 short families) and falls afterwards (steps^-0.64, 6 long families). A knee-then-power rule fits both sides (Section 3.1).
3. **Width hurts only the low side.** Across widths 8 to 128 the 2x cost does not change with width (exponent 0.03, interval -0.07 to 0.13), while the 0.25x cost grows as width^0.19 (0.14 to 0.23, 35 families) (Section 3.2).
4. **The low-rate cost comes from the Adam-trained output layer.** When the output and embedding rates are held fixed and only the remaining rate moves, the 0.25x cost drops from 0.30 to 0.013 (43 matched pairs, lower in every pair) (Section 3.3).

Who it is for: anyone who tunes a learning rate on a short or narrow run and needs to know which way to round when unsure (round up, not down), and how far the tuned value can be trusted at a longer run.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm (in 590 of the 744 main sweeps), a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains. By default one learning rate is used by both optimizers. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens. The runs come from earlier studies on the same code and vary width (8 to 256), depth (1 to 32 layers), batch (2 to 128 sequences), sequence length (32 to 256), steps (25 to 4,096) and schedule.

**Sweeps.** We group all logged runs that share every setting except the learning rate, filling unset settings with the code defaults. A run that diverged or ended above a loss of 20 counts as missing. A sweep is kept if it has at least 4 rates, its lowest loss is not at either end of the grid, and the grid covers 0.25x to 2x the best rate. The main set is the 744 kept sweeps with one shared rate, no weight decay and fresh data (7,340 runs). The median grid step is a factor of 1.41.

**Best rate and cost.** The best rate is the vertex of a parabola in log rate through the lowest loss and its two neighbours. The cost at c times the best rate is the loss there, read by linear interpolation in log rate, minus the parabola's lowest loss. We report c = 2, 0.5 and 0.25.

**Families and slopes.** A steps family is a set of at least 3 sweeps that share every setting except steps, spanning at least a factor of 3 (39 families, 148 sweeps, 25 to 4,096 steps). A width family is the same with width (35 families, 137 sweeps, widths 8 to 128, at 25 to 300 steps). Slopes are least-squares fits of log cost on log steps (or log width) with one intercept per family, so a slope uses only changes inside a family. Intervals are 90% bootstrap intervals over families.

**Scoring a rule.** Each rule predicts the cost of a longer run from the cost of the shortest run in the same family. The score is the mean absolute error of the predicted cost over all longer runs (109 predictions for steps, 102 for width). The fitted rule's shape is fitted on the same families, so its score is in-sample.

## 3 Results

| Rule (anchored at the shortest run of each family) | 2x error | 0.5x error | 0.25x error |
|---|---|---|---|
| constant: the cost does not change with steps (shape transfer) | 0.041 | 0.031 | 0.089 |
| steps^-1/2 (convex bound) | 0.027 | 0.039 | 0.161 |
| learning-rate area: a lower rate equals fewer steps | 0.056 | 0.235 | 0.340 |
| fitted step rescaling: effective steps = k times steps | 0.033 | 0.025 | 0.084 |
| knee-then-power rule (this paper, in-sample) | **0.023** | 0.026 | **0.083** |

**Table 1.** Mean absolute error of the predicted extra loss at a longer run, over 109 predictions in 39 steps families. Lower is better.

### 3.1 A knee-then-power rule in steps

The rule is: cost = A for runs up to K steps, and A times (T / K)^b for longer runs. Fitted inside families, it gives A = 0.09, K = 51 and b = -0.70 for a rate 2x too high, A = 0.11, K = 75 and b = -0.61 for 0.5x, and A = 0.37, K = 120 and b = -0.54 for 0.25x. In use: measure the cost once on a short run, then scale it with the rule; A only sets a typical level and varies between settings.

The median costs per step range show the same picture without any fit. From 10-40 steps to 640-5,000 steps the median 2x cost goes 0.097, 0.095, 0.049, 0.040, 0.050, 0.040, while the median 0.25x cost goes 0.376, 0.424, 0.365, 0.218, 0.159, 0.099. The low side holds its level over the first three ranges and then falls; the high side has dropped by half by 80 steps.

Against the five rules, the convex bound is close to the fitted rule for the 2x side (0.027 against 0.023), since a slope of -0.5 is what the data shows there. It fails on the 0.25x side (0.161), where it predicts a fall that does not come before 120 steps. Treating a low rate as fewer effective steps (the learning-rate area view) overpredicts the cost on both low sides. On the 0.25x side the constant rule, the fitted step rescaling and the knee rule are within 0.006 of each other, because most families end before the knee; the rules differ only on the 6 long families.

### 3.2 Width

![](figs/fig2.png)

**Figure 2.** A rate 2x too high costs the same at every width; a rate 4x too low costs more in wider models. Extra loss over the sweep's best against width (8 to 128), one line per width family (35 families, 25 to 300 steps), for 2x (left) and 0.25x (right). Titles give the within-family width exponent with its 90% interval. Weakest setting: widths above 128 are not in any family.

Holding the cost constant across width, as shape transfer assumes, predicts the 2x cost as well as a fitted exponent (error 0.028 for both). For 0.25x a fitted exponent of 0.19 cuts the error from 0.107 to 0.068 (102 predictions). Over a 16x change in width this means about 1.7 times more loss for the same 4x-too-low rate.

### 3.3 Control: which layers make the low rate costly

An obvious other cause of the low-rate cost is that Muon on the hidden matrices learns too slowly at a low rate. The logs contain sweeps that hold the output and embedding Adam rates at a fixed value (mostly 0.01 to 0.03) while the shared rate still moves Muon and the norms. We pair each with the shared-rate sweep of the same setting (43 pairs, 80 to 488 steps, widths 16 to 256).

At 0.25x the best rate the median cost is 0.30 when everything shares one rate and 0.013 when the output and embedding rates are held; the held sweep is lower in all 43 pairs. Their best losses differ by only 0.023 (held is slightly better), so the held sweeps are not simply worse or better trained. Holding the output rate alone gives 0.38 to 0.11 (12 pairs, all lower). Holding the embedding rate alone does not help (0.32 shared, 0.35 held, 4 pairs; too few to rule out a small effect). So in this setup most of the low-rate cost comes from slowing the Adam-trained output head, and a Muon rate 4x below its best costs little. The 2x side changes less (0.045 to 0.022 in the 43 pairs).

### 3.4 Reproduce

Twelve runs, at 0.25x, 1x and 2x the best rate of four sweeps (25, 100 and 400 steps with one shared rate, and 200 steps with the output and embedding rates held), were rerun from scratch on a CPU server; all 12 final losses match the logged values exactly.

## 4 Related work

**Closest.** Wortsman et al. (2023) define learning-rate sensitivity as the mean loss gap to the best rate over a fixed range of rates, and show it shrinks with fixes such as QK-layernorm, z-loss and warmup and changes with model size. That measure averages the two sides of the best rate and is not followed over training length. What is new here: the two sides measured separately, their change with steps and width inside matched families, a fitted knee-then-power rule, and a control that places the low-rate cost in the output layer.

**Rules scored here.** Shape transfer, the idea that the loss-against-rate curve keeps its shape as the model grows, comes from muP (Yang et al., 2022). The steps^-1/2 bound is the convex-optimization result of Schaipp et al. (2025), which predicts schedules of large models well. The learning-rate area law of Tissue et al. (2024) predicts loss from the summed learning rate, so a lower rate acts like fewer steps. Effective-step rescaling follows the steps term of Kaplan et al. (2020). Bjorck et al. (2024) show that the best rate falls as training gets longer; in our 39 steps families it falls as steps^-0.25 (90% interval -0.32 to -0.16). They do not measure the cost of missing it. Muon is from Jordan et al. (2024) and its scaling from Liu et al. (2025).

## 5 Limits and open questions

- All runs are CPU runs of 18 thousand to 7.4 million parameters with a 1,024-token vocabulary. No GPU check exists for this question yet.
- The fall of the 0.25x cost after about 120 steps rests on 6 families with 3 sweeps each; the flat part rests on 33 families. The knee position (120 steps) is an estimate from this split, not a measured point with an interval.
- Every sweep shares one rate between Muon and Adam. There is no sweep with Adam on every layer, so we do not claim the asymmetry is specific to Muon. The control suggests it comes from the Adam-trained output head.
- Width families stop at width 128 and 300 steps; the width exponent is not checked at long runs.
- The fitted rule is scored on the families it was fitted on.
- The runs come from earlier studies, so settings are not balanced: 478 of the 744 main sweeps have 2 layers and 661 use sequences of 64 tokens.

Open questions with run commands are in the pack's IDEAS file.

## References

- Bjorck, J., Benhaim, A., Chaudhary, V., Wei, F., and Song, X. Scaling optimal LR across token horizons. arXiv:2409.19913, 2024.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., and Amodei, D. Scaling laws for neural language models. arXiv:2001.08361, 2020.
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Schaipp, F., Hägele, A., Taylor, A., Simsekli, U., and Bach, F. The surprising agreement between convex optimization theory and learning-rate scheduling for large model training. arXiv:2501.18965, 2025.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Tissue, H., Wang, V., and Wang, L. Scaling law with learning rate annealing. arXiv:2408.11029, 2024.
- Wortsman, M., Liu, P. J., Xiao, L., Everett, K., Alemi, A., Adlam, B., Co-Reyes, J. D., Gur, I., Kumar, A., Novak, R., Pennington, J., Sohl-Dickstein, J., Xu, K., Lee, J., Gilmer, J., and Kornblith, S. Small-scale proxies for large-scale Transformer training instabilities. arXiv:2309.14322, 2023.
- Yang, G., Hu, E. J., Babuschkin, I., Sidor, S., Liu, X., Farhi, D., Ryder, N., Pachocki, J., Chen, W., and Gao, J. Tensor programs V: Tuning large neural networks via zero-shot hyperparameter transfer. arXiv:2203.03466, 2022.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
