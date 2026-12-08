<!-- starter-top:start -->
# Longer Runs Forgive a Too-High Learning Rate Sooner Than a Too-Low One

**Paper starter** · LLM training: learning rate, Muon, schedules · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1.png)

**Question:** How much loss does 2x or 0.25x the best learning rate cost, and how fast does that cost shrink with steps and width?

**Result:** A rate 2x too high costs little and fades as steps^-0.5 from the start; a rate 4x too low costs about four times more, stays flat until about 120 steps, grows with width, and comes mostly from the Adam-trained output layer.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/lr-forgiveness-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/lr-forgiveness-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/lr-forgiveness-conf-starter
cd lr-forgiveness-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each can start the same day. Commands use the pack testbed; "grid" means 6-8 rates spaced by 1.41 around the best rate.

**Where is the knee for the 0.25x cost?** The fall after about 120 steps rests on 6 families. Run one d=32, 2-layer, batch-8, seq-64 sweep at 400, 800 and 1,600 steps (each about 13-50 s on CPU).
   `python3 testbed/train.py --data data/fineweb_v1024 --d 32 --layers 2 --heads 2 --batch 8 --seq 64 --steps 800 --lr <rate> --out runs/new.jsonl --tag knee`
   Changes the claim if the 0.25x cost at 800 steps is still above 0.3 (no fall) or has fallen below the 2x cost.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Longer Runs Forgive a Too-High Learning Rate Sooner Than a Too-Low One".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
In 744 reused learning-rate sweeps of a small transformer (one rate shared by Muon and Adam), a rate 2x too high costs about 0.04-0.10 loss and that cost falls as steps^-0.50 from the start and does not change with width. A rate 0.25x too low costs about 0.37, stays flat until about 120 steps, then falls (steps^-0.64, from only 6 long families), and grows as width^0.19. Holding the output and embedding rates fixed cuts the 0.25x cost from 0.30 to 0.013 (43 matched pairs). Paper: PAPER.pdf (source PAPER.md).

| Path | What it is |
|---|---|
| `testbed/` | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices, Adam on embeddings, head and norms; one learning rate is shared by both optimizers unless the embedding, head or norm rate is set on its own; each run appends one JSON row. |
| `data/` | FineWeb-Edu token files, 1,024-token BPE (`testbed/prepare_data.py`). |
| `runs/sweeps.jsonl` | 907 learning-rate sweeps (8,921 runs) built from the shared run index: best rate and the extra loss at 2x, 0.5x, 0.25x and 4x the best. |
| `runs/summary.json`, `runs/rules.json` | Slopes, knee rule, five scored rules, width fits, control pairs. |
| `runs/families_steps.jsonl` | The 39 steps families used for Figure 1 and Table 1. |
| `runs/repro.jsonl` | 12 reruns of logged runs, all matching. |
| `analysis/` | `extract.py` (index to sweeps), `forgiveness.py` (families, slopes, rules, control, both figures), `make_grid.py` (reproduce grid), `run_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published rules and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (open questions with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns 12 runs (0.25x, 1x, 2x the best rate of 4 sweeps) and checks each loss within 0.003. |

```bash
pip install -r requirements-train.txt
./reproduce.sh                                          # rerun and check 12 runs
python3 analysis/extract.py                         # rebuild sweeps from the shared run index
python3 analysis/forgiveness.py                         # slopes, rules, control, figures
python3 paper/build_pdf.py "$PWD"                       # PAPER.md -> PAPER.pdf
```

Small scale: 18k-7.4M parameters, 25-4,096 steps, CPU only, no Adam-only sweeps, no GPU check.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
