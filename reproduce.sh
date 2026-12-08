#!/bin/sh
# Main protocol: grid.jsonl, 12 runs at 0.25x, 1x and 2x the best rate of 4 sweeps
# (25, 100, 400 steps with one shared rate; 200 steps with output and embedding rates held).
# About 2-4 s each at 25-100 steps on a laptop CPU, 11-14 s for the 200- and 400-step runs
# on a shared 1-thread server. Checked 12/12 against the logged losses (within 0.003).
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
