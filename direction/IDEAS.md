# Open questions

Each can start the same day. Commands use the pack testbed; "grid" means 6-8 rates spaced by 1.41 around the best rate.

1. **Where is the knee for the 0.25x cost?** The fall after about 120 steps rests on 6 families. Run one d=32, 2-layer, batch-8, seq-64 sweep at 400, 800 and 1,600 steps (each about 13-50 s on CPU).
   `python3 testbed/train.py --data data/fineweb_v1024 --d 32 --layers 2 --heads 2 --batch 8 --seq 64 --steps 800 --lr <rate> --out runs/new.jsonl --tag knee`
   Changes the claim if the 0.25x cost at 800 steps is still above 0.3 (no fall) or has fallen below the 2x cost.
2. **Is the asymmetry about Adam on the output head or about sharing one rate?** Sweep only the head rate (hold Muon and embedding at their best) at 100 and 400 steps. If the 0.25x head-only cost matches the shared-rate 0.25x cost, the output head explains it alone.
3. **Adam on every layer.** Add an Adam-only option for the block matrices and repeat one steps family (100, 200, 400 steps). Needed before any claim that the pattern is specific to Muon.
4. **Width past 128 at long runs.** One width family at 400 steps, widths 32, 64, 128, 256. Changes the width claim if the 0.25x width exponent drops below 0.1 or the 2x exponent rises above 0.1.
5. **Schedule.** All costs here come from the logged schedules (mostly cosine). Repeat the 100-step and 400-step sweeps with a constant rate and with warmup-stable-decay. The knee rule should keep its shape if the cost is a property of the output-head rate.
6. **A rounding rule.** Given a grid tuned on a 100-step run, does picking the next rate above the grid best lose less loss at 1,000 steps than picking the grid best? Score on the same families with the knee rule and with fresh runs.
7. **GPU check.** Run three sweeps (25M, 50M, 100M parameters, 2,000 steps) from the Kaggle run bank and check that 0.25x still costs more than 2x and that holding the output rate removes most of it.
