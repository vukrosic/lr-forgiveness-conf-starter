"""Write grid.jsonl: for 4 reused sweeps (one shared-rate setting at 25, 100 and
400 steps, and the control setting with output and embedding rates fixed at
200 steps), the grid runs nearest 0.25x, 1x and 2x the best rate."""
import json, math, os, re
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
DEF = json.load(open(os.path.join(ROOT, "_shared", "run_index_defaults.json")))
src = open(os.path.join(HERE, "testbed", "train.py")).read()
FLAGS = set(re.findall(r'add_argument\("--(\w+)"', src))
S = [json.loads(l) for l in open(os.path.join(HERE, "runs", "sweeps.jsonl"))]
def pick(steps, emb, d=32, batch=8, seq=64):
    for s in S:
        t = s["setting"]
        if (t["d"], t["steps"], t["batch"], t["seq"], t["layers"], t["qk_norm"], t["emb_lr"], t["head_lr"]) == (d, steps, batch, seq, 2, 1, emb, emb) \
           and t["momentum"] == 0.95 and t["heads"] == 1 and t["unique_tokens"] == 0 and t["wd"] == 0 and t["eval_tokens"] == (16384 if emb is None else 65536):
            return s
base = None
targets = [pick(25, None), pick(100, None), pick(400, None), pick(200, 0.01, seq=128)]
rows = {}
for line in open(os.path.join(ROOT, "_shared", "run_index.jsonl")):
    r = json.loads(line); full = dict(DEF); full.update(r["kd"])
    rows.setdefault(json.dumps({k: v for k, v in full.items() if k not in ("lr", "seed")}, sort_keys=True), []).append(r)
out = []
for s in targets:
    k = json.dumps(s["setting"], sort_keys=True)
    rs = [r for r in rows[k] if r.get("val_loss") and not r.get("diverged")]
    for c in (0.25, 1.0, 2.0):
        want = math.log(s["best_lr"] * c)
        r = min(rs, key=lambda r: abs(math.log(r["kd"].get("lr", DEF["lr"])) - want))
        args = dict(DEF); args.update(r["kd"]); args = {a: v for a, v in args.items() if a in FLAGS}
        t = s["setting"]
        out.append(dict(tag="d%d_s%d_%s_lr%g" % (t["d"], t["steps"], "shared" if t["emb_lr"] is None else "outfixed", args["lr"]),
                        args=args, expected_val_loss=r["val_loss"], src=r["src"], wall_s=r.get("wall_s"), multiple=c))
with open(os.path.join(HERE, "grid.jsonl"), "w") as f:
    for o in out: f.write(json.dumps(o) + "\n")
for o in out: print(o["tag"], o["expected_val_loss"], o["wall_s"], o["src"])
