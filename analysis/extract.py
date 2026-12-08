"""Find every learning-rate sweep in the shared run index and read the loss
cost of using c x the best learning rate (c = 2 and c = 0.25).

Sweep = all rows that share every setting except lr. Best lr = vertex of a
parabola in log lr through the grid minimum and its two neighbours. Loss at
c x best lr = linear interpolation in log lr between the two grid points around
it. A sweep is kept only if the grid minimum is interior and the grid covers
[0.25, 2] x best lr. Diverged runs count as missing loss.

Writes runs/sweeps.jsonl (one row per sweep).
"""
import json, math, sys, collections, os
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
IDX = os.path.join(ROOT, "_shared", "run_index.jsonl")
DEF = json.load(open(os.path.join(ROOT, "_shared", "run_index_defaults.json")))
MAXP = 20e6

def key_of(kd):
    full = dict(DEF); full.update(kd)
    full.pop("lr", None); full.pop("seed", None)
    return json.dumps(full, sort_keys=True)

def interp(xs, ys, x):
    """piecewise-linear in log lr; xs sorted log lr; None if outside or nan."""
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            a, b = ys[i], ys[i + 1]
            if a is None or b is None: return None
            t = (x - xs[i]) / (xs[i + 1] - xs[i]) if xs[i + 1] > xs[i] else 0
            return a + t * (b - a)
    return None

def main():
    groups = collections.defaultdict(dict)
    meta = {}
    for line in open(IDX):
        r = json.loads(line)
        kd = r["kd"]
        lr = kd.get("lr", DEF["lr"])
        if r.get("params") and r["params"] > MAXP: continue
        k = key_of(kd)
        v = r.get("val_loss")
        bad = r.get("diverged") or v is None or (isinstance(v, float) and (math.isnan(v) or v > 20))
        loss = None if bad else float(v)
        old = groups[k].get(lr, "unset")
        if old == "unset" or (old is None and loss is not None):
            groups[k][lr] = loss
        meta[k] = (r.get("params"), r.get("device"), r["src"].split("/")[0])
    out = []
    for k, g in groups.items():
        if len(g) < 5: continue
        lrs = sorted(g)
        xs = [math.log(x) for x in lrs]
        ys = [g[x] for x in lrs]
        fin = [(i, y) for i, y in enumerate(ys) if y is not None]
        if len(fin) < 5: continue
        i0 = min(fin, key=lambda t: t[1])[0]
        if i0 == 0 or i0 == len(xs) - 1: continue
        if ys[i0 - 1] is None or ys[i0 + 1] is None: continue
        x1, x2, x3 = xs[i0 - 1:i0 + 2]; y1, y2, y3 = ys[i0 - 1:i0 + 2]
        den = (x1 - x2) * (x1 - x3) * (x2 - x3)
        A = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / den
        B = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) + x1 * x1 * (y2 - y3)) / den
        if A <= 0: continue
        xb = -B / (2 * A)
        xb = min(max(xb, x1), x3)
        Lb = min(y2, A * xb * xb + B * xb + (y1 - A * x1 * x1 - B * x1))
        Lb_grid = y2
        res = {}
        for c, name in ((2.0, "c2"), (0.5, "c05"), (0.25, "c025"), (4.0, "c4")):
            L = interp(xs, ys, xb + math.log(c))
            res[name] = None if L is None else round(L - Lb, 5)
        if res["c2"] is None or res["c025"] is None: continue
        full = json.loads(k)
        p, dev, src = meta[k]
        # grid spacing near the best (ratio between neighbours)
        sp = math.exp((x3 - x1) / 2)
        out.append(dict(setting=full, params=p, device=dev, src=src,
                        n_lr=len(fin), best_lr=round(math.exp(xb), 6), best_loss=round(Lb, 5),
                        grid_best_lr=lrs[i0], grid_best_loss=Lb_grid, spacing=round(sp, 3),
                        curv=round(A, 5), **res))
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    with open(os.path.join(HERE, "runs", "sweeps.jsonl"), "w") as f:
        for o in out: f.write(json.dumps(o) + "\n")
    print(len(groups), "groups;", len(out), "usable sweeps;", sum(o["n_lr"] for o in out), "rows")

main()
