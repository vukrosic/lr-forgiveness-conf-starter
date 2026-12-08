"""Main analysis: how the cost of 2x and 0.25x the best learning rate changes
with training steps and width, five published rules scored, and the control
(output and embedding rates held fixed). Reads runs/sweeps.jsonl (extract.py).
Writes runs/summary.json, runs/rules.json, runs/families_steps.jsonl,
figs/fig1.png, figs/fig2.png."""
import json, math, os, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = [json.loads(l) for l in open(os.path.join(HERE, "runs", "sweeps.jsonl"))]
COLS = ("c2", "c05", "c025")
CMUL = {"c2": 2.0, "c05": 0.5, "c025": 0.25}

def shared(t): return t["emb_lr"] is None and t["head_lr"] is None and t["norm_lr"] is None
def fresh(t): return t["unique_tokens"] == 0 and t["wd"] == 0
MAIN = [s for s in S if shared(s["setting"]) and fresh(s["setting"])]

def families(rows, axis, min_n=3, min_span=3.0):
    F = collections.defaultdict(list)
    for s in rows:
        t = dict(s["setting"]); t.pop(axis)
        F[json.dumps(t, sort_keys=True)].append(s)
    out = []
    for k, v in F.items():
        v = sorted(v, key=lambda s: s["setting"][axis])
        xs = [s["setting"][axis] for s in v]
        if len(v) >= min_n and xs[-1] / xs[0] >= min_span:
            out.append(v)
    return out

def fe_slope(fams, axis, col):
    """fixed-effects slope of log cost on log axis (family intercepts)."""
    X, Y = [], []
    for v in fams:
        x = np.log([s["setting"][axis] for s in v]); y = np.log([max(s[col], 1e-3) for s in v])
        X += list(x - x.mean()); Y += list(y - y.mean())
    X, Y = np.array(X), np.array(Y)
    b = (X * Y).sum() / (X * X).sum()
    # family-level bootstrap for a 90% interval
    rng = np.random.default_rng(0); bs = []
    for _ in range(2000):
        idx = rng.integers(0, len(fams), len(fams)); xx, yy = [], []
        for i in idx:
            v = fams[i]; x = np.log([s["setting"][axis] for s in v]); y = np.log([max(s[col], 1e-3) for s in v])
            xx += list(x - x.mean()); yy += list(y - y.mean())
        xx, yy = np.array(xx), np.array(yy); bs.append((xx * yy).sum() / (xx * xx).sum())
    per = []
    for v in fams:
        x = np.log([s["setting"][axis] for s in v]); y = np.log([max(s[col], 1e-3) for s in v])
        per.append(np.polyfit(x, y, 1)[0])
    return dict(slope=round(b, 3), ci90=[round(float(np.percentile(bs, 5)), 3), round(float(np.percentile(bs, 95)), 3)],
                per_family_median=round(float(np.median(per)), 3), share_negative=round(float(np.mean(np.array(per) < 0)), 3))

def shape(f, T):
    """fitted rule: flat until T_k, then (T/T_k)^b; T_k = 0 means a plain power law."""
    Tk, b = f
    return (max(T, Tk) / max(Tk, 1.0)) ** b if Tk > 0 else T ** b

def fit_shape(rows, col):
    """least squares in log cost over all sweeps: log c = log A + b log(max(T,Tk)/Tk)."""
    T = np.array([s["setting"]["steps"] for s in rows], float); y = np.log([s[col] for s in rows])
    best = None
    for Tk in [0] + list(np.exp(np.linspace(np.log(20), np.log(1000), 60))):
        for b in np.linspace(-1.2, 0.2, 141):
            f = np.log([shape((Tk, b), t) for t in T]); A = (y - f).mean(); e = ((y - A - f) ** 2).mean()
            if best is None or e < best[0]: best = (e, float(Tk), float(b), float(np.exp(A)))
    return best

def fit_shape_fe(fams, col):
    """same rule, fitted within families (each family keeps its own level)."""
    best = None
    data = [(np.array([s["setting"]["steps"] for s in v], float), np.log([s[col] for s in v])) for v in fams]
    for Tk in [0] + list(np.exp(np.linspace(np.log(20), np.log(1000), 60))):
        for b in np.linspace(-1.2, 0.2, 141):
            e = 0; n = 0
            for T, y in data:
                f = np.log([shape((Tk, b), t) for t in T]); r = y - f; e += ((r - r.mean()) ** 2).sum(); n += len(T)
            if best is None or e < best[0]: best = (e, float(Tk), float(b), n)
    e, Tk, b, n = best
    return math.sqrt(e / n), Tk, b

def interp_logx(xs, ys, x):
    lx = np.log(xs); l = math.log(x)
    if l <= lx[0]: i = 0
    elif l >= lx[-1]: i = len(xs) - 2
    else: i = max(j for j in range(len(xs) - 1) if lx[j] <= l)
    t = (l - lx[i]) / (lx[i + 1] - lx[i])
    return ys[i] + t * (ys[i + 1] - ys[i])

def score_rules(fams, fit):
    """Anchor = shortest run of each family; predict the cost at the longer runs."""
    names = ["constant (shape transfer)", "steps^-1/2 (convex bound)", "learning-rate area", "fitted step rescaling", "fitted rule (this paper)"]
    err = {c: {n: [] for n in names} for c in COLS}
    for v in fams:
        T = np.array([s["setting"]["steps"] for s in v], float); Lb = np.array([s["best_loss"] for s in v])
        T0 = T[0]
        for col, c in CMUL.items():
            a0 = v[0][col]
            # fitted step rescaling: find k with Lb(k T0) - Lb(T0) = a0 (k<1); for c2 also k<1 (too high = slower)
            ks = np.exp(np.linspace(math.log(1 / 64), 0, 400))
            g = np.array([interp_logx(T, Lb, k * T0) - Lb[0] for k in ks])
            kfit = ks[np.argmin(abs(g - a0))]
            for j in range(1, len(v)):
                obs = v[j][col]; Tj = T[j]
                preds = {
                    names[0]: a0,
                    names[1]: a0 * (Tj / T0) ** -0.5,
                    names[2]: (interp_logx(T, Lb, c * Tj) - Lb[j]) if c < 1 else 0.0,
                    names[3]: interp_logx(T, Lb, kfit * Tj) - Lb[j],
                    names[4]: a0 * shape(fit[col], Tj) / shape(fit[col], T0),
                }
                for n, p in preds.items():
                    err[col][n].append(abs(p - obs))
    return {col: {n: dict(mae=round(float(np.mean(e)), 4), n=len(e)) for n, e in d.items()} for col, d in err.items()}

def main():
    out = {}
    fs = families(MAIN, "steps"); fd = families(MAIN, "d")
    out["n_sweeps_all"] = len(S); out["n_rows_all"] = sum(s["n_lr"] for s in S)
    out["n_sweeps_main"] = len(MAIN); out["n_rows_main"] = sum(s["n_lr"] for s in MAIN)
    out["steps_families"] = len(fs); out["steps_sweeps"] = sum(len(v) for v in fs)
    out["steps_rows"] = sum(s["n_lr"] for v in fs for s in v)
    out["width_families"] = len(fd); out["width_sweeps"] = sum(len(v) for v in fd)
    out["width_rows"] = sum(s["n_lr"] for v in fd for s in v)
    out["steps_range"] = [min(s["setting"]["steps"] for v in fs for s in v), max(s["setting"]["steps"] for v in fs for s in v)]
    out["width_range"] = [min(s["setting"]["d"] for v in fd for s in v), max(s["setting"]["d"] for v in fd for s in v)]
    ps = [s["params"] for s in MAIN if s["params"]]
    out["params_range"] = [min(ps), max(ps)]
    out["slope_steps"] = {c: fe_slope(fs, "steps", c) for c in COLS}
    out["slope_width"] = {c: fe_slope(fd, "d", c) for c in COLS}
    # binned medians vs steps (all main sweeps)
    bins = [(10, 40), (40, 80), (80, 160), (160, 320), (320, 640), (640, 5000)]
    out["bins_steps"] = []
    for lo, hi in bins:
        B = [s for s in MAIN if lo <= s["setting"]["steps"] < hi]
        out["bins_steps"].append(dict(lo=lo, hi=hi, n=len(B), T=float(np.exp(np.mean(np.log([s["setting"]["steps"] for s in B])))),
                                      c2=round(float(np.median([s["c2"] for s in B])), 3), c025=round(float(np.median([s["c025"] for s in B])), 3),
                                      ratio=round(float(np.median([s["c025"] / s["c2"] for s in B])), 1)))
    out["slope_steps_long"] = {c: fe_slope([v for v in fs if v[0]["setting"]["steps"] >= 200], "steps", c) for c in COLS}
    out["slope_steps_short"] = {c: fe_slope([v for v in fs if v[-1]["setting"]["steps"] <= 400], "steps", c) for c in COLS}
    out["n_long_families"] = sum(1 for v in fs if v[0]["setting"]["steps"] >= 200)
    out["n_short_families"] = sum(1 for v in fs if v[-1]["setting"]["steps"] <= 400)
    fit = {}; out["rule"] = {}
    for c in COLS:
        rm, Tk, b = fit_shape_fe(fs, c)
        fit[c] = (Tk, b)
        T = np.array([s["setting"]["steps"] for s in MAIN], float)
        A = float(np.exp(np.median([math.log(s[c]) - math.log(shape((Tk, b), s["setting"]["steps"])) for s in MAIN])))
        out["rule"][c] = dict(A=round(A, 3), T_knee=round(Tk), steps_exp=round(b, 2), width_exp=out["slope_width"][c]["slope"],
                              rmse_log_within=round(rm, 3))
    out["rules_steps"] = score_rules(fs, fit)
    # width: constant-in-width rule (muP / Wortsman et al.) vs the fitted width exponent, anchor = narrowest
    out["rules_width"] = {}
    for c in COLS:
        e0, e1 = [], []
        for v in fd:
            a0 = v[0][c]; d0 = v[0]["setting"]["d"]
            for s_ in v[1:]:
                e0.append(abs(a0 - s_[c])); e1.append(abs(a0 * (s_["setting"]["d"] / d0) ** out["slope_width"][c]["slope"] - s_[c]))
        out["rules_width"][c] = {"constant in width": round(float(np.mean(e0)), 4), "fitted width exponent": round(float(np.mean(e1)), 4), "n": len(e0)}
    out["width_steps"] = sorted({s_["setting"]["steps"] for v in fd for s_ in v})
    # control: pair fixed-rate sweeps with shared sweeps of the same setting
    def key(t):
        t = dict(t); [t.pop(x) for x in ("emb_lr", "head_lr", "norm_lr")]; return json.dumps(t, sort_keys=True)
    sh = {key(s["setting"]): s for s in S if shared(s["setting"])}
    pairs = collections.defaultdict(list)
    for s in S:
        t = s["setting"]
        if shared(t): continue
        cls = "output and embedding fixed" if (t["emb_lr"] is not None and t["head_lr"] is not None) else \
              "output fixed" if t["head_lr"] is not None else "embedding fixed" if t["emb_lr"] is not None else None
        m = sh.get(key(t))
        if cls and m: pairs[cls].append((s, m))
    out["control"] = {}
    for cls, L in pairs.items():
        out["control"][cls] = dict(n=len(L),
            fixed_c025=round(float(np.median([a["c025"] for a, b in L])), 3), shared_c025=round(float(np.median([b["c025"] for a, b in L])), 3),
            fixed_c2=round(float(np.median([a["c2"] for a, b in L])), 3), shared_c2=round(float(np.median([b["c2"] for a, b in L])), 3),
            best_loss_diff=round(float(np.median([a["best_loss"] - b["best_loss"] for a, b in L])), 3),
            steps=sorted({a["setting"]["steps"] for a, b in L}), widths=sorted({a["setting"]["d"] for a, b in L}),
            share_fixed_lower_c025=round(float(np.mean([a["c025"] < b["c025"] for a, b in L])), 3))
    json.dump(out, open(os.path.join(HERE, "runs", "summary.json"), "w"), indent=1)
    json.dump(out["rules_steps"], open(os.path.join(HERE, "runs", "rules.json"), "w"), indent=1)
    with open(os.path.join(HERE, "runs", "families_steps.jsonl"), "w") as f:
        for v in fs: f.write(json.dumps([dict(steps=s["setting"]["steps"], d=s["setting"]["d"], c2=s["c2"], c025=s["c025"], best_loss=s["best_loss"]) for s in v]) + "\n")
    figs(out, fs, fd, pairs)
    print(json.dumps({k: out[k] for k in ("slope_steps_long", "slope_steps_short", "n_long_families", "n_sweeps_main", "n_rows_main", "steps_families", "steps_sweeps", "width_families", "slope_steps", "slope_width", "rule", "bins_steps", "rules_steps", "control", "params_range", "steps_range", "width_range")}, indent=1))

def figs(out, fs, fd, pairs):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    C2, C025 = "#c0392b", "#2e6fb7"
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    a = ax[0]
    for v in fs:
        T = [s["setting"]["steps"] for s in v]
        a.plot(T, [s["c2"] for s in v], color=C2, alpha=0.18, lw=0.8)
        a.plot(T, [s["c025"] for s in v], color=C025, alpha=0.18, lw=0.8)
    Ts = np.exp(np.linspace(math.log(25), math.log(4096), 60))
    b100 = [x for x in out["bins_steps"] if x["lo"] == 80][0]
    for c, col, lab in (("c2", C2, "2x the best rate"), ("c025", C025, "0.25x the best rate")):
        r = out["rule"][c]; f = (r["T_knee"], r["steps_exp"])
        lvl = b100[c] / shape(f, b100["T"])
        a.plot(Ts, [lvl * shape(f, t) for t in Ts], color=col, lw=2.6,
               label="%s: flat to %d steps, then steps$^{%.2f}$" % (lab, r["T_knee"], r["steps_exp"]))
    a.plot(Ts, b100["c2"] * (Ts / b100["T"]) ** -0.5, color="k", ls=":", lw=1.2, label="steps$^{-1/2}$ (convex bound)")
    a.set_xscale("log"); a.set_yscale("log"); a.set_ylim(0.003, 1.2)
    a.set_xlabel("training steps"); a.set_ylabel("extra validation loss over the best rate")
    a.set_title("(a) one shared rate for all layers (39 families of sweeps)", fontsize=9)
    a.legend(fontsize=7, frameon=False, loc="lower left")
    a = ax[1]
    order = ["embedding fixed", "output fixed", "output and embedding fixed"]
    labels = ["embedding\nrate fixed", "output\nrate fixed", "output and\nembedding fixed"]
    x = np.arange(len(order)); w = 0.36
    sv = [out["control"][k]["shared_c025"] for k in order]; fv = [out["control"][k]["fixed_c025"] for k in order]
    a.bar(x - w / 2, sv, w, color="#bbbbbb", label="all rates move (shared)")
    a.bar(x + w / 2, fv, w, color=C025, label="only listed rates held")
    for i, k in enumerate(order):
        pass
    a.set_xticks(x); a.set_xticklabels(["%s\n(%d pairs)" % (l, out["control"][k]["n"]) for l, k in zip(labels, order)], fontsize=7.5)
    a.set_ylim(0, 0.5)
    a.set_ylabel("extra loss at 0.25x the best rate (median)")
    a.set_title("(b) control: hold the output rate, the low-rate cost goes", fontsize=9)
    a.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "fig1.png"), dpi=170); plt.close(fig)
    # fig 2: width
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for i, (c, col, lab) in enumerate((("c2", C2, "2x the best rate"), ("c025", C025, "0.25x the best rate"))):
        a = ax[i]
        for v in fd:
            a.plot([s["setting"]["d"] for s in v], [s[c] for s in v], color=col, alpha=0.3, lw=0.9, marker="o", ms=2)
        sl = out["slope_width"][c]
        a.set_title("%s: width$^{%.2f}$ [%.2f, %.2f]" % (lab, sl["slope"], *sl["ci90"]), fontsize=9)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("width (model dimension)")
    ax[0].set_ylabel("extra validation loss")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "figs", "fig2.png"), dpi=170); plt.close(fig)

main()
