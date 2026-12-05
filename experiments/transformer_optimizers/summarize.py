"""python summarize.py RUNS.json: per optimizer and rule, the best base learning rate at each width (log2, refined by
a parabola through the best grid point and its neighbours), the loss there, and the loss at width w when the rate
tuned at width 64 is reused (the transferred loss)."""
import json, sys
import numpy as np


def best(rs):
    rs = sorted(rs, key=lambda r: r["log2lr"])
    x = np.array([r["log2lr"] for r in rs], float)
    y = np.array([np.mean(r["val"]) if r["val"] and np.all(np.isfinite(r["val"])) else np.nan for r in rs])
    if not np.isfinite(y).any():
        return None, None, False
    i = int(np.nanargmin(y))
    edge = i == 0 or i == len(y) - 1 or not (np.isfinite(y[i - 1]) and np.isfinite(y[i + 1]))
    xb = x[i]
    if not edge:
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        if den > 0:
            xb = x[i] + 0.5 * (a - c) / den
    return float(xb), float(y[i]), edge


sys.path.insert(0, ".")
from gen_jobs import GRID
FULL = {k: len(v) for k, v in GRID.items()}
D = json.load(open(sys.argv[1]))
out = {}
for opt in sorted(D):
    rows = D[opt]
    widths = sorted({r["n"] for r in rows})
    out[opt] = {}
    for rule in ("sp", "autop"):
        line, res = [], {}
        b0 = best([r for r in rows if r["n"] == 64 and r["rule"] == rule])[0]
        for n in widths:
            rs = [r for r in rows if r["n"] == n and r["rule"] == rule]
            if not rs:
                continue
            if len(rs) < FULL.get(opt, 13):     # the sweep at this width is still running
                line.append(f"{n}:({len(rs)} of {FULL.get(opt, 13)})")
                continue
            xb, yb, edge = best(rs)
            tr = [r for r in rs if b0 is not None and r["log2lr"] == round(b0)]
            ytr = float(np.mean(tr[0]["val"])) if tr and np.all(np.isfinite(tr[0]["val"])) else float("nan")
            res[n] = {"best": xb, "loss": yb, "edge": edge, "transferred": ytr, "points": len(rs)}
            line.append(f"{n}:" + ("-" if xb is None else f"{xb:+.1f}{'!' if edge else ''}/{yb:.3f}/{ytr:.3f}"))
        out[opt][rule] = res
        print(f"{opt:9s} {rule:5s} " + "  ".join(line))
json.dump(out, open(sys.argv[1].replace(".json", "_summary.json"), "w"), indent=1)
