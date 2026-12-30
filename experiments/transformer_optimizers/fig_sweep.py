"""Generic two-arm sweep figure. python fig_sweep.py SPEC.json OUT.pdf
SPEC: {"panels": [{"name": row label, "rows": [{"scale": s, "arm": a, "x": x, "val": [per-seed losses]}],
                   "arms": [left arm, right arm], "titles": {arm: title}, "scale_label": "width", "ref": optional y}],
       "xlabel": "...", "ylabel": "..."}"""
import collections, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
panels = S["panels"]
ramp = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]
ncol = max(len(P["arms"]) for P in panels)
fig, axes = plt.subplots(len(panels), ncol, figsize=(3.6 * ncol, 2.2 * len(panels)), dpi=160, squeeze=False)
summary = {}
for row, P in enumerate(panels):
    rows = P["rows"]
    scales = sorted({r["scale"] for r in rows})
    col = {s: ramp[-len(scales) + i] for i, s in enumerate(scales)}
    best = collections.defaultdict(dict)
    ys = []
    for c, arm in enumerate(P["arms"]):
        ax = axes[row][c]
        for s in scales:
            rs = sorted((r for r in rows if r["scale"] == s and r["arm"] == arm), key=lambda r: r["x"])
            if not rs:
                continue
            x = np.array([r["x"] for r in rs], float)
            y = np.array([np.mean(r["val"]) if r["val"] and np.all(np.isfinite(r["val"])) else np.nan for r in rs])
            ok = np.isfinite(y)
            ys += list(y[ok])
            ax.plot(x[ok], y[ok], color=col[s], lw=1.6, marker="o", ms=2.2,
                    label=f"{P.get('scale_label', 'width')} {s}")
            if ok.any():
                i = int(np.nanargmin(y))
                best[arm][s] = float(x[i])
                ax.plot([x[i]], [y[i]], marker="*", ms=8, color=col[s], markeredgecolor="#222222",
                        markeredgewidth=0.5, zorder=5)
        if "ref" in P and P["ref"] is not None:
            ax.axhline(P["ref"], color="#888888", lw=0.8, ls=":", zorder=0)
        ax.set_title(P["titles"][arm], fontsize=8.5)
        if row == len(panels) - 1:
            ax.set_xlabel(S.get("xlabel", ""), fontsize=8)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=7)
    if ys:
        lo, hi = np.min(ys), np.percentile(ys, P.get("pct", 80))
        for c in range(len(P["arms"])):
            axes[row][c].set_ylim(lo - 0.03 * (hi - lo) - 0.01, hi + 0.1 * (hi - lo) + 0.01)
    axes[row][0].set_ylabel(P["name"], fontsize=8)
    axes[row][len(P["arms"]) - 1].legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    summary[P["name"]] = {k: dict(v) for k, v in best.items()}
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
if OUT.endswith(".pdf"):
    fig.savefig(OUT[:-4] + ".png", bbox_inches="tight")
print(json.dumps(summary))
