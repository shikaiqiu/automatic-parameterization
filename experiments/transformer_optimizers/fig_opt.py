"""python fig_opt.py RUNS.json OUT.pdf OPT[,OPT...]: validation loss against the base learning rate at each width,
standard practice (left) and AutoP's answer (right), one row per optimizer; stars mark each width's best rate."""
import collections, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
opts = sys.argv[3].split(",") if len(sys.argv) > 3 else sorted(D)
opts = [o for o in opts if o in D]
NAME = {"adam": "Adam", "sgdm": "SGD, momentum 0.9", "lion": "Lion", "adafactor": "Adafactor", "lamb": "LAMB",
        "rmsprop": "RMSprop", "adagrad": "Adagrad", "ademamix": "AdEMAMix", "adopt": "ADOPT",
        "sfadamw": "schedule-free AdamW", "prodigy": "Prodigy", "muon": "Muon (Adam on embeddings, gains, readout)"}
TITLE = {"sp": "standard practice: 1/fan-in, one learning rate", "autop": "AutoP's answer from width 64"}
ramp = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]
fig, axes = plt.subplots(len(opts), 2, figsize=(7.2, 2.2 * len(opts)), dpi=160, squeeze=False)
summary = {}
for row, opt in enumerate(opts):
    rows = D[opt]
    widths = sorted({r["n"] for r in rows})
    col = {n: ramp[-len(widths) + i] for i, n in enumerate(widths)}
    best = collections.defaultdict(dict)
    ys = []
    for c, rule in enumerate(("sp", "autop")):
        ax = axes[row][c]
        for n in widths:
            rs = sorted((r for r in rows if r["n"] == n and r["rule"] == rule), key=lambda r: r["log2lr"])
            if not rs:
                continue
            x = np.array([r["log2lr"] for r in rs])
            y = np.array([np.mean(r["val"]) if np.all(np.isfinite(r["val"])) and r["val"] else np.nan for r in rs])
            ok = np.isfinite(y)
            ys += list(y[ok])
            ax.plot(x[ok], y[ok], color=col[n], lw=1.6, marker="o", ms=2.2, label=f"width {n}")
            if ok.any():
                i = int(np.nanargmin(y))
                best[rule][n] = float(x[i])
                ax.plot([x[i]], [y[i]], marker="*", ms=8, color=col[n], markeredgecolor="#222222",
                        markeredgewidth=0.5, zorder=5)
        if row == 0:
            ax.set_title(TITLE[rule], fontsize=8.5)
        if row == len(opts) - 1:
            ax.set_xlabel("log$_2$ of the base learning rate", fontsize=8)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=7)
    if ys:
        lo, hi = np.min(ys), np.percentile(ys, 75)
        for c in (0, 1):
            axes[row][c].set_ylim(lo - 0.05, hi + 0.15)
            axes[row][c].set_xlim(min(r["log2lr"] for r in rows) - 0.5, max(r["log2lr"] for r in rows) + 0.5)
    axes[row][0].set_ylabel(f"{NAME.get(opt, opt)}\nvalidation loss", fontsize=8)
    summary[opt] = {k: dict(v) for k, v in best.items()}
axes[0][1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
if OUT.endswith(".pdf"):
    fig.savefig(OUT[:-4] + ".png", bbox_inches="tight")
print(json.dumps(summary))
