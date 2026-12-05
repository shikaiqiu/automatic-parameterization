"""python fig_opt_grid.py RUNS_summary.json OUT.pdf [OPT,...]: small multiples, one per optimizer: the best base
learning rate (log2, relative to the best at width 64) against the width under standard practice (gray, dashed) and
AutoP's answer (blue), with error-free markers; a hollow marker means the best rate sits at the grid's edge."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
opts = sys.argv[3].split(",") if len(sys.argv) > 3 else sorted(S)
NAME = {"adam": "Adam", "sgdm": "SGD (momentum)", "lion": "Lion", "adafactor": "Adafactor", "lamb": "LAMB",
        "rmsprop": "RMSprop", "adagrad": "Adagrad", "ademamix": "AdEMAMix", "adopt": "ADOPT",
        "sfadamw": "Schedule-free AdamW", "prodigy": "Prodigy", "muon": "Muon"}
cols = 4
rows = int(np.ceil(len(opts) / cols))
fig, axes = plt.subplots(rows, cols, figsize=(7.2, 1.75 * rows), dpi=170, squeeze=False, sharex=True, sharey=True)
for i, opt in enumerate(opts):
    ax = axes[i // cols][i % cols]
    for rule, color, ls in (("sp", "#8a8a8a", "--"), ("autop", "#1f5fa6", "-")):
        d = S.get(opt, {}).get(rule, {})
        if not d:
            continue
        base = d.get("64", d.get(64, {})).get("best")
        ws = sorted(int(w) for w in d if d[w]["best"] is not None)
        if base is None or not ws:
            continue
        x = np.log2(ws)
        y = np.array([d[str(w)]["best"] - base for w in ws])
        edge = np.array([d[str(w)]["edge"] for w in ws])
        ax.plot(x, y, color=color, ls=ls, lw=1.5, label={"sp": "standard practice", "autop": "AutoP"}[rule])
        ax.scatter(x[~edge], y[~edge], color=color, s=12, zorder=3)
        ax.scatter(x[edge], y[edge], facecolors="white", edgecolors=color, s=12, zorder=3)
    ax.axhline(0, color="#cccccc", lw=0.6, zorder=0)
    ax.set_title(NAME.get(opt, opt), fontsize=8)
    ax.tick_params(labelsize=6.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xticks([6, 8, 10, 11])
    ax.set_xticklabels(["64", "256", "1024", "2048"])
for j in range(len(opts), rows * cols):
    axes[j // cols][j % cols].axis("off")
for r in range(rows):
    axes[r][0].set_ylabel("best log$_2$ lr\nminus width 64's", fontsize=7)
axes[0][0].legend(frameon=False, fontsize=6.5, loc="lower left")
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
if OUT.endswith(".pdf"):
    fig.savefig(OUT[:-4] + ".png", bbox_inches="tight")
