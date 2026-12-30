"""The best learning rate against the batch size for each optimizer and budget, beside AutoP's exponent.
python experiments/batch_optimizers/figure.py RESULTS_DIR OUT.pdf   (RESULTS_DIR holds sweep.py's JSONs; AutoP's
exponents come from predictions.json next to this file, written by predict.py)"""
import glob, json, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"adagrad": "Adagrad", "adam": "Adam", "amsgrad": "AMSGrad", "rmsprop": "RMSprop",
         "sfadamw": "Schedule-free AdamW", "adamax": "Adamax", "lion": "Lion", "novograd": "NovoGrad",
         "sgdm": "SGD with momentum"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
BUDGET_COLORS = {15: "#2a78d6", 17: "#eb6834"}          # categorical slots 1 and 2, in fixed order


def best_log2_lr(d):
    """The minimum of a parabola fitted to the log loss over the seven grid points around the best one."""
    x, y = np.array(d["log2_lrs"]), np.log(np.array(d["losses"]))
    i = int(np.argmin(y))
    lo, hi = max(0, i - 3), min(len(x), i + 4)
    c = np.polyfit(x[lo:hi], y[lo:hi], 2)
    return float(-c[1] / (2 * c[0])) if c[0] > 0 else float(x[i])


def main(results, out):
    here = os.path.dirname(os.path.abspath(__file__))
    preds = json.load(open(os.path.join(here, "predictions.json")))
    data = {}
    for f in glob.glob(os.path.join(results, "*.json")):
        d = json.load(open(f))
        data.setdefault(d["opt"], {}).setdefault(d["log2_examples"], []).append((d["B"], best_log2_lr(d)))
    order = sorted((n for n in NAMES if n in data), key=lambda n: -preds[n]["exponents"]["hp:lr"])
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 6.8), dpi=170, sharex=True)
    for ax, name in zip(axes.flat, order):
        slope_of = {}
        for budget, pts in sorted(data[name].items()):
            pts.sort()
            lb, best = np.log2([b for b, _ in pts]), np.array([m for _, m in pts])
            slope_of[budget] = np.polyfit(lb, best, 1)[0]
            ax.plot(lb, best, "o", ms=4, color=BUDGET_COLORS[budget], zorder=3)
        pred = 0.0 - preds[name]["exponents"]["hp:lr"]      # 0.0 - x: no "-0" label
        lb, best = zip(*[(np.log2(b), m) for pts in data[name].values() for b, m in pts])
        xx = np.array([min(lb) - 0.3, max(lb) + 0.3])
        ax.plot(xx, np.mean(best) + pred * (xx - np.mean(lb)), "--", lw=1.2, color=MUTED, zorder=2)
        ax.set_ylim(np.mean(best) - 6, np.mean(best) + 6)    # every panel spans 12 octaves: slopes compare by eye
        ax.set_title(NAMES[name], fontsize=9, color=INK)
        note = "" if preds[name]["meets"] else " (no exponents\nmeet every requirement)"
        lines = [f"AutoP $B^{{{pred:g}}}$" + note] + [f"$2^{{{b}}}$ examples: {s:.2f}" for b,
                                                      s in sorted(slope_of.items())]
        ax.text(0.04, 0.96, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=7, color=INK)
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(labelsize=7, colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
    for ax in axes.flat[len(order):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xticks(range(0, 7))
        ax.set_xticklabels([str(2 ** k) for k in range(0, 7)])
        ax.set_xlabel("batch size $B$", fontsize=8, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("best $\\log_2$ learning rate", fontsize=8, color=INK)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=4, color=c) for c in BUDGET_COLORS.values()]
    handles.append(Line2D([], [], ls="--", lw=1.2, color=MUTED))
    labels = [f"$2^{{{b}}}$ examples" for b in BUDGET_COLORS] + ["AutoP's exponent"]
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
