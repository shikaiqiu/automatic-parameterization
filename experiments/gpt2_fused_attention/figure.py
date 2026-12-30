"""python figure.py RESDIR OUT.pdf: GPT-2's copy loss after 120 steps of Adam against the base learning rate at each
width, under muP's table for its code (left) and under AutoP's answer (middle), and the loss at the base rate 2^-12
against the width under each (right). Prints each width's best base rate (a parabola through the best grid point and
its neighbours, in log loss) and the loss there, under each rule, and the loss at the small rates against the width."""
import collections
import glob
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

g = collections.defaultdict(list)
for f in glob.glob(sys.argv[1] + "/gpt2copy.*.json"):
    d = json.load(open(f))
    for rule in (("mup", "autop") if d["width"] == 64 else (d["rule"],)):   # one run serves both at the base width
        g[(d["width"], rule, d["log2lr"])].append(d["loss"] if d["loss"] is not None else np.nan)
widths = sorted({k[0] for k in g})
INK, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]          # the scaled widths, lighter: narrower
col = {n: (MUTED if i == 0 else RAMP[min(i - 1, len(RAMP) - 1)]) for i, n in enumerate(widths)}
RULES = {"mup": ("muP's table", "#eb6834"), "autop": ("AutoP's answer", "#6250d6")}
FIXED = -12.0


def mean(n, rule, x):
    v = np.array(g.get((n, rule, x), [np.nan]), float)
    return np.nanmean(v) if np.isfinite(v).any() else np.nan


def best(xs, ys):
    i = int(np.nanargmin(ys))
    if 0 < i < len(xs) - 1 and np.isfinite(ys[i - 1]) and np.isfinite(ys[i + 1]):
        a, b, c = np.log(ys[i - 1]), np.log(ys[i]), np.log(ys[i + 1])
        den = a - 2 * b + c
        if den > 0:
            return xs[i] + 0.5 * (a - c) / den * (xs[1] - xs[0])
    return xs[i]


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)


fig = plt.figure(figsize=(10.8, 3.0), dpi=170)
grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.85])
a0 = fig.add_subplot(grid[0])
axes = [a0, fig.add_subplot(grid[1], sharey=a0), fig.add_subplot(grid[2])]
fig.patch.set_facecolor(SURFACE)
for ax, rule in zip(axes[:2], ("mup", "autop")):
    for n in widths:
        xs = np.array(sorted(k[2] for k in g if k[0] == n and k[1] == rule), float)
        if not len(xs):
            continue
        ys = np.array([mean(n, rule, x) for x in xs])
        ok = np.isfinite(ys)
        label = f"{n} (base)" if n == widths[0] else f"{n}"
        ax.plot(xs[ok], ys[ok], color=col[n], lw=1.5, marker="o", ms=3, label=label)
        xb = best(xs, np.where(ok, ys, np.nan))
        print(f"{rule:5s} width {n:5d}: best log2 lr {xb:+.2f}, loss {np.nanmin(ys):.4f}")
    ax.set_title(RULES[rule][0] + (" (Q, K and V as one hidden matrix)" if rule == "mup" else ""), fontsize=8.5,
                 color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("log$_2$ of the base learning rate", fontsize=8, color=INK)
    ax.axvline(FIXED, color=AXIS, lw=0.8, ls=":")
    style(ax)
axes[0].set_ylabel("loss on the copy", fontsize=8, color=INK)
axes[1].legend(title="width", title_fontsize=7, frameon=False, fontsize=6.5, loc="lower left", ncol=2)

ax = axes[2]
for rule, (label, c) in RULES.items():
    ns = [n for n in widths if np.isfinite(mean(n, rule, FIXED))]
    ys = [mean(n, rule, FIXED) for n in ns]
    ax.plot(ns, ys, color=c, lw=1.5, marker="o", ms=3.5)
    ax.annotate(label, (ns[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", fontsize=7, color=INK, va="center")
    print(f"{rule:5s} loss at 2^{FIXED:+.0f}: " + " ".join(f"{n}:{y:.3f}" for n, y in zip(ns, ys)))
ax.set_xscale("log", base=2)
ax.set_xticks(widths)
ax.set_xticklabels([str(n) for n in widths])
ax.set_xlim(widths[0] / 1.3, widths[-1] * 4)
ax.set_title(f"loss at the base rate 2$^{{{FIXED:.0f}}}$", fontsize=8.5, color=INK)
ax.set_xlabel("width", fontsize=8, color=INK)
style(ax)
fig.tight_layout()
fig.savefig(sys.argv[2], bbox_inches="tight", facecolor=SURFACE)
fig.savefig(sys.argv[2][:-4] + ".png", bbox_inches="tight", facecolor=SURFACE)
