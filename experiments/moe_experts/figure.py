"""python figure.py RESDIR OUT.pdf: the soft mixture of experts over its number of experts E under SGD with momentum,
the held-out loss after 1000 steps against the base learning rate, with every rate fixed (left) and with AutoP's
answer from E = 4 (right, the router's and experts' rates grow as E). Prints each E's best base rate (a parabola
through the best grid point and its neighbours) under each rule."""
import collections, glob, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

g = collections.defaultdict(list)
for f in glob.glob(sys.argv[1] + "/moe.*.json"):
    d = json.load(open(f))
    for rule in (("sp", "autop") if d["E"] == 4 else (d["rule"],)):
        g[(d["E"], rule, d["log2lr"])].append(d["val"] if d["val"] is not None else np.nan)
Es = sorted({k[0] for k in g})
ramp = ["#08306b", "#08519c", "#2171b5", "#4292c6", "#6baed6", "#9ecae1", "#c6dbef"]   # darker: fewer experts
col = {E: ramp[i] for i, E in enumerate(Es)}


def best(xs, ys):
    i = int(np.nanargmin(ys))
    if 0 < i < len(xs) - 1 and np.isfinite(ys[i - 1]) and np.isfinite(ys[i + 1]):
        a, b, c = np.log(ys[i - 1]), np.log(ys[i]), np.log(ys[i + 1])
        den = a - 2 * b + c
        if den > 0:
            return xs[i] + 0.5 * (a - c) / den * (xs[1] - xs[0])
    return xs[i]


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), dpi=170, sharey=True)
for ax, (rule, title) in zip(axes,
                             (("sp", "every learning rate fixed"), ("autop", "AutoP: router and experts' rates ~ E"))):
    for E in Es:
        xs = sorted(k[2] for k in g if k[0] == E and k[1] == rule)
        if not xs:
            continue
        ys = np.array([np.nanmean(g[(E, rule, x)]) if np.isfinite(g[(E, rule, x)]).any() else np.nan for x in xs])
        ok = np.isfinite(ys) & (ys < 1.0)
        ax.plot(np.array(xs)[ok], ys[ok], color=col[E], lw=1.5, marker="o", ms=2.2, label=f"E = {E}")
        if ok.any():
            xb = best(np.array(xs, float), np.where(ok, ys, np.nan))
            print(rule, E, f"best log2 lr {xb:+.2f}, loss {np.nanmin(ys[ok]):.4f}")
    ax.set_title(title, fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("log$_2$ of the base learning rate", fontsize=8)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=7)
axes[0].set_ylabel("held-out loss", fontsize=8)
axes[1].legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
fig.savefig(sys.argv[2], bbox_inches="tight")
fig.savefig(sys.argv[2][:-4] + ".png", bbox_inches="tight")
