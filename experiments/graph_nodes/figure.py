"""python figure.py RESDIR OUT.pdf: the graph network over the number of nodes. Rows: the loss and the accuracy on a
fresh graph after 200 steps of Adam, against the base learning rate; columns: sum aggregation with its multiplier set
to one over the base graph's mean degree and every hyperparameter fixed (left), AutoP's answer (right)."""
import collections, glob, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

g = collections.defaultdict(list)
for f in glob.glob(sys.argv[1] + "/gnn.*.json"):
    d = json.load(open(f))
    for arm in (("sum", "autop") if d["N"] == 64 else (d["arm"],)):
        g[(d["N"], arm, d["log2lr"])].append((d["val"], d["acc"]))
Ns = sorted({k[0] for k in g})
ramp = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b"]
col = {N: ramp[-len(Ns) + i] for i, N in enumerate(Ns)}
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), dpi=170, sharex=True)
best = collections.defaultdict(dict)
for c, (arm,
        title) in enumerate((("sum", "sum aggregation, everything fixed"), ("autop", "AutoP's answer from 64 nodes"))):
    for row, (j, lab) in enumerate(((0, "loss on a fresh graph"), (1, "accuracy on a fresh graph"))):
        ax = axes[row][c]
        for N in Ns:
            xs = sorted(k[2] for k in g if k[0] == N and k[1] == arm)
            if not xs:
                continue
            ys = np.array([np.mean([v[j] for v in g[(N, arm, x)]]) for x in xs])
            ok = np.isfinite(ys)
            ax.plot(np.array(xs)[ok], ys[ok], color=col[N], lw=1.5, marker="o", ms=2.2, label=f"{N} nodes")
            if row == 1 and ok.any():
                i = int(np.nanargmax(ys))
                best[arm][N] = xs[i]
                ax.plot([xs[i]], [ys[i]], marker="*", ms=8, color=col[N], markeredgecolor="#222222",
                        markeredgewidth=0.5)
        if row == 0:
            ax.set_title(title, fontsize=9)
            ax.set_yscale("log")
        ax.set_ylabel(lab if c == 0 else "", fontsize=8)
        if row == 1:
            ax.set_xlabel("log$_2$ of the base learning rate", fontsize=8)
            ax.set_ylim(0.2, 1.0)
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=7)
axes[0][1].legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
fig.savefig(sys.argv[2], bbox_inches="tight")
fig.savefig(sys.argv[2][:-4] + ".png", bbox_inches="tight")
print(json.dumps(best))
for arm in ("sum", "autop"):
    for N in Ns:
        xs = sorted(k[2] for k in g if k[0] == N and k[1] == arm)
        if xs:
            acc = [np.mean([v[1] for v in g[(N, arm, x)]]) for x in xs]
            print(arm, N, "best acc %.3f at %d" % (max(acc), xs[int(np.argmax(acc))]))
