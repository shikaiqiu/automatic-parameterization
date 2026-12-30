"""python fig_eps.py SPEC.json OUT.pdf: Adam's epsilon over the width. Left, middle: the validation loss against the
base epsilon (log2) at each width, with one epsilon at every width and with AutoP's epsilon per layer. Right: the knee,
the epsilon (log2, at the base width's scale) where the loss first rises 0.02 above its plateau at small epsilon."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
rows = S["panels"][0]["rows"]
ramp = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c"]
widths = sorted({r["scale"] for r in rows})
col = {n: ramp[-len(widths) + i] for i, n in enumerate(widths)}
fig, axes = plt.subplots(1, 3, figsize=(10.0, 2.6), dpi=170)
knee = {}
for c, (arm, title) in enumerate((("fixed", "one epsilon at every width"), ("autop", "AutoP's epsilon per layer"))):
    ax = axes[c]
    for n in widths:
        rs = sorted((r for r in rows if r["scale"] == n and r["arm"] == arm and r["val"]), key=lambda r: r["x"])
        if len(rs) < 6:
            continue
        x = np.array([r["x"] for r in rs], float)
        y = np.array([np.mean(r["val"]) for r in rs])
        ax.plot(x, y, color=col[n], lw=1.6, marker="o", ms=2.2, label=f"width {n}")
        floor = np.mean(y[:4])
        above = np.where(y >= floor + 0.02)[0]
        if len(above) and above[0] > 0:
            i = above[0]
            xk = x[i - 1] + (floor + 0.02 - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1])
            knee.setdefault(arm, {})[n] = float(xk)
            ax.plot([xk], [floor + 0.02], marker="|", ms=10, color=col[n], mew=2)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("log$_2$ of the base epsilon", fontsize=8)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=7)
axes[0].set_ylabel("Adam: validation loss", fontsize=8)
axes[1].legend(frameon=False, fontsize=7)
ax = axes[2]
for arm, color, ls, lab in (("fixed", "#8a8a8a", "--", "one epsilon"), ("autop", "#1f5fa6", "-", "AutoP")):
    k = knee.get(arm, {})
    ws = sorted(k)
    if ws:
        ax.plot(np.log2(ws), [k[w] for w in ws], color=color, ls=ls, marker="o", ms=4, lw=1.6, label=lab)
ws = np.array(widths, float)
ax.set_xlabel("log$_2$ width", fontsize=8)
ax.set_ylabel("knee: log$_2$ base epsilon", fontsize=8)
ax.set_title("where epsilon starts to cost", fontsize=9)
ax.grid(True, color="#e6e6e6", lw=0.6)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.tick_params(labelsize=7)
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT[:-4] + ".png", bbox_inches="tight")
print(json.dumps(knee))
