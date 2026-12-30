"""python collect_hp.py OUT.json: fig_sweep's spec for sweep_hp.py's runs (res/hp.*), one row of panels per optimizer
and hyperparameter, two arms each: one value for every parameter and width, and AutoP's per-layer scaling from width
64 (where the two coincide, so width 64 is drawn in both)."""
import collections, glob, json, sys

runs = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob("res/hp.*.json"):
    r = json.load(open(f))
    runs[(r["opt"], r["hp"])][(r["n"], r["arm"], r["log2v"])].append(r["val"])
titles = {"fixed": "one value for every layer and width", "autop": "AutoP's per-layer scaling"}
panels = [{"name": f"{opt}: val loss", "arms": ["fixed", "autop"], "titles": titles,
           "rows": [{"scale": n, "arm": a, "x": x, "val": vals} for (n, arm, x), vals in sorted(by.items())
                    for a in ([arm] if n != 64 else ["fixed", "autop"])]}
          for (opt, hp), by in sorted(runs.items())]
json.dump({"panels": panels, "xlabel": "log2 initial estimate at width 64", "ylabel": "val loss"},
          open(sys.argv[1], "w"))
print({p["name"]: len(p["rows"]) for p in panels})
