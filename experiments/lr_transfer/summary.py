"""The best learning rate and its loss at each size, under both rules: python summary.py 'out/gpt2_*.json' ..."""
import glob, json, sys
import numpy as np

for pattern in sys.argv[1:]:
    best = {}
    for f in sorted(glob.glob(pattern)):
        for r in json.load(open(f))["rows"]:
            if all(x is not None and np.isfinite(x) for x in r["loss"]):
                key, loss = (bool(r["autop"]), int(r["D"])), float(np.mean(r["loss"]))
                if key not in best or loss < best[key][1]:
                    best[key] = (r["log2lr"], loss)
    print(pattern)
    for rule in (False, True):
        print("  autop" if rule else "  sp   ",
              "  ".join(f"{size}: 2^{e:g} {loss:.3f}" for (a, size), (e, loss) in sorted(best.items()) if a == rule))
