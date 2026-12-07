"""python collect.py RESDIR OUT.json: every res/*.json run joined into rows per optimizer, the base width's runs
(where the rules coincide) counted under both rules."""
import collections, glob, json, os, sys
rows = collections.defaultdict(list)
for f in glob.glob(os.path.join(sys.argv[1], "*.json")):
    try:
        d = json.load(open(f))
    except ValueError:
        continue
    if "val" not in d:
        continue
    rules = ("sp", "autop") if d["n"] == 64 else (d["rule"],)
    for rule in rules:
        rows[(d["opt"], d["n"], rule, d["log2lr"])].append((d["seed"], d["val"], d["train"], d.get("diverged_at")))
out = collections.defaultdict(list)
for (opt, n, rule, e), v in sorted(rows.items()):
    v = sorted(v)
    out[opt].append({"n": n, "rule": rule, "log2lr": e, "seeds": [s for s, *_ in v], "val": [x for _, x, _, _ in v],
                     "train": [x for _, _, x, _ in v]})
json.dump(out, open(sys.argv[2], "w"))
for opt, rs in out.items():
    print(opt, len(rs), "points")
