"""python collect_b.py KIND RESDIR SPEC.json [OPT]: the runs of one sweep as a fig_sweep.py spec.
KIND: eps, ema, batch (with OPT), lora."""
import collections, glob, json, os, sys
kind, resdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
opt = sys.argv[4] if len(sys.argv) > 4 else None
recs = []
for f in glob.glob(os.path.join(resdir, f"{kind}.*.json")):
    try:
        d = json.load(open(f))
    except ValueError:
        continue
    if "val" in d or "val_ema" in d:
        recs.append(d)
groups = collections.defaultdict(list)
if kind == "eps":
    for d in recs:
        for arm in (("fixed", "autop") if d["n"] == 64 else (d["arm"],)):
            groups[(d["n"], arm, d["log2eps"])].append(d["val"])
    spec = {"panels": [{"name": "Adam: validation loss", "arms": ["fixed", "autop"], "scale_label": "width",
                        "titles": {"fixed": "one epsilon at every width", "autop": "AutoP's epsilon per layer"}}],
            "xlabel": "log$_2$ of the base epsilon"}
elif kind == "ema":
    for d in recs:
        for arm in (("fixed", "autop") if d["B"] == 8 else (d["arm"],)):
            groups[(d["B"], arm, d["log2ema"])].append(d["val_ema"])
    spec = {"panels": [{"name": "loss of the averaged weights", "arms": ["fixed", "autop"], "scale_label": "batch",
                        "titles": {"fixed": "average's rate fixed", "autop": "AutoP: rate scaled with the batch"}}],
            "xlabel": "log$_2$ of the average's rate 1 - beta at batch size 8"}
elif kind == "batch":
    for d in recs:
        if d["opt"] != opt:
            continue
        for arm in (("sp", "autop") if d["B"] == 8 else (d["rule"],)):
            groups[(d["B"], arm, d["log2lr"])].append(d["val"])
    spec = {"panels": [{"name": f"{opt}: validation loss", "arms": ["sp", "autop"], "scale_label": "batch",
                        "titles": {"sp": "every hyperparameter fixed", "autop": "AutoP's batch-size rules"}}],
            "xlabel": "log$_2$ of the base learning rate (batch size 8)"}
elif kind == "lora":
    for d in recs:
        for arm in (("lora", "rslora", "autop") if d["r"] == 8 else (d["rule"],)):
            groups[(d["r"], arm, d["log2lr"])].append(d["val"])
    spec = {"panels": [{"name": "LoRA on code: validation loss", "arms": ["lora", "rslora", "autop"],
                        "scale_label": "rank", "titles": {"lora": "LoRA: alpha / "
                                                                  "r", "rslora": "rsLoRA: alpha / sqrt(r)",
                                                           "autop": "AutoP's answer from rank 8"}}],
            "xlabel": "log$_2$ of the base learning rate (rank 8)"}
spec["panels"][0]["rows"] = [{"scale": s, "arm": a, "x": x, "val": v} for (s, a, x), v in sorted(groups.items())]
json.dump(spec, open(out, "w"))
print(kind, len(recs), "runs,", len(groups), "points")
