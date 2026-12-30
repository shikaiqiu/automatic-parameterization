"""AutoP's exponents over the batch size for optax's optimizers as they ship (autop.cases.batch.optax_opt: the suite's
3-layer MLP, each decay passed as 1 - rate with the rate a hyperparameter), at a fixed number of examples, the batch
halving while the steps double. Exponents are in b = 1/B, so a learning rate as B^x shows as -x.
python experiments/batch_optimizers/predict.py [NAME...]   (writes predictions.json next to this file)"""
import json, os, sys, time

from autop import autop
from autop.cases.batch import optax_opt

NAMES = ("adam", "amsgrad", "rmsprop", "sfadamw", "adamax", "adagrad", "lion", "novograd", "sgdm")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "predictions.json")

preds = json.load(open(OUT)) if os.path.exists(OUT) else {}
for name in sys.argv[1:] or NAMES:
    t0 = time.time()
    r = autop(optax_opt(name), {"B": 8, "T": 4}, "b", scaled={"B": 4, "T": 8})
    hp = {k: v for k, v in r.exponents.items() if k.startswith("hp:")}
    preds[name] = {"meets": bool(r.meets), "exponents": hp,
                   "intervals": {k: [float(x) for x in r.intervals[k]] for k in hp}}
    print(f"{name}: meets={r.meets}, learning rate ~ B^{-hp['hp:lr']:g}, {hp}, {time.time() - t0:.0f}s", flush=True)
    json.dump(preds, open(OUT, "w"), indent=1)
