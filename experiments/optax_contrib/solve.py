"""python solve.py OUT.json NAME[:global] ...: AutoP over the width for each optimizer (programs.py), its exponents,
whether they meet every requirement, the requirements missed, its exact symmetries and the solve's time; a refusal
is recorded with its reason."""
import json
import sys
import time
import warnings

warnings.filterwarnings("ignore")
from autop import autop
from programs import make

out, names = sys.argv[1], sys.argv[2:]
res = {}
for spec in names:
    name, _, mode = spec.partition(":")
    t0 = time.time()
    try:
        r = autop(make(name, glob=mode == "global"), base={"width": 32}, symbol="width")
        res[spec] = {"exponents": r.exponents, "meets": r.meets, "violations": r.violations[:8],
                     "symmetries": [str(s) for s in r.symmetries],
                     "intervals": {k: list(v) for k, v in r.intervals.items()
                                                                                 if v[0] != v[1]},
                     "written": r.written, "seconds": round(time.time() - t0, 1)}
    except Exception as e:                       # a refusal names what the calculus has no rule for
        res[spec] = {"refused": f"{type(e).__name__}: {str(e)[:300]}", "seconds": round(time.time() - t0, 1)}
    print(spec, json.dumps(res[spec])[:600], flush=True)
    json.dump(res, open(out, "w"), indent=1)
