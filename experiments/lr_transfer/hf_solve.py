"""AutoP's answer for one HuggingFace Flax model over the width, saved as JSON: python hf_solve.py KIND OUTDIR"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
from autop import autop
from autop.examples import hf as H
import hf_extra  # noqa: F401                            (adds the kinds bert_lm, roberta_lm, electra_lm)

kind, out = sys.argv[1], sys.argv[2]
t0 = time.time()
res = autop(H.program_at_for(kind), base={"width": 16}, symbol="width", log=lambda m: print(m, flush=True))
json.dump({"kind": kind, "meets": bool(res.meets), "exponents": {k: float(v) for k, v in res.exponents.items()},
           "seconds": time.time() - t0}, open(f"{out}/{kind}.json", "w"), indent=1)
print(f"DONE {kind} meets={res.meets} in {time.time() - t0:.0f}s", flush=True)
