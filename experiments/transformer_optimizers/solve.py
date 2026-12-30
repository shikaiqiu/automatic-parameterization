"""python solve.py KIND OUT.json [OPT]: AutoP's answer for one of this folder's training programs, written to OUT.json.

KIND  program                                                         size that grows
width tfm.program_at_for(OPT): two pre-LN blocks, optax's OPT         the width, from 16
batch tfm_batch.program_at_for(OPT): the same model over the batch    b = 1/B at a fixed number of examples (B 8 -> 4)
ema   tfm_ema.program_at_for(): Adam with a weight average            b = 1/B, as for batch
lora  tfm_lora.program_at_for(opt=OPT): LoRA adapters, frozen base    the adapters' rank, from 4

The sweeps read the answers as answers/OPT.json (width), answers/batch_OPT.json, answers/ema.json and answers/lora.json.
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
from autop import autop

if len(sys.argv) < 3:
    raise SystemExit(__doc__)
kind, out = sys.argv[1], sys.argv[2]
opt = sys.argv[3] if len(sys.argv) > 3 else "adam"
if kind == "width":
    import tfm
    args = tfm.program_at_for(opt), {"width": 16}, "width", None
elif kind == "batch":
    import tfm_batch
    args = tfm_batch.program_at_for(opt), {"B": 8, "T": 4}, "b", {"B": 4, "T": 8}
elif kind == "ema":
    import tfm_ema
    args = tfm_ema.program_at_for(), {"B": 8, "T": 4}, "b", {"B": 4, "T": 8}
elif kind == "lora":
    import tfm_lora
    args = tfm_lora.program_at_for(opt=opt), {"rank": 4}, "rank", None
else:
    raise SystemExit(__doc__)
t = time.time()
res = autop(args[0], base=args[1], symbol=args[2], scaled=args[3])
json.dump({"kind": kind, "opt": opt, "seconds": time.time() - t, "meets": bool(res.meets), "exponents": res.exponents,
           "intervals": {k: list(v) for k, v in res.intervals.items()},
           "violations": [[str(a), str(b)] for a, b in res.violations], "unused": list(res.unused),
           "symmetries": res.symmetries}, open(out, "w"), indent=1)
print(kind, opt, "meets" if res.meets else "meets no exponents", f"({time.time() - t:.0f} s)")
for k, v in sorted(res.exponents.items()):
    print(f"  {k:32s} {v:+.3f}  {res.intervals.get(k)}")
