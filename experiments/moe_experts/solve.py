"""python solve.py ROUTING OPT [aux]: AutoP's answer over the number of experts (4 -> 8) for moe.program_at_for, written
to answers/ROUTING_OPT[_aux].json. ROUTING: soft or topk; OPT: adam or sgdm."""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import moe
from autop import autop

routing, opt = sys.argv[1], sys.argv[2]
aux = len(sys.argv) > 3 and sys.argv[3] == "aux"
t = time.time()
res = autop(moe.program_at_for(routing, opt, aux=aux), base={"E": 4}, symbol="E")
os.makedirs("answers", exist_ok=True)
name = f"{routing}_{opt}" + ("_aux" if aux else "")
json.dump({"routing": routing, "opt": opt, "aux": aux, "seconds": time.time() - t, "meets": bool(res.meets),
           "exponents": res.exponents, "intervals": {k: list(v) for k, v in res.intervals.items()},
           "violations": [[str(a), str(b)] for a, b in res.violations], "unused": list(res.unused),
           "symmetries": res.symmetries}, open(f"answers/{name}.json", "w"), indent=1)
print(name, "meets" if res.meets else "meets no exponents", f"({time.time() - t:.0f} s)")
for k, v in sorted(res.exponents.items()):
    lo, hi = res.intervals.get(k, (v, v))
    print(f"  {k:12s} E^{v:+.3f}" + (f"  [{lo:+.2f}, {hi:+.2f}]" if hi - lo > 1e-6 else ""))
if res.violations:
    print("  short:", res.violations[:4])
