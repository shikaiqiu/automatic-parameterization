"""python solve.py [AGG]: AutoP's answer over the number of nodes for gnn.program_at_for(AGG), written to
answers/gnn_AGG.json (run.py reads answers/gnn_adjdata.json). AGG: adj (the program closes over the adjacency),
adjdata (the adjacency passed as data, the default) or all (the complete graph's sum over every node)."""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import gnn
from autop import autop

agg = sys.argv[1] if len(sys.argv) > 1 else "adjdata"
t = time.time()
res = autop(gnn.program_at_for(agg), base={"nodes": 32}, symbol="nodes")
os.makedirs("answers", exist_ok=True)
json.dump({"agg": agg, "seconds": time.time() - t, "meets": bool(res.meets), "exponents": res.exponents,
           "intervals": {k: list(v) for k, v in res.intervals.items()},
           "violations": [[str(a), str(b)] for a, b in res.violations], "unused": list(res.unused),
           "symmetries": res.symmetries}, open(f"answers/gnn_{agg}.json", "w"), indent=1)
print(agg, "meets" if res.meets else "meets no exponents", f"({time.time() - t:.0f} s)")
for k, v in sorted(res.exponents.items()):
    print(f"  {k:20s} N^{v:+.3f}  {res.intervals.get(k)}")
