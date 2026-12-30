"""python solve.py: AutoP's answer for infonce.program_at over b = 1/B at a fixed number of examples (about a
minute)."""
from autop import autop
import infonce

res = autop(infonce.program_at, {"B": 8, "T": 4}, "b", scaled={"B": 4, "T": 8})
print("meets every requirement:", res.meets, "  (an exponent e means b^e = B^-e)")
for k, v in sorted(res.exponents.items()):
    print(f"  {k:12s} {v:+.2f}   range {res.intervals[k]}")
