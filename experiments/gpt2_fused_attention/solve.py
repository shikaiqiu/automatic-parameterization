"""python solve.py: AutoP's answer for HuggingFace's Flax GPT-2 as the library ships it, over the width (one block,
widths 16 and 32, Adam: autop.examples.hf), written to answers/gpt2.json, which sweep.py reads. A few minutes on one
core; needs `transformers`."""
import json
import os
import time
import warnings

warnings.filterwarnings("ignore")
from autop import autop
from autop.examples.hf import program_at_for

t = time.time()
res = autop(program_at_for("gpt2"), base={"width": 16}, symbol="width")
os.makedirs("answers", exist_ok=True)
json.dump({"meets": bool(res.meets), "seconds": round(time.time() - t), "exponents": res.exponents},
          open("answers/gpt2.json", "w"), indent=1, sort_keys=True)
print("gpt2", "meets every requirement" if res.meets else "meets no exponents", f"({time.time() - t:.0f} s)")
for k, v in sorted(res.exponents.items()):
    if not k.startswith("hp:eps"):
        print(f"  {k:60s} {v:+.2f}")
