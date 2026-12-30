"""python hyperball_rule.py OPT ADAM.json OUT.json: the width rule for Hyperball around Adam (OPT adamh) or Muon
(muonh).

Hyperball keeps each hidden matrix on a sphere of radius R and takes steps of relative size lr,
W <- R normalize(W - lr R normalize(u)). For a layer's output to change by a width-independent amount the relative
step must shrink as D^-1/2, so the step becomes negligible next to the weights inside the radial projection and no
exponents satisfy maximal balance exactly: AutoP's search (solve.py width) does not settle on this program. This
script writes the rule in which only that term is negligible and verifies it with autop.check:

    initialization, embeddings, gains, readout   Adam's muP (ADAM.json, from solve.py width answers/adam.json adam)
    radius R of a hidden matrix                  the Frobenius norm of its muP initialization: D^1/2, D^0 for the keys
    learning rate of a hidden matrix             D^-1/2

The check reports the one term it misses, at the projection in matrix_opts.hyperball.
"""
import json
import sys
import warnings

warnings.filterwarnings("ignore")
from autop import check

import tfm

opt, adam_file, out = sys.argv[1], sys.argv[2], sys.argv[3]
adam = json.load(open(adam_file))["exponents"]
program = tfm.program_at_for(opt)
_, (params, _, hp) = program({"width": 16})
e = {}
for k in params:
    e[f"init:{k}"] = adam[f"init:{k}"]
    e[f"hp:lr/{k}"] = adam[f"hp:lr/{k}"]
    if k in hp.get("eps", {}):
        e[f"hp:eps/{k}"] = adam[f"hp:eps/{k}"]
    if tfm.hidden(k):
        e[f"hp:lr/{k}"] = -0.5
        e[f"hp:R/{k}"] = adam[f"init:{k}"] + 1.0        # entries at D^init, D x D (or 4D x D) of them
c = check(program, {"width": 16}, "width", e)
print(c)
json.dump({"kind": "width", "opt": opt, "meets": bool(c.meets), "exponents": e,
           "violations": [[str(a), str(b)] for a, b in c.violations]}, open(out, "w"), indent=1)
