"""AutoP on the training programs of the paper's experiments, each checked against the rule it uses:
python -m picodo.paper_programs [name ...]   (from the repository root).

Each program is the paper's own model and optimizer code (picodo, through picodo/autop_program.py) at
small sizes, solved from scratch over one size. It passes when the solve returns one answer that meets
every requirement and equals the exponents in picodo/paper_programs.json (every exponent not listed
there is 0), whose "rule" field states the rule in words."""
import json
import os
import sys
import time

from omegaconf import OmegaConf

from autop import autop
from picodo import autop_program as picodo_prog

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = json.load(open(os.path.join(HERE, "paper_programs.json")))


def program(p):
    cfg = OmegaConf.to_container(OmegaConf.load("picodo/configs/default.yaml"), resolve=False)
    assert isinstance(cfg, dict)
    cfg.pop("defaults", None)
    cfg["arch"] = p["arch"]
    cfg["model"].update(p["model"])
    cfg["opt"]["name"] = p["opt"]
    cfg["wandb_mode"] = "disabled"
    if p["symbol"] == "b":
        return picodo_prog.make(cfg, "b", B=4), {"B": 8, "T": 4}, {"B": 4, "T": 8}
    return picodo_prog.make(cfg, p["symbol"], B=2), {p["symbol"]: p["base"]}, None


def check(p):
    program_at, base, scaled = program(p)
    t0 = time.time()
    res = autop(program_at, base, p["symbol"], scaled=scaled)
    want = p["expected"]
    off = {k: (round(v, 3), want.get(k, 0.0)) for k, v in res.exponents.items() if abs(v - want.get(k, 0.0)) > 1e-6}
    ok = res.meets and len(res.answers) == 1 and not off
    return ok, f"{'PASS' if ok else 'FAIL'} meets={res.meets} answers={len(res.answers)} " \
               f"{'off=' + str(off) if off else ''} ({time.time() - t0:.0f}s)"


def main(names):
    todo = [p for p in PROGRAMS if not names or p["name"] in names]
    passed = 0
    for p in todo:
        ok, line = check(p)
        passed += ok
        print(f"{p['name']:34s} {line}\n    {p['rule']}", flush=True)
    print(f"{passed}/{len(todo)} pass")


if __name__ == "__main__":
    main(sys.argv[1:])
