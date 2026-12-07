"""Job lists for the sweeps after the width transfer (one line per run, 'ID ARGS...', for run_jobs.sh):
  python gen_jobs_b.py eps OPT LOG2LR STEPS WIDTHS     -> 'ID OPT N ARM LOG2EPS SEED LOG2LR STEPS'   (sweep_eps.py)
  python gen_jobs_b.py wd OPT LOG2LR STEPS WIDTHS      -> 'ID OPT N ARM LOG2WD SEED LOG2LR STEPS'    (sweep_wd.py)
  python gen_jobs_b.py ema N BUDGET LOG2LR BATCHES     -> 'ID N B BUDGET ARM LOG2EMA SEED LOG2LR'    (sweep_ema.py)
  python gen_jobs_b.py batch OPT N BUDGET BATCHES      -> 'ID OPT N B BUDGET RULE LOG2LR SEED'      (sweep_batch.py)
  python gen_jobs_b.py lora STEPS RANKS                -> 'ID RULE R LOG2LR SEED STEPS'             (sweep_lora.py)
  python gen_jobs_b.py hp OPT HP VALUES SEEDS LOG2LR STEPS WIDTHS -> 'ID OPT N ARM HP LOG2V SEED LOG2LR STEPS'
                                     (sweep_hp.py, VALUES as LO:HI:STEP or a comma list of log2 values)"""
import sys
kind = sys.argv[1]
if kind == "eps":
    opt, lr, steps, widths = sys.argv[2], sys.argv[3], sys.argv[4], [int(w) for w in sys.argv[5].split(",")]
    for n in widths:
        for arm in ("fixed", "autop"):
            if n == 64 and arm == "autop":
                continue
            for e in (-40, -36, -32, -28, -26, -24, -22, -20, -18, -16, -14, -12, -10, -8, -6):
                for seed in (0, 1):
                    print(f"eps.{opt}.{n}.{arm}.{e}.{seed} {opt} {n} {arm} {e} {seed} {lr} {steps}")
elif kind == "wd":
    opt, lr, steps, widths = sys.argv[2], sys.argv[3], sys.argv[4], [int(w) for w in sys.argv[5].split(",")]
    for n in widths:
        for arm in ("fixed", "autop"):
            if n == 64 and arm == "autop":
                continue
            for e in range(-6, 5):
                for seed in (0,):
                    print(f"wd.{opt}.{n}.{arm}.{e}.{seed} {opt} {n} {arm} {e} {seed} {lr} {steps}")
elif kind == "ema":
    n, budget, lr, Bs = sys.argv[2], sys.argv[3], sys.argv[4], [int(b) for b in sys.argv[5].split(",")]
    for B in Bs:
        for arm in ("fixed", "autop"):
            if B == 8 and arm == "autop":
                continue
            for e in range(-15, 0):
                for seed in (0, 1):
                    print(f"ema.{n}.{B}.{arm}.{e}.{seed} {n} {B} {budget} {arm} {e} {seed} {lr}")
elif kind == "batch":
    from gen_jobs import GRID
    opt, n, budget, Bs = sys.argv[2], sys.argv[3], sys.argv[4], [int(b) for b in sys.argv[5].split(",")]
    for B in Bs:
        for rule in ("sp", "autop"):
            if B == 8 and rule == "autop":
                continue
            for e in GRID[opt]:
                for seed in (0, 1):
                    print(f"batch.{opt}.{B}.{rule}.{e}.{seed} {opt} {n} {B} {budget} {rule} {e} {seed}")
elif kind == "lora":
    steps, ranks = sys.argv[2], [int(r) for r in sys.argv[3].split(",")]
    for r in ranks:
        for rule in ("lora", "rslora", "autop"):
            if r == 8 and rule != "lora":
                continue
            for e in range(-16, -3):
                for seed in (0, 1):
                    print(f"lora.{r}.{rule}.{e}.{seed} {rule} {r} {e} {seed} {steps}")
elif kind == "hp":
    opt, hp, values, seeds = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5].split(",")
    if ":" in values:
        lo, hi, step = (int(v) for v in values.split(":"))
        values = range(lo, hi + 1, step)
    else:
        values = [int(v) for v in values.split(",")]
    lr, steps, widths = sys.argv[6], sys.argv[7], [int(w) for w in sys.argv[8].split(",")]
    for n in widths:
        for arm in ("fixed", "autop"):
            if n == 64 and arm == "autop":
                continue
            for e in values:
                for seed in seeds:
                    print(f"hp.{opt}.{hp}.{n}.{arm}.{e}.{seed} {opt} {n} {arm} {hp} {e} {seed} {lr} {steps}")
