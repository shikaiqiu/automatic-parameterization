"""python sweep_batch.py OPT N B BUDGET RULE LOG2LR SEED OUT.json"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import tfm_batch
opt, n, B, budget, rule, log2lr, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), \
    sys.argv[5], float(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
answer = json.load(open(f"answers/batch_{opt}.json" if rule in ("sp", "autop")
                        else f"answers/batch_{opt}_{rule}.json"))["exponents"]
t = time.time()
r = tfm_batch.run(opt, n, B, budget, "sp" if rule == "sp" else "autop", log2lr, seed, answer)
r.update(opt=opt, n=n, B=B, budget=budget, rule=rule, log2lr=log2lr, seed=seed, seconds=time.time() - t)
json.dump(r, open(out, "w"))
print("RESULT", opt, n, B, rule, log2lr, seed, r["val"], f"{r['seconds']:.0f}s")
