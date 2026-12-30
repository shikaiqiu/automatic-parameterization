"""python sweep_ema.py N B BUDGET ARM LOG2EMA SEED LOG2LR OUT.json"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import tfm_ema
n, B, budget, arm, log2ema, seed, log2lr, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], \
    float(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), sys.argv[8]
answer = json.load(open("answers/ema.json"))["exponents"]
base = {"lr": 2.0 ** log2lr, "eps": 1e-8, "r1": 0.05, "r2": 0.002}
t = time.time()
r = tfm_ema.run(n, B, budget, arm, log2ema, seed, answer, base, B0=8)
r.update(n=n, B=B, budget=budget, arm=arm, log2ema=log2ema, seed=seed, log2lr=log2lr, seconds=time.time() - t)
json.dump(r, open(out, "w"))
print("RESULT", n, B, arm, log2ema, seed, r["val_ema"], r["val"], f"{r['seconds']:.0f}s")
