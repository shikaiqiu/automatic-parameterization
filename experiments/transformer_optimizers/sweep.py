"""python sweep.py OPT N RULE LOG2LR SEED STEPS OUT.json: one training run on character-level OpenWebText."""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import tfm

opt, n, rule, log2lr, seed, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), \
    int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
answer = json.load(open(f"answers/{opt}.json"))["exponents"] if rule == "autop" else None
t = time.time()
r = tfm.run(opt, n, rule, log2lr, seed, answer=answer, steps=steps)
r.update(opt=opt, n=n, rule=rule, log2lr=log2lr, seed=seed, steps=steps, seconds=time.time() - t)
json.dump(r, open(out, "w"))
print("RESULT", opt, n, rule, log2lr, seed, r["val"], r["train"], f"{r['seconds']:.0f}s")
