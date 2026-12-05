"""python sweep_eps.py OPT N ARM LOG2EPS SEED LOG2LR STEPS OUT.json: Adam's epsilon swept at width N, every other
hyperparameter at AutoP's answer from width 64; ARM 'fixed' holds one epsilon at every width, 'autop' scales it."""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import tfm
opt, n, arm, log2eps, seed, log2lr, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), \
    int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
answer = json.load(open(f"answers/{opt}.json"))["exponents"]
t = time.time()
r = tfm.run(opt, n, "autop", log2lr, seed, answer=answer, steps=steps, base_hp={"eps": 2.0 ** log2eps},
            fixed=("eps",) if arm == "fixed" else ())
r.update(opt=opt, n=n, arm=arm, log2eps=log2eps, seed=seed, log2lr=log2lr, steps=steps, seconds=time.time() - t)
json.dump(r, open(out, "w"))
print("RESULT", opt, n, arm, log2eps, seed, r["val"], f"{r['seconds']:.0f}s")
