"""python sweep_wd.py OPT N ARM LOG2WD SEED LOG2LR STEPS OUT.json: the weight decay swept at width N, every other
hyperparameter at AutoP's answer from width 64; ARM 'fixed' holds one weight decay at every width, 'autop' scales it."""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import tfm
opt, n, arm, log2wd, seed, log2lr, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), \
    int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
answer = json.load(open(f"answers/{opt}.json"))["exponents"] if n != 64 else {}
t = time.time()
import os
decay = os.environ.get("DECAY", "0") == "1"      # the learning rate decays linearly to zero over the run
r = tfm.run(opt, n, "autop", log2lr, seed, answer=answer, steps=steps, base_hp={"wd": 2.0 ** log2wd},
            fixed=("wd",) if arm == "fixed" else (), decay=decay)
r.update(opt=opt, n=n, arm=arm, log2wd=log2wd, seed=seed, log2lr=log2lr, steps=steps, decay=decay,
         seconds=time.time() - t)
json.dump(r, open(out, "w"))
print("RESULT", opt, n, arm, log2wd, seed, r["val"], f"{r['seconds']:.0f}s")
