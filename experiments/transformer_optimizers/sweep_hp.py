"""python sweep_hp.py OPT N ARM HP LOG2V SEED LOG2LR STEPS OUT.json: one hyperparameter HP of optimizer OPT swept at
width N (its base value 2^LOG2V at width 64), every other hyperparameter at AutoP's answer from width 64. ARM 'fixed'
holds HP at its base value at every width and for every parameter (one value, as the optimizer is used), 'autop'
scales each parameter's as AutoP's answer does."""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import tfm
opt, n, arm, hp, log2v, seed, log2lr, steps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], \
    float(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8]), sys.argv[9]
answer = json.load(open(f"answers/{opt}.json"))["exponents"]
t = time.time()
r = tfm.run(opt, n, "autop", log2lr, seed, answer=answer, steps=steps, base_hp={hp: 2.0 ** log2v},
            fixed=(hp,) if arm == "fixed" else ())
r.update(opt=opt, n=n, arm=arm, hp=hp, log2v=log2v, seed=seed, log2lr=log2lr, steps=steps, seconds=time.time() - t)
json.dump(r, open(out, "w"))
print("RESULT", opt, n, arm, hp, log2v, seed, r["val"], f"{r['seconds']:.0f}s")
