"""python sweep_lora.py RULE R LOG2LR SEED STEPS OUT.json (base model base.npz, code corpus from /usr/lib)"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import tfm_lora
rule, r, log2lr, seed, steps, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), \
    int(sys.argv[5]), sys.argv[6]
answer = json.load(open("answers/lora.json"))["exponents"]
base = dict(np.load("base.npz"))
t = time.time()
r_ = tfm_lora.run(base, rule, r, log2lr, seed, answer, steps=steps, corpus=tfm_lora.code_corpus())
r_.update(rule=rule, r=r, log2lr=log2lr, seed=seed, steps=steps, seconds=time.time() - t)
json.dump(r_, open(out, "w"))
print("RESULT", rule, r, log2lr, seed, r_["val"], r_["val0"], f"{r_['seconds']:.0f}s")
