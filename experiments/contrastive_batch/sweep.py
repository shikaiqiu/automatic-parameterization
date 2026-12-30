"""python sweep.py OUT.json: retrieval accuracy against the temperature at batch sizes 16 to 256, N = 32768 pairs each,
Adam's hyperparameters scaled from B0 = 16 by AutoP's answer (learning rate B^1/2, 1 - beta B, epsilon B^-1/2), three
seeds; prints the best temperature at each batch size. About six minutes on one core."""
import json, sys
import numpy as np
import infonce

BS, TAUS, SEEDS, N, B0 = (16, 32, 64, 128, 256), (0.02, 0.035, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5), 3, 32768, 16
out = []
for B in BS:
    r = B / B0
    hp = {"lr": 5e-3 * r ** 0.5, "rate1": min(0.05 * r, 1.0), "rate2": min(0.005 * r, 1.0), "eps": 1e-8 * r ** -0.5}
    for tau in TAUS:
        accs = [infonce.train(B, tau, hp, seed, N) for seed in range(SEEDS)]
        out.append({"B": B, "tau": tau, "acc": float(np.mean(accs)), "accs": accs, **hp})
        print(f"B={B:4d} tau={tau:<6g} acc={np.mean(accs):.3f}", flush=True)
json.dump(out, open(sys.argv[1], "w"))
for B in BS:
    rows = [o for o in out if o["B"] == B]
    best = max(rows, key=lambda o: o["acc"])
    print(f"B={B:4d}  best tau {best['tau']:<6g}  " + " ".join(f"{o['tau']:g}:{o['acc']:.3f}" for o in rows))
