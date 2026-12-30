"""python sweep.py RULE E LOG2LR SEED OUT.json: the soft mixture of experts of moe.py learning a fixed random teacher
with SGD and momentum 0.9 (1000 steps, batches of 32, fresh inputs), at E experts and base learning rate 2^LOG2LR.
RULE 'sp' gives every parameter the base rate, 'autop' multiplies each rate by (E/4)^e with e from
answers/soft_sgdm.json (the router's and the experts' rates grow as E). The two coincide at E = 4. Writes the final
loss on 4096 held-out inputs. python sweep.py jobs > jobs.txt: the sweep, one line 'ID RULE E LOG2LR SEED' per run."""
import json, sys
import jax, jax.numpy as jnp, numpy as np
import moe

if sys.argv[1] == "jobs":
    for E in (4, 8, 16, 32, 64, 128):
        for rule in ("sp", "autop") if E > 4 else ("sp",):
            for e in range(-9, 3):
                for seed in (0, 1):
                    print(f"moe.{E}.{rule}.{e}.{seed} {rule} {E} {e} {seed}")
    sys.exit()

rule, E, log2lr, seed, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
steps, B, E0 = 1000, 32, 4
answer = json.load(open("answers/soft_sgdm.json"))["exponents"]
lrs = {k: 2.0 ** log2lr * ((E / E0) ** answer.get(f"hp:lr/{k}", 0.0) if rule == "autop" else 1.0)
       for k in ("W0", "R", "W1e", "W2e", "wout")}
teacher = np.random.default_rng(1234)
T1 = teacher.standard_normal((32, moe.D_IN)).astype(np.float32) / np.sqrt(moe.D_IN)
t2 = teacher.standard_normal(32).astype(np.float32) / np.sqrt(32)
target = lambda x: jnp.tanh(x @ T1.T) @ t2
p = {k: jnp.asarray(v) for k, v in moe.init(E, np.random.default_rng(seed)).items()}
mom = {k: jnp.zeros_like(v) for k, v in p.items()}
loss = lambda p, x: jnp.mean((moe.forward(p, x, "soft")[0] - target(x)) ** 2)


@jax.jit
def step(p, mom, x):
    g = jax.grad(loss)(p, x)
    mom = {k: 0.9 * mom[k] + g[k] for k in p}
    return {k: p[k] - lrs[k] * mom[k] for k in p}, mom


rng = np.random.default_rng(100 + seed)
for t in range(steps):
    p, mom = step(p, mom, jnp.asarray(rng.standard_normal((B, moe.D_IN)).astype(np.float32)))
xv = jnp.asarray(np.random.default_rng(99).standard_normal((4096, moe.D_IN)).astype(np.float32))
val = float(loss(p, xv))
json.dump({"rule": rule, "E": E, "log2lr": log2lr, "seed": seed, "val": val if np.isfinite(val) else None},
          open(out, "w"))
print("RESULT", rule, E, log2lr, seed, val)
