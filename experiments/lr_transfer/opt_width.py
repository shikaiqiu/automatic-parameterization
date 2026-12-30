"""Learning-rate sweep of the small transformer of experiments/transformer_optimizers at one width with one optax
optimizer, on a GPU: standard practice (rule "sp") and AutoP's answer from the anchor width (rule "autop"). All
learning rates and seeds of a rule train at once under vmap.

    python opt_width.py OPT WIDTH ANSWERS_DIR OUT.json [steps] [seeds] [lo:hi of log2 lr]

ANSWERS_DIR holds OPT.json from ../transformer_optimizers/solve.py width. Environment: ANCHOR (the base width, 64),
LR_STEP (the grid's spacing in octaves, 1), CHUNK (runs per vmap call), REFRESH_EVERY (Shampoo and SOAP: steps
between eigendecompositions, 10).
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../transformer_optimizers"))
import numpy as np
import jax, jax.numpy as jnp
import optax
import tfm

opt, n, ans_dir, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
SEEDS = int(sys.argv[6]) if len(sys.argv) > 6 else 2
lo, hi = (int(x) for x in sys.argv[7].split(":")) if len(sys.argv) > 7 else (-13, -3)
STEP = float(os.environ.get("LR_STEP", 1.0))          # the grid's spacing in octaves
LOG2_LRS = [float(x) for x in np.arange(lo, hi + STEP / 2, STEP)]
S, B, N0, EVAL_BATCHES = 64, 64, int(os.environ.get("ANCHOR", 64)), 8
EVERY = int(os.environ.get("REFRESH_EVERY", 10))      # Shampoo and SOAP: steps between eigendecompositions
answer = json.load(open(f"{ans_dir}/{opt}.json"))["exponents"]
r = n / N0
extra, _ = tfm.OPTS[opt]

def tokens(split, count, seed):
    d = np.memmap(os.path.join(tfm.DATA, split + ".bin"), dtype=np.uint8, mode="r")
    idx = np.random.default_rng(seed).integers(0, len(d) - S - 2, count)
    return np.minimum(d[idx[:, None] + np.arange(S + 1)[None]].astype(np.int32), tfm.V - 1)

train = jnp.asarray(np.stack([tokens("train", STEPS * B, 100 + s).reshape(STEPS, B, S + 1) for s in range(SEEDS)]))
evalx = jnp.asarray(tokens("val", EVAL_BATCHES * B, 7).reshape(EVAL_BATCHES, B, S + 1))

def setup(rule, seed):
    """Initial parameters, per-parameter learning-rate multipliers and the other hyperparameters of one run."""
    params = tfm.init(n, np.random.default_rng(seed), S)
    # a default that depends on the parameter (Hyperball's radius) is read from the standard initialization, at this
    # width under "sp" and at the base width under "autop"
    at = tfm.init(N0, np.random.default_rng(seed), S) if rule == "autop" else dict(params)
    if rule == "autop":
        for k, v in params.items():
            e = answer.get(f"init:{k}")
            if e is None:
                continue
            std = tfm.sp_std(k, N0)
            params[k] = (v * r ** e if std is None else (v / tfm.sp_std(k, n)) * std * r ** e).astype(np.float32)
    hp = tfm.make_hp(opt, params, lr=1.0)
    for name in hp:
        for k in hp[name]:
            base = 1.0 if name == "lr" else tfm.default(opt, name, k, at[k])
            e = answer.get(f"hp:{name}/{k}", 0.0) if rule == "autop" else 0.0
            hp[name][k] = np.float32(base * r ** e)
    return params, hp

def loss_fn(p, x):
    return tfm.ce(tfm.forward(p, x[:, :-1]), x[:, 1:])

def make_run(hp0, keys):
    def run(p, lr0, seed):
        hp = {name: ({k: lr0 * v for k, v in d.items()} if name == "lr" else d) for name, d in hp0.items()}
        tx = tfm.make_tx(opt, hp, keys, decay_steps=STEPS)
        def step(carry, t):
            p, st = carry
            l, g = jax.value_and_grad(loss_fn)(p, train[seed, t])
            u, st = tx.update(g, st, p, **({"refresh": t % EVERY == 0} if opt in tfm.REFRESHED else {}))
            return (optax.apply_updates(p, u), st), l
        (p, st), ls = jax.lax.scan(step, (p, tx.init(p)), jnp.arange(STEPS))
        pe = tfm.eval_params(opt, p, st)
        return jnp.mean(jax.lax.map(lambda x: loss_fn(pe, x), evalx)), jnp.mean(ls[-STEPS // 10:])
    return jax.jit(jax.vmap(run))

chunk = int(os.environ.get("CHUNK", 22 if n <= 256 else 11 if n <= 512 else 6))
rows, t0 = [], time.time()
for rule in ("sp", "autop"):
    combos = [(e, s) for e in LOG2_LRS for s in range(SEEDS)]
    inits = {s: setup(rule, s) for s in range(SEEDS)}
    run = make_run(inits[0][1], list(inits[0][0]))
    res = {}
    for i in range(0, len(combos), chunk):
        cs = combos[i:i + chunk]
        p = {k: jnp.stack([jnp.asarray(inits[s][0][k]) for _, s in cs]) for k in inits[0][0]}
        ev, tr = run(p, jnp.asarray([2.0 ** e for e, _ in cs], jnp.float32), jnp.asarray([s for _, s in cs]))
        for (e, s), a, b in zip(cs, np.asarray(ev), np.asarray(tr)):
            res[(e, s)] = (float(a) if np.isfinite(a) else None, float(b) if np.isfinite(b) else None)
    for e in LOG2_LRS:
        rows.append({"D": n, "autop": rule == "autop", "log2lr": e, "loss": [res[(e, s)][0] for s in range(SEEDS)],
                     "train": [res[(e, s)][1] for s in range(SEEDS)]})
        print(f"{opt} width {n} {rule:6s} lr 2^{e:+g} eval {rows[-1]['loss']} ({time.time() - t0:.0f}s)", flush=True)
json.dump({"opt": opt, "D": n, "steps": STEPS, "seeds": SEEDS, "B": B, "S": S, "anchor": N0, "rows": rows},
          open(out, "w"))
print("DONE", flush=True)
