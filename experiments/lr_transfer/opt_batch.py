"""Learning-rate sweep of the small transformer of experiments/transformer_optimizers at one batch size and a fixed
budget of sequences, on a GPU. Rule "sp" holds every hyperparameter at its value at the base batch size B0, rule
"autop" scales each by (B/B0)^-e, where e is AutoP's exponent of b = 1/B (answers/batch_OPT.json). All learning
rates and seeds of a rule train at once under vmap.

    python opt_batch.py OPT B ANSWERS_DIR OUT.json [budget] [seeds] [lo:hi of log2 lr]

ANSWERS_DIR holds batch_OPT.json from ../transformer_optimizers/solve.py batch. Environment: ANCHOR (the base batch
size, 16), RATE_MULT (the rates 1 - beta at the base batch size over optax's defaults, 0.5), ANSWER (another rule's
file, batch_ANSWER.json), CHUNK (runs per vmap call). To sweep another hyperparameter, set HYPER to its name (wd, r1,
r2, rm) and BASE_LR to log2 of the learning rate at the base batch size: lo:hi is then the range of log2 of the
multiplier on that hyperparameter's base value, and a rate that would exceed one is left out. BASE sets values at
the base batch size by name, e.g. BASE="wd=0.025,r1=0.01". CONFIGS=N trains N random configurations of every
hyperparameter (the learning rate uniform in lo:hi octaves, the others a random multiple of their base values) under
both rules, the same configurations at every batch size. POOL trains on a fixed pool of that many sequences drawn with
replacement (several epochs over a small training set, where the weight decay has an optimum) instead of fresh ones.
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../transformer_optimizers"))
import numpy as np
import jax, jax.numpy as jnp
import optax
import tfm, tfm_batch

opt, B, ans_dir, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
BUDGET = int(sys.argv[5]) if len(sys.argv) > 5 else 64000
SEEDS = int(sys.argv[6]) if len(sys.argv) > 6 else 2
lo, hi = (int(x) for x in sys.argv[7].split(":")) if len(sys.argv) > 7 else (-14, -4)
LOG2_LRS = list(range(lo, hi + 1))
N, S, B0, EVAL_B, EVAL_BATCHES = 128, 64, int(os.environ.get("ANCHOR", 16)), 64, 8
# the moment rates 1 - beta at B0, as a multiple of optax's defaults
RATE_MULT = float(os.environ.get("RATE_MULT", 0.5))
HYPER, BASE_LR = os.environ.get("HYPER", "lr"), float(os.environ.get("BASE_LR", 0.0))
# this many random configurations of every hyperparameter instead of a sweep
CONFIGS = int(os.environ.get("CONFIGS", 0))
# half-range in octaves of a random multiplier (2 for the rates and others)
SPAN = {"wd": 3.0, "eps": 8.0}
T = BUDGET // B
# ANSWER: another rule's file
answer = json.load(open(f"{ans_dir}/batch_{os.environ.get('ANSWER', opt)}.json"))["exponents"]
extra, rates, _ = tfm_batch.OPTS[opt]
SET = dict((k, float(v)) for k, v in (kv.split("=") for kv in os.environ.get("BASE", "").split(",") if kv))
extra = {e: SET.get(e, v) for e, v in extra.items()}
tfm_batch.BATCH["B"] = B

POOL = int(os.environ.get("POOL", 0))      # train on a fixed pool of this many sequences, drawn with replacement

def tokens(split, count, seed, batch, pool=0):
    d = np.memmap(os.path.join(tfm.DATA, split + ".bin"), dtype=np.uint8, mode="r")
    rng = np.random.default_rng(seed)
    if pool:        # the same pool at every batch size and seed: several epochs over a small training set
        idx = np.random.default_rng(999).integers(0, len(d) - S - 2, pool)[rng.integers(0, pool, count)]
    else:
        idx = rng.integers(0, len(d) - S - 2, count)
    return np.minimum(d[idx[:, None] + np.arange(S + 1)[None]].astype(np.int32), tfm.V - 1).reshape(-1, batch, S + 1)

# the same sequences at every B
train = jnp.asarray(np.stack([tokens("train", T * B, 100 + s, B, POOL) for s in range(SEEDS)]))
evalx = jnp.asarray(tokens("val", EVAL_BATCHES * EVAL_B, 7, EVAL_B))

def hyper(rule):
    """Per-parameter learning-rate multipliers, the other per-parameter hyperparameters and the shared rates."""
    sc = (lambda key: (B / B0) ** -answer.get(key, 0.0)) if rule == "autop" else (lambda key: 1.0)
    keys = list(tfm.init(N, np.random.default_rng(0), S))
    hp = {"lr": {k: np.float32(sc(f"hp:lr/{k}")) for k in keys}}
    for e, v in extra.items():
        hp[e] = {k: np.float32(v * sc(f"hp:{e}/{k}")) for k in keys}
    for q, v in rates.items():
        hp[q] = float(min(1.0, SET.get(q, RATE_MULT * v) * sc(f"hp:{q}")))
    return hp, keys

def loss_fn(p, x):
    return tfm.ce(tfm.forward(p, x[:, :-1]), x[:, 1:])

def make_run(hp0, keys):
    def run(p, x, seed):
        if CONFIGS:       # x: the learning rate and a multiplier on each other hyperparameter at the base batch size
            hp = {"lr": {k: x[0] * v for k, v in hp0["lr"].items()}}
            for i, e in enumerate(extra):
                hp[e] = {k: x[1 + i] * v for k, v in hp0[e].items()}
            for i, q in enumerate(rates):
                hp[q] = jnp.minimum(x[1 + len(extra) + i] * hp0[q], 1.0)
            return train_run(p, hp, seed)
        lr0 = x if HYPER == "lr" else 2.0 ** BASE_LR
        hp = dict(hp0, lr={k: lr0 * v for k, v in hp0["lr"].items()})
        if HYPER in extra:
            hp[HYPER] = {k: x * v for k, v in hp0[HYPER].items()}
        elif HYPER in rates:
            hp[HYPER] = jnp.minimum(x * hp0[HYPER], 1.0)
        return train_run(p, hp, seed)

    def train_run(p, hp, seed):
        tx = tfm_batch.make_tx(opt, hp, keys)
        def step(carry, t):
            p, st = carry
            l, g = jax.value_and_grad(loss_fn)(p, train[seed, t])
            u, st = tx.update(g, st, p)
            return (optax.apply_updates(p, u), st), l
        (p, st), ls = jax.lax.scan(step, (p, tx.init(p)), jnp.arange(T))
        pe = tfm_batch.eval_params(opt, p, st)
        return jnp.mean(jax.lax.map(lambda x: loss_fn(pe, x), evalx)), jnp.mean(ls[-T // 10:])
    return jax.jit(jax.vmap(run))

chunk = int(os.environ.get("CHUNK", 22 if B <= 64 else 11 if B <= 128 else 6 if B <= 256 else 3))
rows, t0 = [], time.time()
if CONFIGS:       # the same random configurations at every batch size: log2 of the learning rate uniform in lo..hi, the
    cfg_rng = np.random.default_rng(2024)             # other hyperparameters a random multiple of their base values
    names = ["lr"] + list(extra) + list(rates)
    log2 = np.stack([cfg_rng.uniform(lo, hi, CONFIGS)] + [cfg_rng.uniform(-SPAN.get(q, 2.0), SPAN.get(q, 2.0), CONFIGS)
                                                           for q in names[1:]], 1)
    for rule in ("sp", "autop"):
        hp0, keys = hyper(rule)
        combos = [(c, s) for c in range(CONFIGS) for s in range(SEEDS)]
        inits = {s: tfm.init(N, np.random.default_rng(s), S) for s in range(SEEDS)}
        run, res = make_run(hp0, keys), {}
        for i in range(0, len(combos), chunk):
            cs = combos[i:i + chunk]
            p = {k: jnp.stack([jnp.asarray(inits[s][k]) for _, s in cs]) for k in keys}
            ev, _ = run(p, jnp.asarray(2.0 ** np.stack([log2[c] for c, _ in cs]), jnp.float32),
                        jnp.asarray([s for _, s in cs]))
            for (c, s), a in zip(cs, np.asarray(ev)):
                res[(c, s)] = float(a) if np.isfinite(a) else None
        rows += [{"D": B, "autop": rule == "autop", "config": c, "log2": [float(v) for v in log2[c]],
                  "loss": [res[(c, s)] for s in range(SEEDS)]} for c in range(CONFIGS)]
        print(f"{opt} B {B} {rule}: {CONFIGS} configurations ({time.time() - t0:.0f}s)", flush=True)
    json.dump({"opt": opt, "D": B, "budget": BUDGET, "seeds": SEEDS, "anchor": B0, "rate_mult": RATE_MULT,
               "names": names, "rows": rows}, open(out, "w"))
    print("DONE", flush=True)
    sys.exit()
for rule in ("sp", "autop"):
    hp0, keys = hyper(rule)
    combos = [(e, s) for e in LOG2_LRS for s in range(SEEDS)]
    inits = {s: tfm.init(N, np.random.default_rng(s), S) for s in range(SEEDS)}
    run = make_run(hp0, keys)
    res = {}
    for i in range(0, len(combos), chunk):
        cs = combos[i:i + chunk]
        p = {k: jnp.stack([jnp.asarray(inits[s][k]) for _, s in cs]) for k in keys}
        ev, tr = run(p, jnp.asarray([2.0 ** e for e, _ in cs], jnp.float32), jnp.asarray([s for _, s in cs]))
        for (e, s), a, b in zip(cs, np.asarray(ev), np.asarray(tr)):
            res[(e, s)] = (float(a) if np.isfinite(a) else None, float(b) if np.isfinite(b) else None)
    for e in LOG2_LRS:
        if HYPER in rates and 2.0 ** e * hp0[HYPER] > 1.0:
            continue
        rows.append({"D": B, "autop": rule == "autop", "log2lr": e, "loss": [res[(e, s)][0] for s in range(SEEDS)],
                     "train": [res[(e, s)][1] for s in range(SEEDS)],
                     **({"value": 2.0 ** e * hp0[HYPER]} if HYPER in rates else {})})
        print(f"{opt} B {B} {rule:6s} lr 2^{e:+d} eval {rows[-1]['loss']} ({time.time() - t0:.0f}s)", flush=True)
    print(rule, "rates", {q: hp0[q] for q in rates}, flush=True)
json.dump({"opt": opt, "D": B, "budget": BUDGET, "steps": T, "seeds": SEEDS, "N": N, "S": S, "anchor": B0,
           "rate_mult": RATE_MULT, "hyper": HYPER, "base_lr": BASE_LR, "rows": rows}, open(out, "w"))
print("DONE", flush=True)
