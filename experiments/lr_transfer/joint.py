"""Width, depth and batch size of a transformer scaled together: one program with three sizes, AutoP solved once per
size, and the three rules applied at once.

    python joint.py solve OUTDIR [width depth batch]      AutoP's answer for each size -> OUTDIR/joint_SIZE.json
    python joint.py train RUNG OUTDIR OUT.json [budget] [seeds] [lo:hi of log2 lr]
                                                          a learning-rate sweep at rung RUNG of LADDER on a GPU

The model is the pre-LN transformer of models.py with a multiplier gamma on its residual branches, trained with
optax's Adam on fresh batches at a fixed budget of sequences, with a learning rate that decays linearly to zero. Its
hyperparameters are a learning rate and an epsilon per parameter, the moment rates 1 - beta shared by all parameters,
and gamma. "sp" is the program as written at every rung: the standard initialization, and every hyperparameter at
its value at the first rung. "autop" scales each initialization and hyperparameter from the first rung by the product
of the three rules. The batch size is solved with b = 1 / B (base B = 8, T = 4, scaled B = 4, T = 8). Environment:
CHUNK (runs per vmap call).
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../transformer_optimizers"))
import numpy as np
import jax, jax.numpy as jnp
import optax
import tfm
import models

EXP = models.EXPS["depth"]
LADDER = [(64, 2, 2), (128, 4, 4), (256, 8, 8), (512, 16, 16)]        # width, depth, batch size
RATES = {"r1": 0.1, "r2": 0.001}                 # optax's defaults, reached at the last rung's batch size
SOLVES = {   # size: (base sizes, symbol, the sizes of the second trace)
    "width": ({"width": 16, "depth": 2, "B": 2, "T": 4}, "width", None),
    "depth": ({"width": 16, "depth": 2, "B": 2, "T": 4}, "depth", None),
    "batch": ({"width": 16, "depth": 2, "B": 8, "T": 4}, "b", {"width": 16, "depth": 2, "B": 4, "T": 8}),
}


def cfg_of(n, L, S, H):
    return {"n": n, "H": H, "dh": n // H, "ff": 4 * n, "L": L, "S": S}


def make_tx(hp, keys, decay_steps=None):
    lr = (lambda k: hp["lr"][k]) if decay_steps is None else \
        (lambda k: optax.linear_schedule(hp["lr"][k], 0.0, decay_steps))
    return optax.multi_transform({k: optax.adam(lr(k), b1=1.0 - hp["r1"], b2=1.0 - hp["r2"], eps=hp["eps"][k])
                                  for k in keys}, {k: k for k in keys})


def make_hp(params, lr, rates):
    return {"lr": {k: np.float32(lr) for k in params}, "eps": {k: np.float32(1e-8) for k in params},
            "r1": np.float32(rates["r1"]), "r2": np.float32(rates["r2"]), "gamma": np.float32(1.0)}


def program_at(sizes):
    """T steps of Adam on fresh batches of B sequences for the transformer of the given width and depth, and the loss
    on a held-out batch."""
    cfg = cfg_of(sizes["width"], sizes["depth"], 4, 2)
    params = EXP.init(cfg, np.random.default_rng(0))
    data = {"tok": np.random.default_rng(1).integers(0, tfm.V, (sizes["T"], sizes["B"], cfg["S"] + 1)).astype(np.int32),
            "eval": np.random.default_rng(2).integers(0, tfm.V, (2, cfg["S"] + 1)).astype(np.int32)}
    hp = make_hp(params, 1e-3, {"r1": 0.05, "r2": 0.05})

    def fn(params, data, hp):
        tx = make_tx(hp, list(params))
        loss = lambda p, x: EXP.loss(p, x, cfg, {"gamma": hp["gamma"]})

        def step(carry, x):
            p, st = carry
            u, st = tx.update(jax.grad(loss)(p, x), st, p)
            return (optax.apply_updates(p, u), st), None
        (p, _), _ = jax.lax.scan(step, (params, tx.init(params)), data["tok"])
        return loss(p, data["eval"])
    return fn, (params, data, hp)


def solve(outdir, names):
    from autop import autop
    for name in names:
        base, symbol, scaled = SOLVES[name]
        t = time.time()
        res = autop(program_at, base=base, symbol=symbol, scaled=scaled, log=lambda m: print(m, flush=True))
        json.dump({"size": name, "meets": bool(res.meets), "seconds": time.time() - t,
                   "exponents": {k: float(v) for k, v in res.exponents.items()},
                   "written": {k: float(v) for k, v in res.written.items()},
                   "intervals": {k: [float(x) for x in v] for k, v in res.intervals.items()}},
                  open(os.path.join(outdir, f"joint_{name}.json"), "w"), indent=1)
        print(name, "meets" if res.meets else "meets no exponents", f"({time.time() - t:.0f} s)", flush=True)
        for k, v in sorted(res.exponents.items()):
            if abs(v - res.written.get(k, 0.0)) > 1e-9:
                print(f"  {k:24s} {v:+.3f}  written {res.written.get(k, 0.0):+.3f}", flush=True)


def train(rung, ans_dir, out, budget=64000, seeds=2, lo=-12, hi=-4):
    (n, L, B), (n0, L0, B0) = LADDER[rung], LADDER[0]
    ratios = {"width": n / n0, "depth": L / L0, "batch": B0 / B}         # the batch symbol is b = 1 / B
    mult = {}
    for name, ratio in ratios.items():
        a = json.load(open(os.path.join(ans_dir, f"joint_{name}.json")))
        for k, e in a["exponents"].items():
            mult[k] = mult.get(k, 1.0) * ratio ** (e - a["written"].get(k, 0.0))
    cfg, steps = cfg_of(n, L, 64, 4), budget // B
    rates0 = {q: v * B0 / LADDER[-1][2] for q, v in RATES.items()}
    fetch, evalb = models.text_data(cfg["S"], B=B)(cfg, steps, seeds)
    log2_lrs = list(range(lo, hi + 1))

    def setup(rule, seed):
        params = EXP.init(cfg, np.random.default_rng(seed))
        hp = make_hp(params, 1.0, rates0)
        if rule == "autop":
            params = {k: (v * mult.get(f"init:{k}", 1.0)).astype(np.float32) for k, v in params.items()}
            for name in ("lr", "eps"):
                hp[name] = {k: np.float32(v * mult.get(f"hp:{name}/{k}", 1.0)) for k, v in hp[name].items()}
            for q in ("r1", "r2"):
                hp[q] = np.float32(min(1.0, hp[q] * mult.get(f"hp:{q}", 1.0)))
            hp["gamma"] = np.float32(hp["gamma"] * mult.get("hp:gamma", 1.0))
        return params, hp

    def make_run(hp0, keys):
        def run(p, lr0, seed):
            hp = {**hp0, "lr": {k: lr0 * v for k, v in hp0["lr"].items()}}
            tx = make_tx(hp, keys, decay_steps=steps)
            loss = lambda p, x: EXP.loss(p, x, cfg, {"gamma": hp["gamma"]})

            def step(carry, t):
                p, st = carry
                l, g = jax.value_and_grad(loss)(p, fetch(seed, t))
                u, st = tx.update(g, st, p)
                return (optax.apply_updates(p, u), st), l
            (p, _), _ = jax.lax.scan(step, (p, tx.init(p)), jnp.arange(steps))
            return jnp.mean(jax.lax.map(lambda b: loss(p, b), evalb))
        return jax.jit(jax.vmap(run))

    chunk = int(os.environ.get("CHUNK", {64: 18, 128: 18, 256: 9}.get(n, 4)))
    rows, t0 = [], time.time()
    for rule in ("sp", "autop"):
        combos = [(e, s) for e in log2_lrs for s in range(seeds)]
        inits = {s: setup(rule, s) for s in range(seeds)}
        run = make_run(inits[0][1], list(inits[0][0]))
        res = {}
        for i in range(0, len(combos), chunk):
            cs = combos[i:i + chunk]
            p = {k: jnp.stack([jnp.asarray(inits[s][0][k]) for _, s in cs]) for k in inits[0][0]}
            ev = run(p, jnp.asarray([2.0 ** e for e, _ in cs], jnp.float32), jnp.asarray([s for _, s in cs]))
            for (e, s), a in zip(cs, np.asarray(ev)):
                res[(e, s)] = float(a) if np.isfinite(a) else None
        for e in log2_lrs:
            rows.append({"D": n, "autop": rule == "autop", "log2lr": e, "loss": [res[(e, s)] for s in range(seeds)]})
            print(f"joint D {n} L {L} B {B} {rule:6s} lr 2^{e:+d} loss {rows[-1]['loss']} ({time.time() - t0:.0f}s)",
                  flush=True)
    json.dump({"D": n, "L": L, "B": B, "budget": budget, "steps": steps, "seeds": seeds, "rates0": rates0,
               "rows": rows}, open(out, "w"))
    print("DONE", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "solve":
        solve(sys.argv[2], sys.argv[3:] or list(SOLVES))
    else:
        a = sys.argv
        lo, hi = (int(x) for x in a[7].split(":")) if len(a) > 7 else (-12, -4)
        train(int(a[2]), a[3], a[4], int(a[5]) if len(a) > 5 else 64000, int(a[6]) if len(a) > 6 else 2, lo, hi)
