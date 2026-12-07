"""Learning-rate transfer along one size of a small model. An experiment (models.py) gives a model in plain JAX with
its standard initialization, the size that grows, and a dataset on which growing that size is meaningful.

    python sizes.py solve EXP OPT                     AutoP's answer over the size  -> answers/EXP_OPT.json
    python sizes.py train EXP SIZE OPT OUT.json [steps] [seeds] [lo:hi of log2 lr]
                                                      a learning-rate sweep on a GPU with every hyperparameter fixed
                                                      ("sp") and with AutoP's answer applied from the smallest size

Environment: ANSWERS (the directory of the answers, ./answers), and to sweep one of the experiment's scalar
multipliers instead of the learning rate (a branch multiplier gamma, a recurrence's update rate m), HYPER (its name)
and BASE_LR (log2 of the learning rate at the smallest size): lo:hi is then the range of log2 of the multiplier on
that scalar, which "sp" keeps at the same value at every size and "autop" scales by its exponent.
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../transformer_optimizers"))
import numpy as np
import jax, jax.numpy as jnp
import optax
import tfm

HYPER, BASE_LR = os.environ.get("HYPER", "lr"), float(os.environ.get("BASE_LR", 0.0))
ANSWERS = os.environ.get("ANSWERS", os.path.join(HERE, "answers"))


def program_at_for(exp, opt="adam", steps=4):
    """The training program AutoP reads: the model at the solve configuration, a few optimizer steps, the loss."""
    def program_at(sizes):
        cfg = exp.cfg_at(exp.solve_cfg, sizes[exp.axis])
        params = exp.init(cfg, np.random.default_rng(0))
        data = exp.toy(cfg, np.random.default_rng(1))
        hp = tfm.make_hp(opt, params)
        hp.update({k: np.float32(v) for k, v in exp.scalars.items()})

        def fn(params, data, hp):
            tx = tfm.make_tx(opt, {k: v for k, v in hp.items() if k not in exp.scalars}, params)

            def loss(p):
                return exp.loss(p, data, cfg, {k: hp[k] for k in exp.scalars})

            def step(carry, _):
                p, st = carry
                u, st = tx.update(jax.grad(loss)(p), st, p)
                return (optax.apply_updates(p, u), st), None
            (p, st), _ = jax.lax.scan(step, (params, tx.init(params)), jnp.arange(steps))
            return loss(tfm.eval_params(opt, p, st))
        return fn, (params, data, hp)
    return program_at


def solve(exp, opt):
    from autop import autop
    t = time.time()
    res = autop(program_at_for(exp, opt), base={exp.axis: exp.solve_base}, symbol=exp.axis,
                log=lambda m: print(m, flush=True))
    out = {"exp": exp.name, "opt": opt, "meets": bool(res.meets), "seconds": time.time() - t,
           "exponents": {k: float(v) for k, v in res.exponents.items()},
           "intervals": {k: [float(x) for x in v] for k, v in res.intervals.items()},
           "violations": [[str(a), str(b)] for a, b in res.violations]}
    os.makedirs(os.path.join(HERE, "answers"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "answers", f"{exp.name}_{opt}.json"), "w"), indent=1)
    print(exp.name, opt, "meets" if res.meets else "meets no exponents", f"({time.time() - t:.0f} s)", flush=True)
    for k, v in sorted(res.exponents.items()):
        if abs(v) > 1e-9 and not k.startswith("hp:eps"):
            print(f"  {k:24s} {v:+.3f}  {res.intervals.get(k)}")
    for a, b in res.violations[:6]:
        print("  short:", a, b)


def train(exp, size, opt, out, steps=1000, seeds=2, lo=-13, hi=-3):
    log2_lrs = list(range(lo, hi + 1))
    answer = json.load(open(os.path.join(ANSWERS, f"{exp.name}_{opt}.json")))["exponents"]
    size0 = exp.sizes[0]
    cfg, cfg0, r = exp.cfg_at(exp.train_cfg, size), exp.cfg_at(exp.train_cfg, size0), size / size0
    extra, _ = tfm.OPTS[opt]
    fetch, evalb = exp.data(cfg, steps, seeds)

    def setup(rule, seed):
        params = exp.init(cfg, np.random.default_rng(seed))
        if rule == "autop":
            for k, v in params.items():
                e = answer.get(f"init:{k}")
                if e is not None:
                    s, s0 = exp.std(k, cfg), exp.std(k, cfg0)
                    params[k] = (v * r ** e if s is None else (v / s) * s0 * r ** e).astype(np.float32)
        hp = tfm.make_hp(opt, params, lr=1.0)
        for name in hp:
            for k in hp[name]:
                e = answer.get(f"hp:{name}/{k}", 0.0) if rule == "autop" else 0.0
                hp[name][k] = np.float32((1.0 if name == "lr" else extra[name]) * r ** e)
        sc = {k: np.float32(v * (r ** answer.get(f"hp:{k}", 0.0) if rule == "autop" else 1.0)) for k,
              v in exp.scalars.items()}
        return params, hp, sc

    def make_run(hp0, sc0, keys):
        def run(p, x, seed):
            lr0 = x if HYPER == "lr" else 2.0 ** BASE_LR
            sc = sc0 if HYPER == "lr" else {**sc0, HYPER: x * sc0[HYPER]}
            hp = {name: ({k: lr0 * v for k, v in d.items()} if name == "lr" else d) for name, d in hp0.items()}
            tx = tfm.make_tx(opt, hp, keys, decay_steps=steps)
            def step(carry, t):
                p, st = carry
                l, g = jax.value_and_grad(exp.loss)(p, fetch(seed, t), cfg, sc)
                u, st = tx.update(g, st, p)
                return (optax.apply_updates(p, u), st), l
            (p, st), _ = jax.lax.scan(step, (p, tx.init(p)), jnp.arange(steps))
            pe = tfm.eval_params(opt, p, st)
            ls = jax.lax.map(lambda b: jnp.stack([exp.loss(pe, b, cfg, sc), exp.error(pe, b, cfg, sc)]), evalb)
            return jnp.mean(ls[:, 0]), jnp.mean(ls[:, 1])
        return jax.jit(jax.vmap(run))

    chunk = int(os.environ.get("CHUNK", exp.chunk(cfg)))
    rows, t0 = [], time.time()
    for rule in ("sp", "autop"):
        combos = [(e, s) for e in log2_lrs for s in range(seeds)]
        inits = {s: setup(rule, s) for s in range(seeds)}
        run = make_run(inits[0][1], inits[0][2], list(inits[0][0]))
        res = {}
        for i in range(0, len(combos), chunk):
            cs = combos[i:i + chunk]
            p = {k: jnp.stack([jnp.asarray(inits[s][0][k]) for _, s in cs]) for k in inits[0][0]}
            ev, er = run(p, jnp.asarray([2.0 ** e for e, _ in cs], jnp.float32), jnp.asarray([s for _, s in cs]))
            for (e, s), a, b in zip(cs, np.asarray(ev), np.asarray(er)):
                res[(e, s)] = (float(a) if np.isfinite(a) else None, float(b) if np.isfinite(b) else None)
        for e in log2_lrs:
            rows.append({"D": size, "autop": rule == "autop", "log2lr": e,
                         "loss": [res[(e, s)][0] for s in range(seeds)],
                         "error": [res[(e, s)][1] for s in range(seeds)]})
            print(f"{exp.name} {size} {opt} {rule:6s} lr 2^{e:+d} loss {rows[-1]['loss']} err {rows[-1]['error']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    json.dump({"exp": exp.name, "size": size, "opt": opt, "steps": steps, "seeds": seeds, "hyper": HYPER,
               "base_lr": BASE_LR, "rows": rows}, open(out, "w"))
    print("DONE", flush=True)


if __name__ == "__main__":
    import models
    cmd, exp = sys.argv[1], models.EXPS[sys.argv[2]]
    if cmd == "solve":
        solve(exp, sys.argv[3])
    else:
        a = sys.argv
        lo, hi = (int(x) for x in a[8].split(":")) if len(a) > 8 else (-13, -3)
        train(exp, int(a[3]), a[4], a[5], int(a[6]) if len(a) > 6 else 1000, int(a[7]) if len(a) > 7 else 2, lo, hi)
