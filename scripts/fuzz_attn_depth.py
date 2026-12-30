"""Fuzz AutoP with small transformers scaled in the depth: PYTHONPATH=. python scripts/fuzz_attn_depth.py INDEX.
Each index picks the attention (softmax, linear, or from index 96 on linear with a normalized output), whether queries
and keys are normalized, the MLP (ReLU, GELU, SwiGLU), the normalization (pre-RMS, pre-LayerNorm), whether the branches
carry a multiplier, and the optimizer (Adam, SGD). A program must solve uniquely with every requirement met, or be
refused by name, and a program that solves must return its hand answer, CompleteP (Dey et al. 2025): a branch multiplier
L^-1 with every matrix initialized at L^0 and the hidden learning rates at Adam's L^0 or SGD's L^1, or without a
multiplier, the branch's last matrix (Wo, W2) carrying it, initialized at L^-1 with its learning rate at L^-1, and
Adam's epsilon at each gradient's scale."""
import itertools, sys, time, traceback
import jax
import jax.numpy as jnp
import numpy as np
from autop import autop
from autop.cases import mlp

ATTN = ("softmax", "linear")
QKNORM = (False, True)
MLPS = ("relu", "gelu", "swiglu")
NORMS = ("pre-rms", "pre-ln")
MULT = (False, True)
OPTS = ("adam", "sgd")
GRID = list(itertools.product(ATTN, QKNORM, MLPS, NORMS, MULT, OPTS))
# linear attention with a normalized output (GLA, RetNet, Mamba-2, Gated DeltaNet), after the first 96
GRID += list(itertools.product(("linear-onorm",), QKNORM, MLPS, NORMS, MULT, OPTS))


def rms(h):
    return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)


def ln(h):
    mu = jnp.mean(h, -1, keepdims=True)
    return (h - mu) / jnp.sqrt(jnp.mean((h - mu) ** 2, -1, keepdims=True) + 1e-5)


def make(combo):
    attn, qkn, mlpk, nk, mult, opt = combo
    pre = rms if nk == "pre-rms" else ln

    def program_at(sizes):
        L, n, S, B, V, H = sizes["depth"], 8, 4, 2, 8, 2
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, n), "Wq": g(L, n, n), "Wk": g(L, n, n), "Wv": g(L, n, n), "Wo": g(L, n, n),
                  "W1": g(L, 2 * n, n), "W2": g(L, n, 2 * n), "Wout": g(V, n)}
        if mlpk == "swiglu":
            params["W3"] = g(L, 2 * n, n)
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = mlp.opt_hp(params, opt)
        if mult:
            hp["gamma"] = np.float32(1.0)

        def fn(params, data, hp):
            def heads(x):
                return x.reshape(B, S, H, n // H).transpose(0, 2, 1, 3)

            def block(h, w):
                c = hp["gamma"] if mult else 1.0
                u = pre(h)
                q, k, v = heads(u @ w["Wq"].T), heads(u @ w["Wk"].T), heads(u @ w["Wv"].T)
                if qkn:
                    q, k = rms(q), rms(k)
                if attn == "softmax":
                    logits = jnp.einsum("bhsd,bhtd->bhst", q, k) / (n // H)
                    mask = jnp.arange(S)[:, None] >= jnp.arange(S)[None, :]
                    o = jnp.einsum("bhst,bhtd->bhsd", jax.nn.softmax(jnp.where(mask, logits, -1e9), -1), v)
                else:
                    kv = jnp.cumsum(jnp.einsum("bhsd,bhse->bhsde", k, v), axis=2)
                    o = jnp.einsum("bhsd,bhsde->bhse", q, kv) / (n // H)
                    if attn == "linear-onorm":
                        o = rms(o)
                h = h + c * o.transpose(0, 2, 1, 3).reshape(B, S, n) @ w["Wo"].T
                u = pre(h)
                if mlpk == "swiglu":
                    z = (jax.nn.silu(u @ w["W1"].T) * (u @ w["W3"].T)) @ w["W2"].T
                else:
                    z = (jax.nn.relu if mlpk == "relu" else jax.nn.gelu)(u @ w["W1"].T) @ w["W2"].T
                return h + c * z, None

            def loss(p):
                h = p["emb"][data["tok"]]
                ws = {k: p[k] for k in ("Wq", "Wk", "Wv", "Wo", "W1", "W2", "W3") if k in p}
                h, _ = jax.lax.scan(block, h, ws)
                logp = jax.nn.log_softmax(rms(h) @ p["Wout"].T, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))
            return loss(mlp.train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


def expected(combo):
    """CompleteP: exponents in L for every parameter's initialization, learning rate and (Adam) epsilon."""
    attn, qkn, mlpk, nk, mult, opt = combo
    inner = ["Wq", "Wk", "Wv", "W1"] + (["W3"] if mlpk == "swiglu" else [])
    lr_inner = {"adam": 0.0, "sgd": 1.0}[opt]       # Adam L^(a-1), SGD L^(2a-1), a = 1
    e = {}
    for p in ("emb", "Wout"):
        e.update({f"init:{p}": 0.0, f"hp:lr/{p}": 0.0})
    for p in inner:
        e.update({f"init:{p}": 0.0, f"hp:lr/{p}": lr_inner})
    for p in ("Wo", "W2"):                          # the branch's last matrix carries L^-1 without a multiplier
        e.update({f"init:{p}": 0.0 if mult else -1.0, f"hp:lr/{p}": lr_inner if mult else -1.0})
    if mult:
        e["hp:gamma"] = -1.0
    if opt == "adam":
        # Adam's epsilon at the gradient's scale: Adam's learning rate exponent minus SGD's
        sgd = expected(combo[:5] + ("sgd",))
        e.update({"hp:eps/" + k[len("hp:lr/"):]: v - sgd[k] for k, v in e.items() if k.startswith("hp:lr/")})
    return e


if __name__ == "__main__":
    i = int(sys.argv[1])
    combo = GRID[i % len(GRID)]
    tag = "-".join(str(c) for c in combo)
    t0 = time.time()
    try:
        res = autop(make(combo), {"depth": 4}, "depth")
        wide = {k: (round(a, 3), round(b, 3)) for k, (a, b) in res.intervals.items() if b - a > 1e-6}
        key = {k: round(v, 3) for k,
               v in res.exponents.items() if k in ("hp:gamma", "init:Wo", "init:W2", "hp:lr/Wo", "hp:lr/W1")}
        grid = all(abs(v * 12 - round(v * 12)) < 1e-3 for v in res.exponents.values())
        want = expected(combo)
        off = {k: (round(res.exponents.get(k, float("nan")), 3), v) for k, v in want.items()
               if k in res.exponents and abs(res.exponents[k] - v) > 1e-6}
        off.update({k: (round(v, 3), None) for k, v in res.exponents.items() if k not in want})
        verdict = "OK" if res.meets and not wide and grid and not off else "FINDING"
        print(f"RESULT {i} {tag}: {verdict}{'' if grid else ' offgrid'} meets={res.meets} answers={len(res.answers)} "
              f"intervals={wide} {key} "
              f"{'off_expected=' + str(off) if res.meets and off else ''}"
              f"{res.violations[:2] if not res.meets else ''} ({time.time() - t0:.0f}s)", flush=True)
    except NotImplementedError as e:
        print(f"RESULT {i} {tag}: REFUSED {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:
        traceback.print_exc()
        print(f"RESULT {i} {tag}: CRASH {type(e).__name__}: {str(e)[:160]} ({time.time() - t0:.0f}s)", flush=True)
