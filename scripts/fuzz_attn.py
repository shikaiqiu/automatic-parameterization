"""Fuzz AutoP with small transformer blocks scaled in the width: PYTHONPATH=. python scripts/fuzz_attn.py INDEX.
Each index picks an attention (softmax with a 1/d multiplier, linear, linear with a normalized
output (indices 360 on), or none), whether queries and keys
are normalized, the MLP (ReLU, GELU, SwiGLU), the normalization (pre-RMS, pre-LayerNorm, post-RMS, none),
whether the branches carry a multiplier, and the optimizer. Heads are fixed, so the head dimension grows
with the width. A program must solve uniquely with every requirement met, or be refused by name; anything
else (a crash, meets=False, a free interval) is a finding. A program that solves must also return its
hand answer, muP of its optimizer's class (TP5's Table 3 for SGD and Adam, the spectral condition's
learning rates for Muon), with the attention's 1/d written in the program and a branch multiplier at
n^0. In linear attention without an output norm, which only Muon trains off its saddle, the attention's
output starts n^-1/2 below its trained scale, and the gauge (read at initialization) holds Wo's output
at order one there: Wo comes out n^1/2 larger in its initialization and learning rate, and the
attention multiplier n^-1/2 smaller, the same network as muP's along their exact symmetry."""
import itertools, sys, time, traceback
import jax
import jax.numpy as jnp
import numpy as np
from autop import autop
from autop.cases import mlp

ATTN = ("softmax", "linear", "none")
QKNORM = (False, True)
MLPS = ("relu", "gelu", "swiglu")
NORMS = ("pre-rms", "pre-ln", "post-rms", "none")
MULT = (False, True)
OPTS = ("adam", "sgd", "muon")
GRID = [c for c in itertools.product(ATTN, QKNORM, MLPS, NORMS, MULT, OPTS) if not (c[0] == "none" and c[1])]
# linear attention with a normalization of its output (as GLA, RetNet, Mamba-2 and Gated DeltaNet have), after
# the first 360 so their indices stay: without it the block starts on a saddle (docs/GUIDE.md, Validation)
GRID += list(itertools.product(("linear-onorm",), QKNORM, MLPS, NORMS, MULT, OPTS))


def rms(h):
    return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)


def ln(h):
    mu = jnp.mean(h, -1, keepdims=True)
    return (h - mu) / jnp.sqrt(jnp.mean((h - mu) ** 2, -1, keepdims=True) + 1e-5)


def make(combo):
    attn, qkn, mlpk, nk, mult, opt = combo
    pre = {"pre-rms": rms, "pre-ln": ln}.get(nk, lambda h: h)

    def program_at(sizes):
        n, S, B, V, H = sizes["width"], 4, 2, 8, 2
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, n), "Wq": g(n, n), "Wk": g(n, n), "Wv": g(n, n), "Wo": g(n, n),
                  "W1": g(2 * n, n), "W2": g(n, 2 * n), "Wout": g(V, n)}
        if mlpk == "swiglu":
            params["W3"] = g(2 * n, n)
        if attn == "none":
            for k in ("Wq", "Wk", "Wv", "Wo"):
                del params[k]
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = mlp.opt_hp(params, opt)
        hp["attn_mult"] = np.float32(1.0)
        if mult:
            hp["gamma"] = np.float32(1.0)

        def fn(params, data, hp):
            def heads(x):
                return x.reshape(B, S, H, n // H).transpose(0, 2, 1, 3)

            def attention(p, u):
                q, k, v = heads(u @ p["Wq"].T), heads(u @ p["Wk"].T), heads(u @ p["Wv"].T)
                if qkn:
                    q, k = rms(q), rms(k)
                if attn == "softmax":
                    logits = hp["attn_mult"] * jnp.einsum("bhsd,bhtd->bhst", q, k) / (n // H)
                    mask = jnp.arange(S)[:, None] >= jnp.arange(S)[None, :]
                    o = jnp.einsum("bhst,bhtd->bhsd", jax.nn.softmax(jnp.where(mask, logits, -1e9), -1), v)
                elif attn == "linear":
                    kv = jnp.cumsum(jnp.einsum("bhsd,bhse->bhsde", k, v), axis=2)
                    o = hp["attn_mult"] * jnp.einsum("bhsd,bhsde->bhse", q, kv) / (n // H)
                else:                             # its scale is the norm's: no multiplier
                    kv = jnp.cumsum(jnp.einsum("bhsd,bhse->bhsde", k, v), axis=2)
                    o = rms(jnp.einsum("bhsd,bhsde->bhse", q, kv) / (n // H))
                return o.transpose(0, 2, 1, 3).reshape(B, S, n) @ p["Wo"].T

            def ffn(p, u):
                if mlpk == "swiglu":
                    return (jax.nn.silu(u @ p["W1"].T) * (u @ p["W3"].T)) @ p["W2"].T
                f = jax.nn.relu if mlpk == "relu" else jax.nn.gelu
                return f(u @ p["W1"].T) @ p["W2"].T

            def loss(p):
                h = p["emb"][data["tok"]]
                c = hp["gamma"] if mult else 1.0
                if attn != "none":
                    h = h + c * attention(p, pre(h))
                    if nk == "post-rms":
                        h = rms(h)
                h = h + c * ffn(p, pre(h))
                if nk == "post-rms":
                    h = rms(h)
                out = (rms(h) if nk != "none" else h) @ p["Wout"].T
                logp = jax.nn.log_softmax(out, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))
            return loss(mlp.train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


# muP of each optimizer's class: the embedding (a lookup, fan-in fixed), the hidden matrices (fan-in ~ n)
# and the readout, with Adam's epsilon at its gradient's scale
MUP = {"adam": {"init": (0.0, -0.5, -1.0), "lr": (0.0, -1.0, -1.0), "eps": (-1.0, -1.0, 0.0)},
       "sgd": {"init": (0.0, -0.5, -1.0), "lr": (1.0, 0.0, -1.0)},
       "muon": {"init": (0.0, -0.5, -1.0), "lr": (0.5, 0.0, -0.5)}}


def expected(combo, names):
    """The hand answer for every exponent the program has (names: the reported exponents' keys)."""
    attn, qkn, mlpk, nk, mult, opt = combo
    want = {}
    for k in names:
        kind, _, rest = k.partition(":")
        if kind == "init" or (kind == "hp" and "/" in rest):
            what, p = ("init", rest) if kind == "init" else rest.split("/", 1)
            if what not in MUP[opt]:
                continue
            want[k] = MUP[opt][what][0 if p == "emb" else 2 if p == "Wout" else 1]
    if attn in ("softmax", "linear"):
        want["hp:attn_mult"] = 0.0
    if mult:
        want["hp:gamma"] = 0.0
    if attn == "linear":
        # the gauge holds Wo's output at order one at initialization, where the attention's is n^-1/2
        want["hp:attn_mult"] = -0.5
        for k in ("init:Wo", "hp:lr/Wo"):
            if k in want:
                want[k] += 0.5
    return want


if __name__ == "__main__":
    i = int(sys.argv[1])
    combo = GRID[i % len(GRID)]
    tag = "-".join(str(c) for c in combo)
    t0 = time.time()
    try:
        res = autop(make(combo), {"width": 16}, "width")
        wide = {k: (round(a, 3), round(b, 3)) for k, (a, b) in res.intervals.items() if b - a > 1e-6}
        key = {k: round(v, 3) for k, v in res.exponents.items()
               if k in ("hp:attn_mult", "hp:gamma", "init:Wq", "init:Wout", "hp:lr/Wq", "hp:lr/Wout")}
        grid = all(abs(v * 12 - round(v * 12)) < 1e-3 for v in res.exponents.values())
        want = expected(combo, res.exponents)
        off = {k: (round(res.exponents.get(k, float("nan")), 3), v) for k, v in want.items()
               if abs(res.exponents.get(k, 99.0) - v) > 1e-6}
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
