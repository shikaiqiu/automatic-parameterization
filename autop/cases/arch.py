"""Architecture coverage: structured hidden layers, soft MoE, a conv net, and context-length
scaling (linear attention, MLP-Mixer). Plain JAX training programs."""
import jax
import jax.numpy as jnp
import numpy as np

from . import mlp
from .mlp import opt_hp, opt_update, train


def _train(loss, params, hp, opt, aux=False):
    return loss(train(loss, params, opt, hp, aux=aux))


def structured(kind="monarch", opt="adam", d_in=8, B=4):
    """3-layer MLP whose hidden layer is structured. Size symbol 'm': n = m^2 for monarch (block size
    m), n = m for lowrank (rank n/4)."""

    def program_at(sizes):
        m = sizes["m"]
        n = m * m if kind == "monarch" else m
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, d_in), "wout": g(n)}
        if kind == "monarch":
            params.update({"L": g(m, m, m), "R": g(m, m, m)})
        elif kind == "lowrank":
            params.update({"U": g(n, n // 4), "Vt": g(n // 4, n)})
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = opt_hp(params, opt)

        def hidden(p, x):
            if kind == "monarch":
                X = x.reshape(x.shape[0], m, m)                       # (block k, within j)
                Y = jnp.einsum("kij,bkj->bki", p["L"], X)             # block-diagonal
                Y = jnp.swapaxes(Y, 1, 2)                              # permute blocks
                Z = jnp.einsum("kij,bkj->bki", p["R"], Y)
                return Z.reshape(x.shape[0], n)
            return (x @ p["Vt"].T) @ p["U"].T

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(hidden(p, h))
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)
            return _train(loss, params, hp, opt)

        return fn, (params, data, hp)

    return program_at


def expected_structured(kind, opt="adam"):
    """Each factor behaves like a hidden matrix of its own fan-in (structured muP, Qiu et al. 2024).
    Exponents in m. monarch: n = m^2, factor fan-in m: init m^-1/2, Adam LR m^-1; input layer m^0;
    readout n^-1 = m^-2. lowrank (rank ~ n): both factors hidden-like in n = m. Adam's epsilon like
    the gradient entries: W0 1/n; a monarch block touches only its own block, so its gradient entry is
    one delta times one input, 1/n = m^-2; lowrank factors 1/n; readout Theta(1)."""
    big = kind == "monarch"
    f = ("L", "R") if kind == "monarch" else ("U", "Vt")
    e = {"init:W0": 0.0, "hp:lr/W0": 0.0, "init:wout": -2.0 if big else -1.0, "hp:lr/wout": -2.0 if big else -1.0}
    for k in f:
        e[f"init:{k}"] = -0.5
        e[f"hp:lr/{k}"] = -1.0
    if opt == "adam":
        e.update({"hp:eps/W0": -2.0 if big else -1.0, "hp:eps/wout": 0.0})
        for k in f:
            e[f"hp:eps/{k}"] = -2.0 if big else -1.0
    return e


def moe(opt="adam", E=4, d_in=8, B=4):
    """Soft (dense) mixture of experts as the hidden layer: router logits over E experts,
    expert MLPs stacked along the expert axis."""

    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, d_in), "R": g(E, n), "W1e": g(E, 2 * n, n), "W2e": g(E, n, 2 * n), "wout": g(n)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = opt_hp(params, opt)

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                gate = jax.nn.softmax(h @ p["R"].T, axis=-1)                       # (B, E)
                u = jax.nn.relu(jnp.einsum("bd,efd->bef", h, p["W1e"]))
                y = jnp.einsum("bef,edf->bed", u, p["W2e"])
                h = h + jnp.einsum("be,bed->bd", gate, y)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)
            return _train(loss, params, hp, opt)

        return fn, (params, data, hp)

    return program_at


def moe_topk(opt="adam", E=4, k=2, d_in=8, B=4):
    """Sparse mixture of experts: the router's top k logits (jax.lax.top_k), softmaxed into gates, select k
    of the E expert MLPs (the paper's picodo routing)."""

    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, d_in), "R": g(E, n), "W1e": g(E, 2 * n, n), "W2e": g(E, n, 2 * n), "wout": g(n)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = opt_hp(params, opt)

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                top, idx = jax.lax.top_k(h @ p["R"].T, k)                            # (B, k)
                gate = jax.nn.softmax(top, axis=-1)
                u = jax.nn.relu(jnp.einsum("bd,efd->bef", h, p["W1e"]))
                y = jnp.einsum("bef,edf->bed", u, p["W2e"])                          # (B, E, n)
                sel = jnp.take_along_axis(y, idx[..., None], axis=1)                 # (B, k, n)
                h = h + jnp.einsum("bk,bkd->bd", gate, sel)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)
            return _train(loss, params, hp, opt)

        return fn, (params, data, hp)

    return program_at


def expected_moe(opt="adam"):
    """muP with the experts as hidden layers and the router R (E x n, fixed fan-out) as an output
    layer: init n^-1 and learning rate n^-1 under Adam. Judged at the first step, the router's
    backward signal into the hidden stream is an incoherent n-dim dot product (n^-1/2), which made
    init n^-3/4 look necessary; at the steady state the learned router aligns with the stream like a
    readout does, and n^-1 is the unique answer (n^-3/4 then puts the gate's softmax logits above
    their own scale once trained)."""
    e = {"init:W0": 0.0, "hp:lr/W0": 0.0, "init:wout": -1.0, "hp:lr/wout": -1.0,
         "init:R": -1.0, "hp:lr/R": -1.0}
    for k in ("W1e", "W2e"):
        e[f"init:{k}"] = -0.5
        e[f"hp:lr/{k}"] = -1.0
    if opt == "adam":
        # epsilon like the gradient entries (1/fan-out): W0, W1e, W2e 1/n; router and readout Theta(1)
        e.update({"hp:eps/W0": -1.0, "hp:eps/R": 0.0, "hp:eps/W1e": -1.0, "hp:eps/W2e": -1.0, "hp:eps/wout": 0.0})
    return e


def conv(opt="adam", B=2, HW=6, Cin=3, classes=4):
    """Two 3x3 convs (channels = width), mean pool, linear readout, cross-entropy."""

    def program_at(sizes):
        C = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"K1": g(3, 3, Cin, C), "K2": g(3, 3, C, C), "Wout": g(classes, C)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, HW, HW, Cin)).astype(np.float32),
                "y": drng.integers(0, classes, (B,)).astype(np.int32)}
        hp = opt_hp(params, opt)
        dn = ("NHWC", "HWIO", "NHWC")

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(jax.lax.conv_general_dilated(data["x"], p["K1"], (1, 1), "SAME", dimension_numbers=dn))
                h = jax.nn.relu(jax.lax.conv_general_dilated(h, p["K2"], (1, 1), "SAME", dimension_numbers=dn))
                logits = jnp.mean(h, axis=(1, 2)) @ p["Wout"].T
                logp = jax.nn.log_softmax(logits, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["y"][:, None], axis=-1))
            return _train(loss, params, hp, opt)

        return fn, (params, data, hp)

    return program_at


def expected_conv(opt="adam"):
    """Channels as width: the first conv input-like, the second hidden-like, the readout
    readout-like. Adam's epsilon 1/fan-out: both kernels 1/C, readout Theta(1)."""
    e = {"init:K1": 0.0, "hp:lr/K1": 0.0, "init:K2": -0.5, "hp:lr/K2": -1.0,
         "init:Wout": -1.0, "hp:lr/Wout": -1.0}
    if opt == "adam":
        e.update({"hp:eps/K1": -1.0, "hp:eps/K2": -1.0, "hp:eps/Wout": 0.0})
    return e


def linear_attention(opt="adam", D=8, B=2, V=16):
    """Linear attention over context length S: H_t = sum_{s<=t} alpha k_s v_s^T, o_t = H_t^T q_t."""

    def program_at(sizes):
        S = sizes["ctx"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, D), "Wq": g(D, D), "Wk": g(D, D), "Wv": g(D, D), "Wout": g(V, D)}
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = {**opt_hp(params, opt), "alpha": np.float32(1.0)}

        def fn(params, data, hp):
            def loss(p):
                x = p["emb"][data["tok"]]
                q, k, v = x @ p["Wq"].T, x @ p["Wk"].T, x @ p["Wv"].T
                H = jnp.cumsum(hp["alpha"] * jnp.einsum("bsd,bse->bsde", k, v), axis=1)
                o = jnp.einsum("bsd,bsde->bse", q, H)
                logp = jax.nn.log_softmax((x + o) @ p["Wout"].T, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], axis=-1))
            return _train(loss, params, hp, opt)

        return fn, (params, data, hp)

    return program_at


def expected_linear_attention():
    e = {f"init:{k}": 0.0 for k in ("emb", "Wq", "Wk", "Wv", "Wout")}
    e.update({f"hp:lr/{k}": 0.0 for k in ("emb", "Wq", "Wk", "Wv", "Wout")})
    e["hp:alpha"] = -1.0
    # Adam's epsilon: every matrix has a fixed size, and its gradient (the loss averages over the S
    # positions, each term Theta(1) and of the same sign structure) is Theta(1) in S
    for k in ("emb", "Wq", "Wk", "Wv", "Wout"):
        e[f"hp:eps/{k}"] = 0.0
    return e


def mixer(opt="adam", D=8, B=2, V=16):
    """MLP-Mixer token mixing over context length S: X' = M X with M in R^{S x S}."""

    def program_at(sizes):
        S = sizes["ctx"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, D), "M": g(S, S), "Wc": g(D, D), "Wout": g(V, D)}
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = opt_hp(params, opt)

        def fn(params, data, hp):
            def loss(p):
                x = p["emb"][data["tok"]]
                x = x + jax.nn.relu(jnp.einsum("st,btd->bsd", p["M"], x))
                x = x + jax.nn.relu(x @ p["Wc"].T)
                logp = jax.nn.log_softmax(x @ p["Wout"].T, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], axis=-1))
            return _train(loss, params, hp, opt)

        return fn, (params, data, hp)

    return program_at


def expected_mixer():
    e = {f"init:{k}": 0.0 for k in ("emb", "Wc", "Wout")}
    e.update({f"hp:lr/{k}": 0.0 for k in ("emb", "Wc", "Wout")})
    e["init:M"] = -0.5
    e["hp:lr/M"] = -1.0
    # Adam's epsilon: the token-mixing M's entries see one position's loss (1/S of the mean), so its
    # gradient entries are 1/S (1/fan-out on the sequence axis); the fixed-size matrices Theta(1)
    e.update({"hp:eps/M": -1.0, "hp:eps/emb": 0.0, "hp:eps/Wc": 0.0, "hp:eps/Wout": 0.0})
    return e


def gru(opt="adam", n=16, d_in=4, B=4):
    """A GRU over context length S, written as (1 - z) h + z n with the update gate z = m sigmoid(.)."""

    def program_at(sizes):
        S = sizes["ctx"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"Wxz": g(n, d_in), "Whz": g(n, n), "Wxn": g(n, d_in), "Whn": g(n, n), "wout": g(n)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, S, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = {**opt_hp(params, opt), "m": np.float32(0.5)}

        def fn(params, data, hp):
            def loss(p):
                def step(h, xt):
                    z = hp["m"] * jax.nn.sigmoid(xt @ p["Wxz"].T + h @ p["Whz"].T)
                    cand = jnp.tanh(xt @ p["Wxn"].T + h @ p["Whn"].T)
                    return (1.0 - z) * h + z * cand, None
                h, _ = jax.lax.scan(step, jnp.zeros((B, n)), jnp.swapaxes(data["x"], 0, 1))
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)
            return _train(loss, params, hp, opt)

        return fn, (params, data, hp)

    return program_at


def ssm_every(opt="adam", n=16, d_in=4, B=4, zoh=False):
    """The selective state space model of examples/context.py with a target at every position, as a language model
    reads it: autodiff writes the cotangent carry as decay * (c + dy), the carry and what the step's output adds.
    zoh: the drive discretized as Mamba's zero-order hold, expm1(-dt a) / (-a) B x, an exponential of the decay's own
    input taken beside it (Interp.step_decays)."""

    def program_at(sizes):
        S = sizes["ctx"]
        rng = np.random.default_rng(0)
        params = {"B": rng.standard_normal((n, d_in)).astype(np.float32),
                  "W_dt": rng.standard_normal((n, d_in)).astype(np.float32),
                  "a": np.ones((n,), np.float32),
                  "w_out": rng.standard_normal((n,)).astype(np.float32)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, S, d_in)).astype(np.float32),
                "y": drng.standard_normal((B, S)).astype(np.float32)}
        hp = {**opt_hp(params, opt), "m": np.float32(0.1)}

        def fn(params, data, hp):
            def loss(p):
                dt = hp["m"] * jax.nn.softplus(data["x"] @ p["W_dt"].T)
                decay = jnp.exp(-dt * p["a"])
                u = data["x"] @ p["B"].T
                drive = jnp.expm1(-dt * p["a"]) / (-p["a"]) * u if zoh else dt * u

                def step(h, du):
                    h = du[0] * h + du[1]
                    return h, h
                _, hs = jax.lax.scan(step, jnp.zeros((B, n)), (jnp.swapaxes(decay, 0, 1), jnp.swapaxes(drive, 0, 1)))
                return jnp.mean((jnp.tanh(jnp.swapaxes(hs, 0, 1)) @ p["w_out"] - data["y"]) ** 2)
            return _train(loss, params, hp, opt)

        return fn, (params, data, hp)

    return program_at


def expected_context(params, mult, opt="adam"):
    """Every hyperparameter of a context-length program unchanged, but the multiplier `mult`
    ({name: exponent}): a recurrence's rate ~ S^-1, RoPE's scale ~ S."""
    e = {f"init:{k}": 0.0 for k in params}
    e.update({f"hp:lr/{k}": 0.0 for k in params})
    if opt == "adam":
        e.update({f"hp:eps/{k}": 0.0 for k in params})
    e.update({f"hp:{k}": v for k, v in mult.items()})
    return e


def decay_weights(kind):
    """Weights that decay at rate r over the S positions of a context, written as a scan ('scan'), exp(-r t) ('exp'),
    cumprod(1 - r) ('cumprod') or (1 - r) ** t ('pow'), summing a linear readout of each position, trained with SGD:
    one program in four forms, whose rate goes as 1/S in each."""
    def program_at(sizes):
        S, d = sizes["S"], 8
        rng = np.random.default_rng(0)
        params = {"w": rng.standard_normal(d).astype(np.float32)}
        data = {"x": rng.standard_normal((S, d)).astype(np.float32), "y": np.float32(0.5)}
        hp = {"r": np.float32(0.1), "lr": np.float32(1e-2)}

        def fn(params, data, hp):
            t = jnp.arange(data["x"].shape[0]).astype(jnp.float32)

            def loss(p):
                if kind == "scan":
                    _, wts = jax.lax.scan(lambda c, _: (c - hp["r"] * c,) * 2, jnp.float32(1.0), None,
                                          length=t.shape[0])
                elif kind == "exp":
                    wts = jnp.exp(-hp["r"] * t)
                elif kind == "cumprod":
                    wts = jnp.cumprod(jnp.ones_like(t) - hp["r"])
                else:
                    wts = (1.0 - hp["r"]) ** t
                return (jnp.tanh(jnp.sum(wts * (data["x"] @ p["w"]))) - data["y"]) ** 2

            def sgd(p, _):
                g = jax.grad(loss)(p)
                return {k: p[k] - hp["lr"] * g[k] for k in p}, None
            trained, _ = jax.lax.scan(sgd, params, jnp.arange(4))
            return loss(trained)

        return fn, (params, data, hp)

    return program_at


EXPECTED_DECAY_WEIGHTS = {"init:w": -1.0, "hp:lr": -2.0, "hp:r": -1.0}


def learned_positions(opt="adam", D=16, B=2, V=16):
    """Causal softmax attention over context length S with a learned positional embedding (S x D),
    added to the token embedding: each position's row gets 1/S of the gradient of the mean loss."""

    def program_at(sizes):
        S = sizes["ctx"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, D), "pos": g(S, D), "Wq": g(D, D), "Wk": g(D, D), "Wout": g(V, D)}
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = opt_hp(params, opt)

        def fn(params, data, hp):
            def loss(p):
                x = p["emb"][data["tok"]] + p["pos"][None]
                logits = jnp.einsum("bsd,btd->bst", x @ p["Wq"].T, x @ p["Wk"].T) / D
                mask = jnp.arange(S)[:, None] >= jnp.arange(S)[None, :]
                h = x + jnp.einsum("bst,btd->bsd", jax.nn.softmax(jnp.where(mask, logits, -1e9), -1), x)
                logp = jax.nn.log_softmax(h @ p["Wout"].T, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], axis=-1))
            return _train(loss, params, hp, opt)

        return fn, (params, data, hp)

    return program_at


def matrix_state_depth(opt="adam", n=8, S=4, B=2, V=8):
    """A residual stack over depth whose block runs a gated delta rule over a fixed context of S
    positions: a matrix state S <- S - r S + k (v - k S)^T with r = decay_mult softplus(u wa), read out
    as rms(q S) Wo, with q and k unit vectors (Gated DeltaNet's block, small). The decay acts over the
    context, which depth does not change, so its multiplier stays Theta(1): CompleteP otherwise."""

    def rms(h):
        return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)

    def l2(x):
        return x / jnp.sqrt(jnp.sum(x ** 2, -1, keepdims=True) + 1e-6)

    def program_at(sizes):
        L = sizes["depth"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, n), "Wq": g(L, n, n), "Wk": g(L, n, n), "Wv": g(L, n, n), "Wo": g(L, n, n),
                  "wa": g(L, n), "Wout": g(V, n)}
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = {**opt_hp(params, opt), "decay_mult": np.float32(0.5), "gamma": np.float32(1.0)}

        def fn(params, data, hp):
            def loss(p):
                h = p["emb"][data["tok"]]

                def block(h, w):
                    Wq, Wk, Wv, Wo, wa = w
                    u = rms(h)
                    q, k, v = l2(jax.nn.silu(u @ Wq.T)), l2(jax.nn.silu(u @ Wk.T)), jax.nn.silu(u @ Wv.T)
                    r = hp["decay_mult"] * jax.nn.softplus(u @ wa)

                    def step(Sm, inp):
                        qi, ki, vi, ri = inp
                        pred = jnp.einsum("bd,bde->be", ki, Sm)
                        Sm = Sm - ri[:, None, None] * Sm + jnp.einsum("bd,be->bde", ki, vi - pred)
                        return Sm, jnp.einsum("bd,bde->be", qi, Sm)
                    _, outs = jax.lax.scan(step, jnp.zeros((B, n, n)), (q.transpose(1, 0, 2), k.transpose(1, 0, 2),
                                                                      v.transpose(1, 0, 2), r.T))
                    return h + hp["gamma"] * rms(outs.transpose(1, 0, 2)) @ Wo.T, None

                h, _ = jax.lax.scan(block, h, (p["Wq"], p["Wk"], p["Wv"], p["Wo"], p["wa"]))
                logp = jax.nn.log_softmax(rms(h) @ p["Wout"].T, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))
            return _train(loss, params, hp, opt)

        return fn, (params, data, hp)

    return program_at


def expected_matrix_state_depth():
    """CompleteP for the blocks (branch multiplier 1/L, Adam's epsilon 1/L on the block weights) and
    the decay multiplier unchanged."""
    blocks = ("Wq", "Wk", "Wv", "Wo", "wa")
    e = {"hp:gamma": -1.0, "hp:decay_mult": 0.0}
    for k in blocks + ("emb", "Wout"):
        e[f"init:{k}"] = 0.0
        e[f"hp:lr/{k}"] = 0.0
        e[f"hp:eps/{k}"] = -1.0 if k in blocks else 0.0
    return e


def tied_embedding(opt="adam", S=4, B=2, V=8, gains=False, capz=False, aux=False):
    """One table E is the input lookup and the readout, logits = alpha rms(h) E^T, around a residual
    ReLU MLP: muP with tied embeddings (the table at order one, its learning rate as an input layer's,
    the output multiplier alpha ~ 1/n carrying the readout's scale)."""

    def rms(h):
        return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)

    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"E": g(V, n), "W1": g(2 * n, n), "W2": g(n, 2 * n)}
        if gains:
            # learnable gains of the two normalizations, started near one (a vector with a mean)
            params.update({"g1": 1.0 + 0.1 * g(n), "g2": 1.0 + 0.1 * g(n)})
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = {**opt_hp(params, opt), "alpha": np.float32(1.0)}
        if capz:
            # logit soft-capping (cap tanh(z / cap)) and a z-loss (zl logsumexp^2) on the loss
            hp.update({"cap": np.float32(30.0), "zl": np.float32(1e-4)})

        def fn(params, data, hp):
            def loss(p):
                gain = (lambda k, u: u * p[k]) if gains else (lambda k, u: u)
                h = p["E"][data["tok"]]
                h = h + jax.nn.relu(gain("g1", rms(h)) @ p["W1"].T) @ p["W2"].T
                z = hp["alpha"] * (gain("g2", rms(h)) @ p["E"].T)
                if capz:
                    z = hp["cap"] * jnp.tanh(z / hp["cap"])
                    lse = jax.nn.logsumexp(z, -1)
                    xent = -jnp.mean(jnp.take_along_axis(z - lse[..., None], data["tgt"][..., None], -1))
                    return xent + hp["zl"] * jnp.mean(lse ** 2)
                logp = jax.nn.log_softmax(z, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))
            return _train(loss, params, hp, opt, aux=aux)

        return fn, (params, data, hp)

    return program_at


def expected_tied_embedding(opt="adam", gains=False, capz=False):
    e = {"init:E": 0.0, "init:W1": -0.5, "init:W2": -0.5, "hp:alpha": -1.0}
    if capz:
        e.update({"hp:cap": 0.0, "hp:zl": 0.0})
    if gains:
        e.update({"init:g1": 0.0, "init:g2": 0.0, "hp:lr/g1": 0.0, "hp:lr/g2": 0.0, "hp:eps/g1": -1.0,
                  "hp:eps/g2": -1.0})
    if opt == "adam":
        e.update({"hp:lr/E": 0.0, "hp:lr/W1": -1.0, "hp:lr/W2": -1.0,
                  "hp:eps/E": -1.0, "hp:eps/W1": -1.0, "hp:eps/W2": -1.0})
    else:
        e.update({"hp:lr/E": 1.0, "hp:lr/W1": 0.0, "hp:lr/W2": 0.0})
    return e


def components(what, d_in=8, B=4):
    """A 3-layer ReLU MLP under Adam with one common component: 'dropout' (inverted dropout after the
    first layer, a fresh Bernoulli mask every step) or 'ema' (an exponential moving average of the
    weights at a rate that is a hyperparameter, the loss read at the averaged weights)."""
    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, d_in), "W1": g(n, n), "wout": g(n)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32), "key": np.asarray(jax.random.PRNGKey(0))}
        hp = opt_hp(params, "adam")
        if what == "ema":
            hp["ema_rate"] = np.float32(0.1)

        def fn(params, data, hp):
            def loss(p, key=None):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                if key is not None:
                    h = h * jax.random.bernoulli(key, 0.9, h.shape) / 0.9
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

            def autop_train_step(carry, t):
                p, st, ema = carry
                key = jax.random.fold_in(data["key"], t) if what == "dropout" else None
                gr = jax.grad(lambda q: loss(q, key))(p)
                p2, s2 = opt_update("adam", p, gr, st, hp, t)
                if what == "ema":
                    ema = {k: ema[k] + hp["ema_rate"] * (p2[k] - ema[k]) for k in ema}
                return (p2, {k: s2.get(k, st[k]) for k in st}, ema), None
            st = {k: (jnp.zeros_like(v), jnp.zeros_like(v)) for k, v in params.items()}
            (p, _, ema), _ = jax.lax.scan(jax.jit(autop_train_step), (params, st, dict(params)), jnp.arange(4))
            return loss(ema if what == "ema" else p)
        return fn, (params, data, hp)
    return program_at


def sam(d_in=8, B=4, T=4):
    """A 3-layer ReLU MLP under Adam with sharpness-aware minimization (Foret et al., 2021), a radius
    per parameter and layerwise norms: the gradient taken at p + rho_k g_k / |g_k|."""
    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, d_in), "W1": g(n, n), "wout": g(n)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = {**opt_hp(params, "adam"), "rho": {k: np.float32(0.05) for k in params}}

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

            def autop_train_step(carry, t):
                p, st = carry
                g0 = jax.grad(loss)(p)
                eps = {k: hp["rho"][k] * g0[k] / jnp.sqrt(jnp.sum(g0[k] ** 2)) for k in p}
                gr = jax.grad(loss)({k: p[k] + eps[k] for k in p})
                p2, s2 = opt_update("adam", p, gr, st, hp, t)
                return (p2, {k: s2.get(k, st[k]) for k in st}), None
            st = {k: (jnp.zeros_like(v), jnp.zeros_like(v)) for k, v in params.items()}
            (p, _), _ = jax.lax.scan(jax.jit(autop_train_step), (params, st), jnp.arange(T))
            return loss(p)
        return fn, (params, data, hp)
    return program_at


def expected_sam():
    """muP, and each layer's radius sqrt(fan_out / fan_in) (layerwise norms): its perturbation at the
    spectral order of its weights, muP^2's condition (Haas et al., 2024)."""
    return {**mlp.expected(3, "adam"), "hp:rho/W0": 0.5, "hp:rho/W1": 0.0, "hp:rho/wout": -0.5}


def lora(opt="adam", d_in=8, r=2, B=4, T=4):
    """LoRA finetuning (Hu et al., 2022) of a 3-layer ReLU MLP: the input and hidden layers are frozen,
    the hidden layer is adapted by alpha B A (A, r x n, at random, B, n x r, at zero, the rank r fixed),
    and the readout is trained."""
    trained = ("A", "B", "wout")

    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"W0": g(n, d_in), "W1": g(n, n), "A": g(r, n), "B": np.zeros((n, r), np.float32), "wout": g(n)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = {**opt_hp({k: params[k] for k in trained}, opt), "alpha": np.float32(1.0)}

        def fn(params, data, hp):
            frozen = {k: v for k, v in params.items() if k not in trained}

            def loss(q):
                p = {**frozen, **q}
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T + hp["alpha"] * (h @ p["A"].T) @ p["B"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

            def autop_train_step(carry, t):
                q, st = carry
                q2, s2 = opt_update(opt, q, jax.grad(loss)(q), st, hp, t)
                return (q2, {k: s2.get(k, st[k]) for k in st}), None
            q0 = {k: params[k] for k in trained}
            st = {k: (jnp.zeros_like(v), jnp.zeros_like(v)) for k, v in q0.items()}
            (q, _), _ = jax.lax.scan(jax.jit(autop_train_step), (q0, st), jnp.arange(T))
            return loss(q)
        return fn, (params, data, hp)
    return program_at


def expected_lora(opt="adam"):
    """muP for the frozen layers and the readout, the adapter's A at a hidden layer's initialization and
    learning rate, and B's learning rate a factor n above A's under Adam: LoRA+ (Hayou et al., 2024)."""
    e = {"init:W0": 0.0, "init:W1": -0.5, "init:A": -0.5, "init:wout": -1.0, "hp:alpha": 0.0}
    if opt == "adam":
        e.update({"hp:lr/A": -1.0, "hp:lr/B": 0.0, "hp:lr/wout": -1.0,
                  "hp:eps/A": 0.0, "hp:eps/B": -1.0, "hp:eps/wout": 0.0})
    else:
        e.update({"hp:lr/A": -1.0, "hp:lr/B": 1.0, "hp:lr/wout": -1.0})
    return e

def expected_components(what):
    e = mlp.expected(3, "adam")
    if what == "ema":
        e["hp:ema_rate"] = 0.0
    return e


def gqa(opt="adam", S=4, B=2, V=8, H=4, Hkv=2):
    """Grouped-query attention over the width: H query heads share Hkv key and value heads (heads of a
    fixed number, their dimension growing with the width), pre-norm, a final norm, under Adam."""
    def program_at(sizes):
        n = sizes["width"]
        dh = n // H
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"emb": g(V, n), "Wq": g(n, n), "Wk": g(Hkv * dh, n), "Wv": g(Hkv * dh, n), "Wo": g(n, n),
                  "Wout": g(V, n)}
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = opt_hp(params, opt)

        def rms(h):
            return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)

        def fn(params, data, hp):
            def loss(p):
                h = p["emb"][data["tok"]]
                u = rms(h)
                q = (u @ p["Wq"].T).reshape(B, S, H, dh)
                k = jnp.repeat((u @ p["Wk"].T).reshape(B, S, Hkv, dh), H // Hkv, axis=2)
                v = jnp.repeat((u @ p["Wv"].T).reshape(B, S, Hkv, dh), H // Hkv, axis=2)
                logits = jnp.einsum("bshd,bthd->bhst", q, k) / dh
                mask = jnp.arange(S)[:, None] >= jnp.arange(S)[None, :]
                a = jax.nn.softmax(jnp.where(mask, logits, -1e9), -1)
                h = h + jnp.einsum("bhst,bthd->bshd", a, v).reshape(B, S, n) @ p["Wo"].T
                logp = jax.nn.log_softmax(rms(h) @ p["Wout"].T, -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))
            return _train(loss, params, hp, opt)
        return fn, (params, data, hp)
    return program_at


def expected_gqa(opt="adam"):
    e = {"init:emb": 0.0, "init:Wq": -0.5, "init:Wk": -0.5, "init:Wv": -0.5, "init:Wo": -0.5, "init:Wout": -1.0}
    if opt == "adam":
        e.update({"hp:lr/emb": 0.0, "hp:eps/emb": -1.0, "hp:lr/Wout": -1.0, "hp:eps/Wout": 0.0})
        for k in ("Wq", "Wk", "Wv", "Wo"):
            e.update({f"hp:lr/{k}": -1.0, f"hp:eps/{k}": -1.0})
    return e


def clipped_tied(opt="adam", S=4, B=2, V=8):
    """Tied embeddings with a pre-norm MLP block under global-norm gradient clipping, g min(1, c/|g|),
    the threshold c a hyperparameter. Clipping breaks the layers' rescaling symmetries (the global norm
    mixes the layers), but c follows the gradient's norm along them: the gauge decides them."""
    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        g = lambda *s: rng.standard_normal(s).astype(np.float32)
        params = {"E": g(V, n), "W1": g(2 * n, n), "W2": g(n, 2 * n)}
        drng = np.random.default_rng(1)
        data = {"tok": drng.integers(0, V, (B, S)).astype(np.int32),
                "tgt": drng.integers(0, V, (B, S)).astype(np.int32)}
        hp = {**opt_hp(params, opt), "alpha": np.float32(1.0), "clip": np.float32(1.0)}

        def rms(h):
            return h / jnp.sqrt(jnp.mean(h ** 2, -1, keepdims=True) + 1e-6)

        def fn(params, data, hp):
            def loss(p):
                h = p["E"][data["tok"]]
                h = h + jax.nn.relu(rms(h) @ p["W1"].T) @ p["W2"].T
                logp = jax.nn.log_softmax(hp["alpha"] * (rms(h) @ p["E"].T), -1)
                return -jnp.mean(jnp.take_along_axis(logp, data["tgt"][..., None], -1))

            def autop_train_step(carry, t):
                p, st = carry
                gr = jax.grad(loss)(p)
                norm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in gr.values()))
                gr = {k: x * jnp.minimum(1.0, hp["clip"] / norm) for k, x in gr.items()}
                p2, s2 = opt_update(opt, p, gr, st, hp, t)
                return (p2, {k: s2.get(k, st[k]) for k in st}), None
            st = {k: (jnp.zeros_like(x), jnp.zeros_like(x)) for k, x in params.items()}
            (p, _), _ = jax.lax.scan(jax.jit(autop_train_step), (params, st), jnp.arange(4))
            return loss(p)
        return fn, (params, data, hp)
    return program_at


def expected_clipped_tied(opt="adam"):
    e = {"init:E": 0.0, "init:W1": -0.5, "init:W2": -0.5, "hp:alpha": -1.0, "hp:clip": 0.0}
    if opt == "adam":
        e.update({"hp:lr/E": 0.0, "hp:lr/W1": -1.0, "hp:lr/W2": -1.0, "hp:eps/E": -1.0, "hp:eps/W1": -1.0,
                  "hp:eps/W2": -1.0})
    return e
