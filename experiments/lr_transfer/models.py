"""Experiments for sizes.py: each scales one size of a model on a dataset where that size matters.

Data: $OPEN_DATA (character-level text, as in ../transformer_optimizers), $MNIST_DIR (the four raw idx files,
default ~/datasets/MNIST/raw) and $CIFAR_DIR (cifar-10-batches-py, default ~/datasets/cifar-10-batches-py)."""
import os, sys
from types import SimpleNamespace as NS
import numpy as np
import jax, jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../transformer_optimizers"))
import tfm

EXPS = {}


def ce(logits, y):
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), y[..., None], -1))


def err(logits, y):
    return jnp.mean(jnp.argmax(logits, -1) != y)


def draw(shapes, std, rng):
    """Standard practice: a matrix at std(k) (1/sqrt(fan_in)), and ones where std(k) is None (gains, rates)."""
    return {k: (np.ones(s, np.float32) if std(k) is None else (rng.standard_normal(s) * std(k)).astype(np.float32))
            for k, s in shapes.items()}


# ------------------------------------------------------------------ text: a small pre-LN transformer, one size at a
# time
def text_data(S, B=64, eval_batches=8):
    def data(cfg, steps, seeds):
        def tokens(split, count, seed):
            d = np.memmap(os.path.join(tfm.DATA, split + ".bin"), dtype=np.uint8, mode="r")
            idx = np.random.default_rng(seed).integers(0, len(d) - S - 2, count)
            return np.minimum(d[idx[:, None] + np.arange(S + 1)[None]].astype(np.int32), tfm.V - 1)
        tr = jnp.asarray(np.stack([tokens("train", steps * B, 100 + s).reshape(steps, B, S + 1) for s in range(seeds)]))
        ev = jnp.asarray(tokens("val", eval_batches * B, 7).reshape(eval_batches, B, S + 1))
        return (lambda seed, t: tr[seed, t]), ev
    return data


def transformer(name, axis, key, sizes, solve_base, label, depth_mult=False, linear=False):
    """key: the configuration entry that grows (n: width with heads' dimension and MLPs following, H: heads at a
    fixed head dimension, dh: head dimension, ff: MLP hidden size, L: depth with the branch multiplier gamma).
    linear: attention without the softmax, o_t = kappa sum_{s <= t} (q_t . k_s) v_s, with the multiplier kappa."""
    def cfg_at(base, size):
        c = dict(base)
        c[key] = size
        if key == "n":
            c["dh"], c["ff"] = size // c["H"], 4 * size
        if key == "nh":                              # size heads of a fixed dimension: the width is size * dh
            c["H"], c["n"], c["ff"] = size, size * c["dh"], 4 * size * c["dh"]
            del c["nh"]
        return c

    def shapes(c):
        n, A, ff, L = c["n"], c["H"] * c["dh"], c["ff"], c["L"]
        return {"emb": (tfm.V, n), "pos": (c["S"], n), "ln1": (L, n), "wq": (L, A, n), "wk": (L, A, n), "wv": (L, A, n),
                "wo": (L, n, A), "ln2": (L, n), "w1": (L, ff, n), "w2": (L, n, ff), "lnf": (n,), "out": (tfm.V, n)}

    def std(k, c):
        if k in ("emb", "pos"):
            return 1.0
        f = {"wq": c["n"], "wk": c["n"], "wv": c["n"], "wo": c["H"] * c["dh"], "w1": c["n"], "w2": c["ff"],
             "out": c["n"]}.get(k)
        return None if f is None else f ** -0.5

    def logits(p, tok, c, sc):
        Bn, S = tok.shape
        H, dh, gamma, kappa = c["H"], c["dh"], sc.get("gamma", 1.0), sc.get("kappa", 1.0)
        mask = jnp.tril(jnp.ones((S, S), bool))

        def block(x, w):
            h = tfm.rms(x, w["ln1"])
            q = (h @ w["wq"].T).reshape(Bn, S, H, dh)
            k = (h @ w["wk"].T).reshape(Bn, S, H, dh)
            v = (h @ w["wv"].T).reshape(Bn, S, H, dh)
            a = jnp.einsum("bshd,bthd->bhst", q, k) / np.sqrt(dh)
            a = kappa * jnp.where(mask, a, 0.0) if linear else jax.nn.softmax(jnp.where(mask, a, -1e9), axis=-1)
            x = x + gamma * (jnp.einsum("bhst,bthd->bshd", a, v).reshape(Bn, S, H * dh) @ w["wo"].T)
            h = tfm.rms(x, w["ln2"])
            return x + gamma * (jax.nn.gelu(h @ w["w1"].T) @ w["w2"].T), None
        x = p["emb"][tok] + p["pos"][:S]
        x, _ = jax.lax.scan(block, x, {k: p[k] for k in ("ln1", "wq", "wk", "wv", "wo", "ln2", "w1", "w2")})
        return tfm.rms(x, p["lnf"]) @ p["out"].T

    def cost(c):
        act = c["L"] * (2 * c["n"] + 2 * c["H"] * c["dh"] + c["ff"])            # activations per token
        return 22 if act <= 6000 else 11 if act <= 14000 else 5 if act <= 30000 else 2

    EXPS[name] = NS(name=name, axis=axis, label=label, metric="Loss", sizes=sizes, solve_base=solve_base,
                    solve_cfg={"n": 16, "H": 2, "dh": 8, "ff": 64, "L": 2, "S": 4},
                    train_cfg={"n": 128, "H": 4, "dh": 32, "ff": 512, "L": 2, "S": 64}, scalars={"gamma": 1.0}
                    if depth_mult else {"kappa": 1.0 / sizes[0]} if linear else {}, cfg_at=cfg_at, init=lambda c,
                    rng: draw(shapes(c), lambda k: std(k, c), rng), std=std, loss=lambda p, b, c,
                    sc: ce(logits(p, b[:, :-1], c, sc), b[:, 1:]), error=lambda p, b, c,
                    sc: err(logits(p, b[:, :-1], c, sc), b[:, 1:]), toy=lambda c,
                    rng: rng.integers(0, tfm.V, (2, c["S"] + 1)).astype(np.int32), data=text_data(64), chunk=cost)


transformer("heads", "heads", "H", [1, 2, 4, 8, 16, 32], 2, r"Heads $H$")
transformer("headdim", "dh", "dh", [8, 16, 32, 64, 128, 256], 8, r"Head dimension $d_h$")
transformer("mlp", "ff", "ff", [128, 512, 2048, 8192], 64, r"MLP hidden size $F$")
transformer("depth", "depth", "L", [2, 4, 8, 16, 32], 2, r"Depth $L$", depth_mult=True)
transformer("width", "width", "n", [64, 128, 256, 512, 1024], 16, r"Width $D$")
transformer("widthheads", "heads", "nh", [4, 8, 16, 32, 64], 2, r"Heads $H$ (width $16H$)")
EXPS["widthheads"].train_cfg = {"n": 64, "H": 4, "dh": 16, "ff": 256, "L": 2, "S": 64}


# ------------------------------------------------------------------ MNIST, read at a growing resolution
def mnist(split, side):
    root = os.path.join(os.path.expanduser(os.environ.get("MNIST_DIR", "~/datasets/MNIST/raw")), "")
    pre = "train" if split == "train" else "t10k"
    x = np.frombuffer(open(root + f"{pre}-images-idx3-ubyte", "rb").read(), np.uint8, offset=16).reshape(-1, 28, 28)
    y = np.frombuffer(open(root + f"{pre}-labels-idx1-ubyte", "rb").read(), np.uint8, offset=8).astype(np.int32)
    x = (x.astype(np.float32) / 255.0 - 0.1307) / 0.3081
    if side < 28:                                   # the same images on a coarser grid: block averages
        f = 28 // side
        x = x.reshape(-1, side, f, side, f).mean((2, 4))
    elif side > 28:                                 # on a finer grid: each pixel repeated
        f = side // 28
        x = np.repeat(np.repeat(x, f, 1), f, 2)
    return x, y


def image_data(side_of, shape_of, B=64, n_eval=2048, eval_b=256):
    def data(cfg, steps, seeds):
        side = side_of(cfg)
        xtr, ytr = mnist("train", side)
        xte, yte = mnist("test", side)
        xtr, ytr = jnp.asarray(xtr.reshape((len(xtr),) + shape_of(cfg))), jnp.asarray(ytr)
        ev = {"x": jnp.asarray(xte[:n_eval].reshape((n_eval // eval_b, eval_b) + shape_of(cfg))),
              "y": jnp.asarray(yte[:n_eval].reshape(n_eval // eval_b, eval_b))}
        idx = jnp.asarray(np.stack([np.random.default_rng(100 + s).integers(0, len(ytr),
                                                                            (steps, B)) for s in range(seeds)]))
        return (lambda seed, t: {"x": xtr[idx[seed, t]], "y": ytr[idx[seed, t]]}), ev
    return data


def recurrent(name, kind, axis="ctx"):
    """A GRU or a selective state space model reads the image pixel by pixel; m multiplies its update rate.
    axis "ctx": the sequence length at a fixed hidden size; axis "width": the hidden size at 196 pixels."""
    def shapes(c):
        n = c["n"]
        if kind == "gru":
            return {"Wxz": (n, 1), "Whz": (n, n), "Wxn": (n, 1), "Whn": (n, n), "out": (10, n)}
        return {"B": (n, 1), "Wdt": (n, 1), "a": (n,), "out": (10, n)}

    def std(k, c):
        return None if k == "a" else shapes(c)[k][1] ** -0.5

    def logits(p, x, c, sc):
        m, n, xs = sc["m"], c["n"], jnp.swapaxes(x, 0, 1)
        if kind == "gru":
            def step(h, xt):
                z = m * jax.nn.sigmoid(xt @ p["Wxz"].T + h @ p["Whz"].T)
                return (1.0 - z) * h + z * jnp.tanh(xt @ p["Wxn"].T + h @ p["Whn"].T), None
            h, _ = jax.lax.scan(step, jnp.zeros((x.shape[0], n)), xs)
        else:
            dt = m * jax.nn.softplus(xs @ p["Wdt"].T)
            h, _ = jax.lax.scan(lambda h, du: (du[0] * h + du[1], None), jnp.zeros((x.shape[0], n)),
                                (jnp.exp(-dt * p["a"]), dt * (xs @ p["B"].T)))
            h = jnp.tanh(h)
        return h @ p["out"].T

    over_n = axis == "width"
    EXPS[name] = NS(name=name, axis=axis, label=r"Hidden size $D$" if over_n else r"Sequence length $S$", metric="Loss",
                    sizes=[32, 64, 128, 256, 512] if over_n else [49, 196, 784, 3136],
                    solve_base=8, solve_cfg={"n": 8 if over_n else 16, "S": 8},
                    train_cfg={"n": 32, "S": 196} if over_n else {"n": 128, "S": 49}, scalars={"m": 1.0},
                    cfg_at=(lambda base, size: dict(base, n=size)) if over_n else (lambda base, size: dict(base,
                                                                                                           S=size)),
                    init=lambda c, rng: draw(shapes(c), lambda k: std(k, c), rng), std=std,
                    loss=lambda p, b, c, sc: ce(logits(p, b["x"], c, sc), b["y"]),
                    error=lambda p, b, c, sc: err(logits(p, b["x"], c, sc), b["y"]),
                    toy=lambda c, rng: {"x": rng.standard_normal((4, c["S"], 1)).astype(np.float32),
                                        "y": rng.integers(0, 10, (4,)).astype(np.int32)},
                    data=image_data(lambda c: int(round(c["S"] ** 0.5)), lambda c: (c["S"], 1)),
                    chunk=lambda c: 22 if c["S"] <= 784 else 11)


recurrent("gru", "gru")
recurrent("ssm", "ssm")
recurrent("gruwidth", "gru", "width")


def mlp_resolution():
    """An MLP on the flattened image: the input dimension grows with the resolution."""
    def shapes(c):
        return {"W0": (c["n"], c["din"]), "W1": (c["n"], c["n"]), "out": (10, c["n"])}
    std = lambda k, c: shapes(c)[k][1] ** -0.5
    logits = lambda p, x, c, sc: jax.nn.relu(jax.nn.relu(x @ p["W0"].T) @ p["W1"].T) @ p["out"].T
    EXPS["resolution"] = NS(name="resolution", axis="din", label=r"Input dimension $d_\mathrm{in}$", metric="Loss",
                            sizes=[49, 196, 784, 3136], solve_base=8, solve_cfg={"n": 16, "din": 8},
                            train_cfg={"n": 256, "din": 49}, scalars={}, cfg_at=lambda base, size: dict(base, din=size),
                            init=lambda c, rng: draw(shapes(c), lambda k: std(k, c), rng), std=std,
                            loss=lambda p, b, c, sc: ce(logits(p, b["x"], c, sc), b["y"]),
                            error=lambda p, b, c, sc: err(logits(p, b["x"], c, sc), b["y"]),
                            toy=lambda c, rng: {"x": rng.standard_normal((4, c["din"])).astype(np.float32),
                                                "y": rng.integers(0, 10, (4,)).astype(np.int32)},
                            data=image_data(lambda c: int(round(c["din"] ** 0.5)), lambda c: (c["din"],)),
                            chunk=lambda c: 22)


mlp_resolution()


def deepsets():
    """A set network: each image is a set of N points drawn from its ink, embedded one by one and summed."""
    def shapes(c):
        n = c["n"]
        return {"P0": (n, 2), "P1": (n, n), "R0": (n, n), "out": (10, n)}
    std = lambda k, c: shapes(c)[k][1] ** -0.5

    def logits(p, x, c, sc):
        h = jax.nn.relu(jax.nn.relu(x @ p["P0"].T) @ p["P1"].T)          # [B, N, n]
        return jax.nn.relu(jnp.sum(h, 1) @ p["R0"].T) @ p["out"].T

    def data(cfg, steps, seeds, B=64, n_train=20000, n_eval=2048, eval_b=256):
        N = cfg["N"]
        def points(split, count, seed):
            x, y = mnist(split, 28)
            x, y = x[:count], y[:count]
            w = np.clip(x * 0.3081 + 0.1307, 0, 1).reshape(count, -1) + 1e-6
            cdf = np.cumsum(w / w.sum(1, keepdims=True), 1)
            u = np.random.default_rng(seed).random((count, N))
            flat = np.minimum((u[:, :, None] > cdf[:, None, :]).sum(-1), 783) if N <= 64 else \
                np.stack([np.minimum(np.searchsorted(cdf[i], u[i]), 783) for i in range(count)])
            pts = np.stack([flat // 28, flat % 28], -1).astype(np.float32) / 14.0 - 1.0
            return pts, y
        xtr, ytr = points("train", n_train, 3)
        xte, yte = points("test", n_eval, 4)
        xtr, ytr = jnp.asarray(xtr), jnp.asarray(ytr)
        ev = {"x": jnp.asarray(xte.reshape(n_eval // eval_b, eval_b, N, 2)),
              "y": jnp.asarray(yte.reshape(n_eval // eval_b, eval_b))}
        idx = jnp.asarray(np.stack([np.random.default_rng(100 + s).integers(0, n_train,
                                                                            (steps, B)) for s in range(seeds)]))
        return (lambda seed, t: {"x": xtr[idx[seed, t]], "y": ytr[idx[seed, t]]}), ev

    EXPS["setsize"] = NS(name="setsize", axis="N", label=r"Set size $N$", metric="Loss", sizes=[16, 64, 256, 1024],
                         solve_base=4, solve_cfg={"n": 16, "N": 4}, train_cfg={"n": 128, "N": 16}, scalars={},
                         cfg_at=lambda base, size: dict(base, N=size),
                         init=lambda c, rng: draw(shapes(c), lambda k: std(k, c), rng), std=std,
                         loss=lambda p, b, c, sc: ce(logits(p, b["x"], c, sc), b["y"]),
                         error=lambda p, b, c, sc: err(logits(p, b["x"], c, sc), b["y"]),
                         toy=lambda c, rng: {"x": rng.standard_normal((4, c["N"], 2)).astype(np.float32),
                                             "y": rng.integers(0, 10, (4,)).astype(np.int32)},
                         data=data, chunk=lambda c: 22 if c["N"] <= 256 else 11)


deepsets()


def cnn(name, axis, sizes, solve_base, label):
    """A small convolutional network on MNIST: two convolutions and a dense readout of the flattened feature map.
    axis "k": the kernel size at a fixed resolution; axis "side": the image's resolution at a fixed kernel."""
    def shapes(c):
        k, ch = c["k"], c["ch"]
        return {"C0": (k, k, 1, ch), "C1": (k, k, ch, ch), "out": (10, c["side"] * c["side"] * ch)}

    def std(k, c):
        s = shapes(c)[k]
        return (s[0] * s[1] * s[2]) ** -0.5 if k != "out" else s[1] ** -0.5

    def logits(p, x, c, sc):
        conv = lambda h, w: jax.lax.conv_general_dilated(h, w, (1, 1), "SAME",
                                                         dimension_numbers=("NHWC", "HWIO", "NHWC"))
        h = jax.nn.relu(conv(x[..., None], p["C0"]))
        h = jax.nn.relu(conv(h, p["C1"]))
        return h.reshape(h.shape[0], -1) @ p["out"].T

    key = "k" if axis == "k" else "side"
    EXPS[name] = NS(name=name, axis=axis, label=label, metric="Loss", sizes=sizes, solve_base=solve_base,
                    solve_cfg={"k": 2, "ch": 4, "side": 8},
                    train_cfg={"k": 3 if axis == "side" else 2, "ch": 32, "side": 14 if axis == "k" else 7},
                    scalars={}, cfg_at=lambda base, size: dict(base, **{key: size}),
                    init=lambda c, rng: draw(shapes(c), lambda k: std(k, c), rng), std=std,
                    loss=lambda p, b, c, sc: ce(logits(p, b["x"], c, sc), b["y"]),
                    error=lambda p, b, c, sc: err(logits(p, b["x"], c, sc), b["y"]),
                    toy=lambda c, rng: {"x": rng.standard_normal((4, c["side"], c["side"])).astype(np.float32),
                                        "y": rng.integers(0, 10, (4,)).astype(np.int32)},
                    data=image_data(lambda c: c["side"], lambda c: (c["side"], c["side"])),
                    chunk=lambda c: 22 if c["side"] * c["k"] <= 60 else 11 if c["side"] * c["k"] <= 130 else 4)


cnn("kernel", "k", [2, 4, 8, 14], 2, r"Kernel size $k$")
cnn("cnnres", "side", [7, 14, 28, 56], 8, r"Image side")


def context():
    """The transformer over its context length on text, with learned positions."""
    transformer("context", "ctx", "S", [16, 32, 64, 128, 256], 4, r"Context length $S$")
    e = EXPS["context"]
    e.data = lambda cfg, steps, seeds: text_data(cfg["S"])(cfg, steps, seeds)
    e.chunk = lambda c: 22 if c["S"] <= 64 else 11 if c["S"] <= 128 else 5
    # linear attention: its sum over the context is not normalized, and the multiplier kappa is 1 / S at the smallest S
    transformer("linattn", "ctx", "S", [16, 32, 64, 128, 256, 512], 4, r"Context length $S$", linear=True)
    a = EXPS["linattn"]
    a.data = lambda cfg, steps, seeds: text_data(cfg["S"])(cfg, steps, seeds)
    a.chunk = lambda c: 22 if c["S"] <= 64 else 11 if c["S"] <= 128 else 5 if c["S"] <= 256 else 2


context()


# ------------------------------------------------------------------ CIFAR-10: a residual convolutional network
def cifar(split):
    import pickle
    root = os.path.join(os.path.expanduser(os.environ.get("CIFAR_DIR", "~/datasets/cifar-10-batches-py")), "")
    xs, ys = [], []
    for f in ([f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]):
        d = pickle.load(open(root + f, "rb"), encoding="bytes")
        xs.append(d[b"data"])
        ys += list(d[b"labels"])
    x = np.concatenate(xs).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).astype(np.float32) / 255.0
    x = (x - np.array([0.4914, 0.4822, 0.4465], np.float32)) / np.array([0.247, 0.243, 0.261], np.float32)
    return x, np.asarray(ys, np.int32)


def cifar_data(B=64, n_eval=2048, eval_b=256):
    def data(cfg, steps, seeds):
        xtr, ytr = cifar("train")
        xte, yte = cifar("test")
        xtr, ytr = jnp.asarray(xtr), jnp.asarray(ytr)
        ev = {"x": jnp.asarray(xte[:n_eval].reshape(n_eval // eval_b, eval_b, 32, 32, 3)),
              "y": jnp.asarray(yte[:n_eval].reshape(n_eval // eval_b, eval_b))}
        idx = jnp.asarray(np.stack([np.random.default_rng(100 + s).integers(0, len(ytr),
                                                                            (steps, B)) for s in range(seeds)]))
        return (lambda seed, t: {"x": xtr[idx[seed, t]], "y": ytr[idx[seed, t]]}), ev
    return data


def resnet(name, axis, sizes, solve_base, label):
    """A pre-normalization residual convolutional network on CIFAR-10: a strided stem, L blocks
    x + gamma conv(relu(conv(norm(x)))), global average pooling and a dense readout.
    axis "width": the number of channels; axis "depth": the number of blocks, with the branch multiplier gamma."""
    def shapes(c):
        ch, L = c["ch"], c["L"]
        return {"stem": (3, 3, 3, ch), "g": (L, ch), "C1": (L, 3, 3, ch, ch), "C2": (L, 3, 3, ch, ch), "gf": (ch,),
                "out": (10, ch)}

    def std(k, c):
        s = shapes(c)[k]
        return None if k in ("g", "gf") else s[1] ** -0.5 if k == "out" else (s[-4] * s[-3] * s[-2]) ** -0.5

    def logits(p, x, c, sc):
        gamma = sc.get("gamma", 1.0)
        conv = lambda h, w, stride=1: jax.lax.conv_general_dilated(h, w, (stride, stride), "SAME",
                                                                   dimension_numbers=("NHWC", "HWIO", "NHWC"))
        def block(h, w):
            u = jax.nn.relu(conv(tfm.rms(h, w["g"]), w["C1"]))
            return h + gamma * conv(u, w["C2"]), None
        h = conv(x, p["stem"], 2)
        h, _ = jax.lax.scan(block, h, {k: p[k] for k in ("g", "C1", "C2")})
        return jnp.mean(tfm.rms(h, p["gf"]), (1, 2)) @ p["out"].T

    depth = axis == "depth"
    key = "L" if depth else "ch"

    def cost(c):
        work = c["L"] * c["ch"] ** 2
        return 22 if work <= 2 * 64 ** 2 else 11 if work <= 2 * 128 ** 2 else 5 if work <= 2 * 256 ** 2 else 2

    EXPS[name] = NS(name=name, axis=axis, label=label, metric="Loss", sizes=sizes, solve_base=solve_base,
                    solve_cfg={"ch": 4, "L": 2, "side": 8}, train_cfg={"ch": 32, "L": 2, "side": 32},
                    scalars={"gamma": 1.0} if depth else {}, cfg_at=lambda base, size: dict(base, **{key: size}),
                    init=lambda c, rng: draw(shapes(c), lambda k: std(k, c), rng), std=std,
                    loss=lambda p, b, c, sc: ce(logits(p, b["x"], c, sc), b["y"]),
                    error=lambda p, b, c, sc: err(logits(p, b["x"], c, sc), b["y"]),
                    toy=lambda c, rng: {"x": rng.standard_normal((4, c["side"], c["side"], 3)).astype(np.float32),
                                        "y": rng.integers(0, 10, (4,)).astype(np.int32)},
                    data=cifar_data(), chunk=cost)


resnet("cnnwidth", "width", [16, 32, 64, 128, 256], 4, r"Channels $C$")
resnet("cnndepth", "depth", [2, 4, 8, 16, 32], 2, r"Depth $L$")


def autoencoder():
    """An autoencoder on MNIST over the dimension of its bottleneck."""
    def shapes(c):
        n, k = c["n"], c["k"]
        return {"E0": (n, 784 if "din" not in c else c["din"]), "E1": (k, n), "D0": (n, k),
                "D1": (784 if "din" not in c else c["din"], n)}
    std = lambda k, c: shapes(c)[k][1] ** -0.5

    def recon(p, x):
        z = jax.nn.relu(x @ p["E0"].T) @ p["E1"].T
        return jax.nn.relu(z @ p["D0"].T) @ p["D1"].T

    mse = lambda p, b, c, sc: jnp.mean((recon(p, b["x"]) - b["x"]) ** 2)
    EXPS["bottleneck"] = NS(name="bottleneck", axis="k", label=r"Bottleneck dimension $k$", metric="Loss",
                            sizes=[4, 16, 64, 256], solve_base=4, solve_cfg={"n": 16, "k": 4, "din": 8},
                            train_cfg={"n": 512, "k": 4}, scalars={}, cfg_at=lambda base, size: dict(base, k=size),
                            init=lambda c, rng: draw(shapes(c), lambda k: std(k, c), rng), std=std, loss=mse, error=mse,
                            toy=lambda c, rng: {"x": rng.standard_normal((4, c["din"])).astype(np.float32),
                                                "y": rng.integers(0, 10, (4,)).astype(np.int32)},
                            data=image_data(lambda c: 28, lambda c: (784,)), chunk=lambda c: 22)


autoencoder()
