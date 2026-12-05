"""A contrastive (InfoNCE, CLIP/SimCLR-style) objective over the batch size at a fixed number of examples.

Two noisy views of a latent pass through one MLP encoder, the embeddings are normalized, and the logits are their
cosines over a temperature tau; the loss is the symmetric cross-entropy against the matching pairs, so each example's
negatives are the rest of its batch. Adam as optax ships it, its decays entered as rates (hp["rate1"], hp["rate2"]).

program_at(sizes) is the program AutoP reads, sizes {"B", "T"}: T steps on fresh batches of B pairs, the loss of
the trained encoder on a batch. Solved over b = 1/B at a fixed number of examples (solve.py).
"""
import jax
import jax.numpy as jnp
import numpy as np
import optax

D_IN, WIDTH, D_EMB, D_LAT, NOISE = 16, 64, 16, 8, 0.5


def views(rng, shape):
    """Two views of the same latents: a fixed linear map of z, each with its own noise."""
    A = np.random.default_rng(123).standard_normal((D_LAT, D_IN)) / np.sqrt(D_LAT)
    z = rng.standard_normal(shape + (D_LAT,))
    x1 = z @ A + NOISE * rng.standard_normal(shape + (D_IN,))
    x2 = z @ A + NOISE * rng.standard_normal(shape + (D_IN,))
    return x1.astype(np.float32), x2.astype(np.float32)


def init_params(rng):
    return {"W1": (rng.standard_normal((D_IN, WIDTH)) / np.sqrt(D_IN)).astype(np.float32),
            "b1": np.zeros(WIDTH, np.float32),
            "W2": (rng.standard_normal((WIDTH, D_EMB)) / np.sqrt(WIDTH)).astype(np.float32)}


def encode(p, x):
    z = jax.nn.relu(x @ p["W1"] + p["b1"]) @ p["W2"]
    return z / jnp.linalg.norm(z, axis=-1, keepdims=True)


def loss(p, x1, x2, tau):
    logits = encode(p, x1) @ encode(p, x2).T / tau
    labels = jnp.arange(x1.shape[0])
    return 0.5 * (optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
                  + optax.softmax_cross_entropy_with_integer_labels(logits.T, labels).mean())


def adam(hp):
    return optax.adam(hp["lr"], b1=1 - hp["rate1"], b2=1 - hp["rate2"], eps=hp["eps"])


def program_at(sizes):
    B, T = sizes["B"], sizes["T"]
    rng = np.random.default_rng(0)
    params = init_params(rng)
    x1, x2 = views(rng, (T, B))
    hp = {"lr": np.float32(1e-3), "rate1": np.float32(0.1), "rate2": np.float32(0.05), "eps": np.float32(1e-8),
          "tau": np.float32(0.1)}

    def fn(params, data, hp):
        opt = adam(hp)

        def step(carry, batch):
            p, s = carry
            g = jax.grad(loss)(p, *batch, hp["tau"])
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), None
        (p, _), _ = jax.lax.scan(step, (params, opt.init(params)), (data["x1"], data["x2"]))
        return loss(p, data["x1"][0], data["x2"][0], hp["tau"])
    return fn, (params, {"x1": x1, "x2": x2}, hp)


def train(B, tau, hp, seed, N, eval_pairs=512):
    """Train on N pairs in batches of B (N // B steps), then the top-1 retrieval accuracy of matching views among
    eval_pairs fresh pairs, a measure that does not depend on tau."""
    T = N // B
    rng = np.random.default_rng(seed)
    params = init_params(rng)
    x1, x2 = views(rng, (T, B))
    opt = adam(hp)

    @jax.jit
    def run(params, x1, x2, tau):
        def step(carry, batch):
            p, s = carry
            g = jax.grad(loss)(p, *batch, tau)
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), None
        (p, _), _ = jax.lax.scan(step, (params, opt.init(params)), (x1, x2))
        return p

    p = run(params, x1, x2, jnp.float32(tau))
    e1, e2 = views(np.random.default_rng(10_000 + seed), (eval_pairs,))
    s = encode(p, e1) @ encode(p, e2).T
    return float((jnp.argmax(s, 1) == jnp.arange(eval_pairs)).mean())
