"""Learning-rate transfer of a HuggingFace Flax causal model as the library ships it (autop.examples.hf): the
training loss after a few hundred steps of Adam against the base learning rate, at widths from 64 to 1024, under
the library's initialization with one learning rate for every parameter (the usual practice), and under AutoP's
answer (each parameter's initialization and learning rate scaled from width 64 by its exponent). Data: fresh
batches from a fixed random bigram language, so the loss has a floor at the language's entropy.

    python -m autop.examples.hf_transfer gpt2       # or any name in autop.examples.hf.CAUSAL

With 300 steps, two seeds and base rates 2^-13 to 2^-3, the best rate under AutoP's answer is 2^-8 at every width
from 128 to 1024 on GPT-2 (2^-9 and 2^-8 tie at width 64) and from 64 to 1024 on LLaMA and GPT-Neo, and the loss
at a fixed rate falls as the width grows; under the library's initialization it falls from 2^-9 (GPT-2) or 2^-8
(LLaMA, GPT-Neo) at width 64 to the grid's edge, 2^-13, at widths 512 and 1024. With each width's rate tuned, the
library's initialization ends 0.01 to 0.04 lower at widths 512 and 1024 on this task, which the embedding and the
readout alone can learn. Needs `transformers`; the solve takes about a minute, the sweep 40 minutes (GPT-2) to an
hour (LLaMA) on a 4-core CPU."""
import sys
import warnings
import zlib

import jax
import jax.numpy as jnp
import numpy as np

from autop import autop
from autop.examples import hf as H

S, B, V = 16, 16, 64


def language(seed=7):
    """A fixed random bigram language: each token's successors drawn from a sparse Dirichlet."""
    rng = np.random.default_rng(seed)
    trans = np.stack([rng.dirichlet(np.full(V, 0.1)) for _ in range(V)])
    return trans, float(-np.mean(np.sum(trans * np.log(trans + 1e-30), 1)))


def batches(trans, seed):
    rng = np.random.default_rng(1000 + seed)
    cum = np.cumsum(trans, 1)
    while True:
        x = np.empty((B, S + 1), np.int32)
        x[:, 0] = rng.integers(0, V, B)
        for t in range(S):
            x[:, t + 1] = np.minimum((rng.random(B)[:, None] > cum[x[:, t]]).sum(1), V - 1)
        yield x


def sweep(kind, widths=(64, 128, 256, 512, 1024), log2_lrs=range(-13, -2), steps=300, seeds=2, answer=None,
          log=print):
    """Rows (width, rule, log2 of the base learning rate, mean final loss over the seeds)."""
    from flax.traverse_util import flatten_dict, unflatten_dict
    if kind not in H.CAUSAL:
        raise ValueError(f"{kind}: a causal model of autop.examples.hf.CAUSAL")
    if answer is None:
        answer = autop(H.program_at_for(kind), base={"width": 16}, symbol="width").exponents
    keep = (H.V, H.S, H.H)
    H.V, H.S, H.H = V, S, 4
    try:
        trans, entropy = language()
        log(f"bigram entropy {entropy:.3f} nats")
        n0 = widths[0]
        base = {"/".join(k): float(np.sqrt(np.mean(np.asarray(v, np.float64) ** 2)))
                for k, v in flatten_dict(H._causal(n0, kind).params).items()}

        def setup(n, rule, seed):
            model = H._causal(n, kind)
            flat = {"/".join(k): np.asarray(v, np.float32) for k, v in flatten_dict(model.params).items()}
            r = n / n0
            p, lrx = {}, {}
            for k, v in flat.items():
                key = jax.random.PRNGKey(seed * 100003 + zlib.crc32(k.encode()) % 99991)
                e = answer.get(f"init:{k}") if rule == "autop" else 0.0
                if e is None or not np.any(v):
                    p[k] = jnp.asarray(v)
                elif abs(v.mean()) > v.std():             # a gain (ones), scaled as a whole
                    p[k] = jnp.asarray(v * r ** e)
                else:                                     # a draw at the base width's scale, times (n/n0)^e
                    scale = base[k] if rule == "autop" else float(np.sqrt(np.mean(v.astype(np.float64) ** 2)))
                    p[k] = jax.random.normal(key, v.shape) * scale * r ** e
                lrx[k] = r ** answer.get(f"hp:lr/{k}", 0.0) if rule == "autop" else 1.0
            return model, p, lrx

        def run(n, rule, log2_lr, seed):
            model, p, lrx = setup(n, rule, seed)
            mask = jnp.ones((B, S), jnp.int32)
            pos = jnp.broadcast_to(jnp.arange(S, dtype=jnp.int32), (B, S))

            def loss_fn(p, x):
                tree = unflatten_dict({tuple(k.split("/")): v for k, v in p.items()})
                logits = model.module.apply({"params": tree}, x[:, :-1], mask, pos, deterministic=True).logits
                return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), x[:, 1:, None], -1))

            @jax.jit
            def step(p, m, v, t, x, lr0):
                l, g = jax.value_and_grad(loss_fn)(p, x)
                m = {k: 0.9 * m[k] + 0.1 * g[k] for k in p}
                v = {k: 0.999 * v[k] + 0.001 * g[k] ** 2 for k in p}
                return {k: p[k] - lr0 * lrx[k] * (m[k] / (1 - 0.9 ** t)) / (jnp.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
                        for k in p}, m, v, l

            m = {k: jnp.zeros_like(x) for k, x in p.items()}
            v = {k: jnp.zeros_like(x) for k, x in p.items()}
            losses, data = [], batches(trans, seed)
            for t in range(steps):
                p, m, v, l = step(p, m, v, jnp.float32(t + 1), jnp.asarray(next(data)), jnp.float32(2.0 ** log2_lr))
                losses.append(float(l))
                if not np.isfinite(losses[-1]):
                    return float("nan")
            return float(np.mean(losses[-20:]))

        rows = []
        for n in widths:
            for rule in ("library", "autop"):
                for e in log2_lrs:
                    loss = float(np.nanmean([run(n, rule, e, s) for s in range(seeds)]))
                    rows.append((n, rule, e, loss))
                    log(f"width {n:5d} {rule:8s} lr 2^{e:+d}  loss {loss:.4f}")
        for rule in ("library", "autop"):
            best = {n: min((r for r in rows if r[0] == n and r[1] == rule and np.isfinite(r[3])),
                           key=lambda r: r[3], default=(n, rule, None, None))[2] for n in widths}
            log(f"best log2 learning rate per width, {rule}: {best}")
        return rows
    finally:
        H.V, H.S, H.H = keep


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    sweep(sys.argv[1] if len(sys.argv) > 1 else "gpt2")
