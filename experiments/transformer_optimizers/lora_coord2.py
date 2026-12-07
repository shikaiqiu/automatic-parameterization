"""A coordinate check over LoRA's rank: the adapters' contribution (alpha/r) B A x to the first block's query
projection, its root mean square on a probe batch after T steps of Adam (or SGD), as the rank grows at a fixed base
width, with the scale written as alpha / r (LoRA) or alpha / sqrt(r) (rsLoRA) and one learning rate."""
import sys
import jax, jax.numpy as jnp, numpy as np, optax
import tfm, tfm_lora

opt = sys.argv[1] if len(sys.argv) > 1 else "adam"
n, S, B, T = int(sys.argv[2]) if len(sys.argv) > 2 else 128, 32, 8, int(sys.argv[3]) if len(sys.argv) > 3 else 20
lr = 2.0 ** (-10 if opt == "adam" else -2)
base = {k: jnp.asarray(v) for k, v in tfm.init(n, np.random.default_rng(0), S).items()}
data = np.random.default_rng(1).integers(0, tfm.V, (T, B, S + 1)).astype(np.int32)
probe = jnp.asarray(np.random.default_rng(2).integers(0, tfm.V, (4, S)).astype(np.int32))
x0 = tfm.rms(base["emb"][probe] + base["pos"][:S], base["b0.ln1"])
for rule in ("lora", "rslora"):
    out = []
    for r in ((2, 4, 8, 16, 32, 64) if n > 256 else (4, 16, 64, 128)):
        ad = {k: jnp.asarray(v) for k, v in tfm_lora.adapters({k: np.asarray(v) for k, v in base.items()}, r,
                                                                np.random.default_rng(3)).items()}
        alpha = 8.0 * ((r / 8) ** 0.5 if rule == "rslora" else 1.0)
        tx = optax.multi_transform({k: optax.adam(lr) if opt == "adam" else optax.sgd(lr, momentum=0.9) for k in ad},
                                   {k: k for k in ad})
        st = tx.init(ad)

        @jax.jit
        def step(a, st, x):
            g = jax.grad(lambda a: tfm.ce(tfm_lora.forward_lora(base, a, alpha, r, x[:, :-1]), x[:, 1:]))(a)
            u, st = tx.update(g, st, a)
            return optax.apply_updates(a, u), st
        for t in range(T):
            ad, st = step(ad, st, jnp.asarray(data[t]))
        delta = (alpha / r) * ((x0 @ ad["b0.wq.A"].T) @ ad["b0.wq.B"].T)
        out.append((r, float(jnp.sqrt(jnp.mean(delta ** 2)))))
    print(opt, rule, " ".join(f"r={r}: {v:.2e}" for r, v in out),
          " slope", np.polyfit(np.log([r for r, _ in out]), np.log([v for _, v in out]), 1)[0].round(2))
