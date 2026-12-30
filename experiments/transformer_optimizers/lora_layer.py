"""python lora_layer.py: one LoRA layer on a frozen random base, trained with Adam on a regression: y = (W0 + (alpha
/ r) B A) x, B (n x r) at zero, A (r x n) Gaussian, alpha a hyperparameter, every leaf's rate and epsilon in hp.
Solved over the rank at a fixed width, and with the width growing as the rank squared (the regime rank << width that
a coordinate check measures)."""
import time, warnings
warnings.filterwarnings("ignore")
import jax, jax.numpy as jnp, numpy as np
from autop import autop


def program_at(sizes, steps=3, B=8):
    n, r = sizes["n"], sizes["rank"]
    rng = np.random.default_rng(0)
    W0 = (rng.standard_normal((n, n)) / np.sqrt(n)).astype(np.float32)
    teacher = (rng.standard_normal((n, n)) / np.sqrt(n)).astype(np.float32)
    params = {"A": (rng.standard_normal((r, n)) / np.sqrt(n)).astype(np.float32), "B": np.zeros((n, r), np.float32)}
    drng = np.random.default_rng(1)
    data = {"x": drng.standard_normal((steps, B, n)).astype(np.float32)}
    hp = {"alpha": np.float32(1.0), "lr": {k: np.float32(1e-3) for k in params},
          "eps": {k: np.float32(1e-8) for k in params}}

    def fn(params, data, hp):
        def loss(p, x):
            y = x @ W0.T + (hp["alpha"] / r) * ((x @ p["A"].T) @ p["B"].T)
            return jnp.mean((y - x @ teacher.T) ** 2)

        def step(c, x):
            p, m, v = c
            g = jax.grad(loss)(p, x)
            m = {k: m[k] + 0.1 * (g[k] - m[k]) for k in p}
            v = {k: v[k] + 0.001 * (g[k] ** 2 - v[k]) for k in p}
            return ({k: p[k] - hp["lr"][k] * m[k] / (jnp.sqrt(v[k]) + hp["eps"][k]) for k in p}, m, v), None

        z = {k: jnp.zeros_like(x) for k, x in params.items()}
        (p, _, _), _ = jax.lax.scan(step, (params, z, z), data["x"])
        return loss(p, data["x"][0])

    return fn, (params, data, hp)


for name, base, scaled in (("rank at a fixed width", {"n": 64, "rank": 4}, {"n": 64, "rank": 8}),
                           ("width ~ rank^2", {"n": 16, "rank": 4}, {"n": 64, "rank": 8})):
    t = time.time()
    r = autop(program_at, base, "rank", scaled=scaled)
    print(f"== {name}: meets {r.meets} ({time.time() - t:.0f} s)")
    for k in sorted(r.exponents):
        lo, hi = r.intervals.get(k, (r.exponents[k],) * 2)
        print(f"   {k:10s} rank^{r.exponents[k]:+.3f}" + (f"  [{lo:+.2f}, {hi:+.2f}]" if hi - lo > 1e-6 else ""))
    print("   symmetries", r.symmetries, "unused", r.unused)
    if r.violations:
        print("   short", r.violations[:4])
