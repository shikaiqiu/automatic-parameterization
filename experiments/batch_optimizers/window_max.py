"""Why Adamax's best learning rate grows more slowly with B than AutoP's B^(1/2): at a point of the sweep's training,
the gradient noise's rms against the maximum of |g| over Adamax's window of 1/(1 - b2) = 8000/B steps, both medians
over the coordinates. AutoP reads a maximum at the scale of what it compares, B^(-1/2), which Gaussian noise keeps up
to sqrt(2 ln K), while a noise led by single examples' outliers gives up to B^(-1).
python experiments/batch_optimizers/window_max.py"""
import jax, jax.numpy as jnp, numpy as np, optax

from sweep import D_IN, init, loss


@jax.jit
def trained(p):
    tx = optax.adam(2.0 ** -9)

    def step(c, k):
        p, st = c
        u, st = tx.update(jax.grad(loss)(p, jax.random.normal(k, (8, D_IN))), st, p)
        return (optax.apply_updates(p, u), st), None

    (p, _), _ = jax.lax.scan(step, (p, tx.init(p)), jax.random.split(jax.random.PRNGKey(1), 2 ** 12))
    return p


def statistics(p, B):
    K = 8000 // B
    grads = jax.jit(jax.vmap(lambda k: jax.grad(loss)(p, jax.random.normal(k, (B, D_IN)))))(
        jax.random.split(jax.random.PRNGKey(B), K))
    g = jnp.concatenate([x.reshape(K, -1) for x in jax.tree_util.tree_leaves(grads)], axis=1)
    noise = g - g.mean(0)
    return K, float(jnp.median(jnp.sqrt(jnp.mean(noise ** 2, 0)))), float(jnp.median(jnp.max(jnp.abs(g), 0)))


p0 = init(jax.random.PRNGKey(0))
for label, p in (("at initialization", p0), ("after 2^12 steps of Adam", trained(p0))):
    Bs = (2, 4, 8, 16, 32, 64)
    K, rms, mx = zip(*[statistics(p, B) for B in Bs])
    fit = lambda y: np.polyfit(np.log2(Bs), np.log2(y), 1)[0]
    gauss = fit([r * np.sqrt(2 * np.log(k)) for r, k in zip(rms, K)])
    print(f"{label}: noise rms ~ B^{fit(rms):.2f}, max |g| over the window ~ B^{fit(mx):.2f} "
          f"(Gaussian noise: B^{gauss:.2f})")
