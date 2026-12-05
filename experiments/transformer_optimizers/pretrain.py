"""python pretrain.py N LOG2LR STEPS OUT.npz: the base model for LoRA, Adam on character-level OpenWebText."""
import sys, warnings
warnings.filterwarnings("ignore")
import jax, jax.numpy as jnp, numpy as np, optax
import tfm
n, log2lr, steps, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
p = {k: jnp.asarray(v) for k, v in tfm.init(n, np.random.default_rng(0), 64).items()}
tx = optax.adam(2.0 ** log2lr)
st = tx.init(p)
loss = lambda p, x: tfm.ce(tfm.forward(p, x[:, :-1]), x[:, 1:])

@jax.jit
def step(p, st, x):
    l, g = jax.value_and_grad(loss)(p, x)
    u, st = tx.update(g, st, p)
    return optax.apply_updates(p, u), st, l
data = tfm.batches(77, 16, 64)
for t in range(steps):
    p, st, l = step(p, st, jnp.asarray(next(data)))
    if (t + 1) % 500 == 0:
        print(t + 1, float(l), flush=True)
vx = jnp.asarray(tfm.val_set())
print("val", float(loss(p, vx)))
np.savez(out, **{k: np.asarray(v) for k, v in p.items()})
