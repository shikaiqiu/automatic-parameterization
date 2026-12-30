"""optax.contrib's optimizers on a 3-layer ReLU MLP over the width, as the library ships them: per parameter (one
instance per parameter through optax.multi_transform, each with its own hyperparameters) or global (one instance
for every parameter, its hyperparameters shared, as the optimizer is usually run). The hyperparameters AutoP solves
for are every parameter's initialization scale and the scalars listed in HP for the optimizer, everything else at
optax's defaults."""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import optax.contrib as oc

from autop.cases.optzoo import _mlp3

# each optimizer: its scalar hyperparameters (name -> the value the program is written with) and the optax
# transformation given them. Parameter-free optimizers keep a learning-rate multiplier of one and expose the scalar
# that sets their first step (DoG's relative initial distance, D-Adaptation's and Mechanic's initial estimates).
HP = {
    "dog": ({"lr": 1.0, "r": 1e-4}, lambda h: oc.dog(h["lr"], init_step=("heuristic", h["r"]))),
    "dowg": ({"lr": 1.0, "d2": 1e-6}, lambda h: oc.dowg(h["lr"], init_estim_sq_dist=h["d2"])),
    "cocob": ({"alpha": 100.0, "eps": 1e-8}, lambda h: oc.cocob(1.0, alpha=h["alpha"], eps=h["eps"])),
    "dadapt_adamw": ({"lr": 1.0, "d0": 1e-6, "eps": 1e-8},
                     lambda h: oc.dadapt_adamw(h["lr"], estim_lr0=h["d0"], eps=h["eps"])),
    "prodigy": ({"lr": 1.0, "d0": 1e-6, "eps": 1e-8},
                lambda h: oc.prodigy(h["lr"], estim_lr0=h["d0"], eps=h["eps"])),
    "mechanic": ({"lr": 1e-2, "s0": 1e-6, "eps": 1e-8},
                 lambda h: oc.mechanize(optax.adam(h["lr"]), s_init=h["s0"], eps=h["eps"])),
    "madgrad": ({"lr": 1e-2, "eps": 1e-6}, lambda h: oc.madgrad(h["lr"], eps=h["eps"])),
    "momo": ({"lr": 1.0}, lambda h: oc.momo(h["lr"])),
    "momo_adam": ({"lr": 1e-2, "eps": 1e-8}, lambda h: oc.momo_adam(h["lr"], eps=h["eps"])),
    "acprop": ({"lr": 1e-2, "eps": 1e-16}, lambda h: oc.acprop(h["lr"], eps=h["eps"])),
    "ademamix_s": ({"lr": 1e-2, "eps": 1e-8}, lambda h: oc.simplified_ademamix(h["lr"], eps=h["eps"])),
    "sfsgd": ({"lr": 1e-2}, lambda h: oc.schedule_free_sgd(h["lr"])),
}


def make(name, glob=False, steps=4):
    """program_at for optimizer name, one instance per parameter (glob=False) or one for all (glob=True)."""
    defaults, build = HP[name]

    def program_at(sizes):
        params, data = _mlp3(sizes["width"])
        hp = ({h: np.float32(v) for h, v in defaults.items()} if glob else
              {h: {k: np.float32(v) for k in params} for h, v in defaults.items()})

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

            if glob:
                tx = optax.with_extra_args_support(build(hp))
            else:
                tx = optax.multi_transform({k: optax.with_extra_args_support(build({h: hp[h][k] for h in hp}))
                                            for k in params}, {k: k for k in params})

            def step(carry, _):
                p, st = carry
                val, g = jax.value_and_grad(loss)(p)
                u, st = tx.update(g, st, p, value=val, grad=g, value_fn=loss)
                return (optax.apply_updates(p, u), st), None
            (p, _), _ = jax.lax.scan(step, (params, tx.init(params)), jnp.arange(steps))
            return loss(p)
        return fn, (params, data, hp)
    return program_at
