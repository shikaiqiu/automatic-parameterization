from __future__ import annotations

from typing import NamedTuple, Optional

import chex
import jax
import jax.numpy as jnp
from optax import tree_utils as otu
from optax._src import base, utils


class ScaleByAdamResidualState(NamedTuple):
    mu_correction: jax.Array
    nu_correction: jax.Array
    mu: base.Updates
    nu: base.Updates


def scale_by_adam_residual(
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    eps_root: float = 0.0,
    mu_dtype: Optional[chex.ArrayDType] = None,
    *,
    b1_mult: float = 1.0,
    b2_mult: float = 1.0,
) -> base.GradientTransformation:
    """Adam with residual-form moment updates and bias correction.

    This is equivalent to Optax Adam when the multipliers are one. The residual
    form exposes the moment relaxation rates to scan-based batch-size scaling:
    ``mu <- mu + b1_mult * (1-b1) * (g - mu)`` and similarly for ``nu``.
    """
    mu_dtype = utils.canonicalize_dtype(mu_dtype)

    def init_fn(params):
        return ScaleByAdamResidualState(
            mu_correction=jnp.zeros([], jnp.float32),
            nu_correction=jnp.zeros([], jnp.float32),
            mu=otu.tree_zeros_like(params, dtype=mu_dtype),
            nu=otu.tree_zeros_like(params),
        )

    def update_fn(updates, state, params=None):
        del params
        alpha1 = b1_mult * (1.0 - b1)
        alpha2 = b2_mult * (1.0 - b2)
        mu = jax.tree_util.tree_map(
            lambda g, m: m + alpha1 * (g - m),
            updates,
            state.mu,
        )
        nu = jax.tree_util.tree_map(
            lambda g, v: v + alpha2 * (g * g - v),
            updates,
            state.nu,
        )
        mu_correction = state.mu_correction + alpha1 * (1.0 - state.mu_correction)
        nu_correction = state.nu_correction + alpha2 * (1.0 - state.nu_correction)
        mu_hat = jax.tree_util.tree_map(lambda m: m / mu_correction, mu)
        nu_hat = jax.tree_util.tree_map(lambda v: v / nu_correction, nu)
        adam_updates = jax.tree_util.tree_map(
            lambda m, v: m / (jnp.sqrt(v + eps_root) + eps),
            mu_hat,
            nu_hat,
        )
        mu = otu.tree_cast(mu, mu_dtype)
        return adam_updates, ScaleByAdamResidualState(
            mu_correction=mu_correction,
            nu_correction=nu_correction,
            mu=mu,
            nu=nu,
        )

    return base.GradientTransformation(init_fn, update_fn)
