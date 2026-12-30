from __future__ import annotations

from typing import NamedTuple, Optional

import chex
import jax
import jax.numpy as jnp
from optax import tree_utils as otu
from optax._src import base, utils


class ScaleByMomentumState(NamedTuple):
    correction: jax.Array
    mu: base.Updates


def scale_by_momentum(
    b1: float = 0.9,
    b1_mult: float = 1.0,
    mu_dtype: Optional[chex.ArrayDType] = None,
) -> base.GradientTransformation:
    """SGD momentum with Adam-style bias correction."""
    mu_dtype = utils.canonicalize_dtype(mu_dtype)

    def init_fn(params):
        return ScaleByMomentumState(
            correction=jnp.zeros([], jnp.float32),
            mu=otu.tree_zeros_like(params, dtype=mu_dtype),
        )

    def update_fn(updates, state, params=None):
        del params
        # Write momentum as an explicit residual step so solver scan semantics
        # can scale the momentum time constant when the optimizer horizon
        # changes, e.g. fixed-token batch-size scaling.
        alpha = b1_mult * (1.0 - b1)
        mu = jax.tree_util.tree_map(
            lambda g, m: m + alpha * (g - m),
            updates,
            state.mu,
        )
        correction = state.correction + alpha * (1.0 - state.correction)
        mu_hat = jax.tree_util.tree_map(lambda m: m / correction, mu)
        mu = otu.tree_cast(mu, mu_dtype)
        return mu_hat, ScaleByMomentumState(correction=correction, mu=mu)

    return base.GradientTransformation(init_fn, update_fn)


def scale_by_sign_momentum(
    b1: float = 0.9,
    b1_mult: float = 1.0,
    mu_dtype: Optional[chex.ArrayDType] = None,
) -> base.GradientTransformation:
    """Bias-corrected momentum followed by elementwise sign."""
    momentum = scale_by_momentum(
        b1=b1,
        b1_mult=b1_mult,
        mu_dtype=mu_dtype,
    )

    def update_fn(updates, state, params=None):
        updates, state = momentum.update(updates, state, params)
        return jax.tree_util.tree_map(jnp.sign, updates), state

    return base.GradientTransformation(momentum.init, update_fn)
