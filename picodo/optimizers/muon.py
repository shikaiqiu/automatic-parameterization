from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

import chex
import jax
import jax.numpy as jnp
from optax import tree_utils as otu
from optax._src import base, numerics, utils


def orthogonalize_via_newton_schulz(
    x: jax.Array,
    ns_coeffs: jax.Array,
    ns_steps: int = 5,
    eps: float = 1e-8,
) -> jax.Array:
    r"""Orthogonalize a matrix with Newton-Schulz iteration."""
    if x.ndim != 2:
        raise ValueError(f"Input must have shape (m, n), got {x.shape}")
    if ns_coeffs.ndim > 2 or ns_coeffs.shape[-1] != 3:
        raise ValueError(
            "Newton-Schulz coefficients must have shape (3,) or (n, 3), "
            f"got {ns_coeffs.shape}"
        )

    def newton_schulz_iterator(mat: jax.Array, coeffs: jax.Array) -> jax.Array:
        gram = mat @ mat.T
        poly = coeffs[1] * gram + coeffs[2] * gram @ gram
        return coeffs[0] * mat + poly @ mat

    transposed = False
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True

    x = x / (jnp.linalg.norm(x) + eps)
    ns_coeffs = ns_coeffs.astype(x.dtype)
    if ns_coeffs.ndim == 1:
        for _ in range(ns_steps):
            x = newton_schulz_iterator(x, ns_coeffs)
    else:
        for coeffs in ns_coeffs:
            x = newton_schulz_iterator(x, coeffs)

    if transposed:
        x = x.T
    return x


def orthogonalize_muon_leaf(
    x: jax.Array,
    ns_coeffs: jax.Array,
    ns_steps: int = 5,
    eps: float = 1e-8,
) -> jax.Array:
    """Apply Muon matrix orthogonalization to a matrix or stack of matrices."""
    if x.ndim < 2:
        return x
    if x.ndim == 2:
        return orthogonalize_via_newton_schulz(x, ns_coeffs, ns_steps, eps)
    fn = lambda mat: orthogonalize_via_newton_schulz(mat, ns_coeffs, ns_steps, eps)
    # Preserve every leading axis in the traced program. Flattening leading
    # axes is numerically equivalent, but it hides structure such as conv
    # kernel-offset axes from the scaling solver.
    for _ in x.shape[:-2]:
        fn = jax.vmap(fn)
    return fn(x)


class MuonState(NamedTuple):
    count: chex.Array
    mu: base.Updates
    ns_coeffs: chex.Array


def scale_by_muon(
    ns_coeffs: Sequence[float] | Sequence[Sequence[float]] = (3.4445, -4.7750, 2.0315),
    ns_steps: int = 5,
    beta: float = 0.95,
    eps: float = 1e-8,
    mu_dtype: Optional[chex.ArrayDType] = None,
    *,
    nesterov: bool = False,
    b1_mult: float = 1.0,
) -> base.GradientTransformation:
    r"""Rescale updates according to the Muon optimizer."""
    mu_dtype = utils.canonicalize_dtype(mu_dtype)

    def init_fn(params):
        return MuonState(
            count=jnp.zeros([], jnp.int32),
            mu=otu.tree_zeros_like(params, dtype=mu_dtype),
            ns_coeffs=jnp.asarray(ns_coeffs),
        )

    def update_fn(updates, state, params=None):
        del params
        alpha = b1_mult * (1.0 - beta)
        mu = jax.tree_util.tree_map(
            lambda g, m: m + alpha * (g - m),
            updates,
            state.mu,
        )
        count_inc = numerics.safe_increment(state.count)
        if nesterov:
            mu_hat = otu.tree_update_moment(updates, mu, beta, 1)
        else:
            mu_hat = mu
        updates = jax.tree_util.tree_map(
            lambda x: orthogonalize_muon_leaf(x, state.ns_coeffs, ns_steps, eps),
            mu_hat,
        )
        mu = otu.tree_cast(mu, mu_dtype)
        return updates, MuonState(
            count=count_inc,
            mu=mu,
            ns_coeffs=state.ns_coeffs,
        )

    return base.GradientTransformation(init_fn, update_fn)


class AdaMuonState(NamedTuple):
    count: chex.Array
    mu: base.Updates
    nu: base.Updates
    ns_coeffs: chex.Array


def scale_by_adamuon(
    ns_coeffs: Sequence[float] | Sequence[Sequence[float]] = (3.4445, -4.7750, 2.0315),
    ns_steps: int = 5,
    beta1: float = 0.95,
    beta2: float = 0.999,
    eps: float = 1e-8,
    adam_eps: float = 1e-8,
    mu_dtype: Optional[chex.ArrayDType] = None,
    *,
    nesterov: bool = False,
    rms_align: bool = False,
) -> base.GradientTransformation:
    """Muon orthogonalization followed by Adam-style second-moment scaling.

    This follows the local hyperparameter-transfer implementation. ``eps`` is
    the Newton-Schulz normalization epsilon; ``adam_eps`` is the denominator
    epsilon for the Adam-style adaptive map and is the one Picodo scales per
    parameter through ``eps_mult``.
    """
    mu_dtype = utils.canonicalize_dtype(mu_dtype)

    def init_fn(params):
        return AdaMuonState(
            count=jnp.zeros([], jnp.int32),
            mu=otu.tree_zeros_like(params, dtype=mu_dtype),
            nu=otu.tree_zeros_like(params, dtype=mu_dtype),
            ns_coeffs=jnp.asarray(ns_coeffs),
        )

    def update_fn(updates, state, params=None):
        del params
        mu = otu.tree_update_moment(updates, state.mu, beta1, 1)
        count_inc = numerics.safe_increment(state.count)
        if nesterov:
            mu_hat = otu.tree_update_moment(updates, mu, beta1, 1)
        else:
            mu_hat = mu

        ortho_updates = jax.tree_util.tree_map(
            lambda x: orthogonalize_muon_leaf(x, state.ns_coeffs, ns_steps, eps),
            mu_hat,
        )
        nu = otu.tree_update_moment(ortho_updates, state.nu, beta2, 2)
        nu_hat = otu.tree_bias_correction(nu, beta2, count_inc)
        updates = jax.tree_util.tree_map(
            lambda o, v: o / (jnp.sqrt(v) + adam_eps),
            ortho_updates,
            nu_hat,
        )
        if rms_align:
            updates = jax.tree_util.tree_map(_rms_align_adamuon_leaf, updates)

        mu = otu.tree_cast(mu, mu_dtype)
        nu = otu.tree_cast(nu, mu_dtype)
        return updates, AdaMuonState(
            count=count_inc,
            mu=mu,
            nu=nu,
            ns_coeffs=state.ns_coeffs,
        )

    return base.GradientTransformation(init_fn, update_fn)


def _rms_align_adamuon_leaf(x: jax.Array) -> jax.Array:
    if x.ndim < 2:
        return x
    scale = jnp.sqrt(jnp.asarray(x.shape[-2] * x.shape[-1], dtype=x.dtype))
    return 0.2 * x / (jnp.sqrt(jnp.sum(x**2)) + 1e-10) * scale
