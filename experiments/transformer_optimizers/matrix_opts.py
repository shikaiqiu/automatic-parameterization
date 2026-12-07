"""Matrix optimizers as optax transformations of one weight matrix (rows: outputs), for tfm.OPTS.

shampoo    Gupta et al. (2018): L and R, moving averages of G G^T and G^T G, and the update
           (L + eps I)^(-1/4) G (R + eps I)^(-1/4), with momentum on the preconditioned gradient.
soap       Vyas et al. (2024): Adam in the eigenbasis of L and R.
normuon    Li et al. (2025), Algorithm 1: Muon's orthogonalized momentum O, divided row by row by the root of a
           moving average of each row's mean square of O, then rescaled to an RMS of 0.2.
hyperball  Wen et al. (2026): around a base optimizer's update u, W <- R normalize(W - lr R normalize(u)), with
           the radius R of the matrix as a hyperparameter (the paper sets it to the initial Frobenius norm).

Shampoo and SOAP compute their matrix functions through an eigendecomposition, as autop/cases/precond.py does, and
do not differentiate through the preconditioners. Their `update` takes `refresh`: the eigendecompositions are
recomputed where it is true (every step by default) and kept from the last refresh otherwise, as practical
implementations do every few steps. Pass it through optax.multi_transform as an extra argument.
"""
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from optax.contrib import _muon


def _lr_at(lr, count):
    return lr(count) if callable(lr) else lr


def _per_matrix(init, update):
    """The transformation that applies init and update to every matrix of a tree (optax.multi_transform hands each
    transformation the whole tree, with the parameters of the others masked out)."""
    def init_fn(params):
        return jax.tree.map(init, params)

    def update_fn(updates, state, params=None, **extra):
        out = jax.tree.map(lambda g, s, p: update(g, s, p, **extra), updates, state, params)
        return jax.tree.map(lambda g, o: o[0], updates, out), jax.tree.map(lambda g, o: o[1], updates, out)
    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def _refreshed(refresh, compute, kept):
    """compute() where refresh is true, kept otherwise (a Python bool decides at trace time)."""
    if isinstance(refresh, bool):
        return compute() if refresh else kept
    return jax.lax.cond(refresh, compute, lambda: kept)


def _inv_root(A, eps, p):
    """(A + eps I)^(-1/p) for a symmetric positive semidefinite A (eigenvalues clipped at zero)."""
    w, V = jnp.linalg.eigh(A)
    return (V * ((jnp.maximum(w, 0.0) + eps) ** (-1.0 / p))[None, :]) @ V.T


class ShampooState(NamedTuple):
    count: Any
    L: Any
    R: Any
    PL: Any      # (L + eps I)^(-1/4) and (R + eps I)^(-1/4) at the last refresh
    PR: Any
    m: Any


def shampoo(lr, eps, b1=0.9, b2=0.95):
    def init(p):
        a, b = p.shape
        return ShampooState(jnp.zeros([], jnp.int32), jnp.zeros((a, a), p.dtype), jnp.zeros((b, b), p.dtype),
                            jnp.eye(a, dtype=p.dtype), jnp.eye(b, dtype=p.dtype), jnp.zeros_like(p))

    def update(g, s, params=None, refresh=True, **_):
        L = b2 * s.L + (1 - b2) * g @ g.T
        R = b2 * s.R + (1 - b2) * g.T @ g
        Ls, Rs = jax.lax.stop_gradient(L), jax.lax.stop_gradient(R)
        PL, PR = _refreshed(refresh, lambda: (_inv_root(Ls, eps, 4.0), _inv_root(Rs, eps, 4.0)), (s.PL, s.PR))
        m = b1 * s.m + (1 - b1) * (PL @ g @ PR)
        return -_lr_at(lr, s.count) * m, ShampooState(s.count + 1, L, R, PL, PR, m)
    return _per_matrix(init, update)


class SoapState(NamedTuple):
    count: Any
    L: Any
    R: Any
    QL: Any      # the eigenvectors of L and R at the last refresh
    QR: Any
    m: Any
    v: Any


def soap(lr, eps, b1=0.9, b2=0.95):
    def init(p):
        a, b = p.shape
        return SoapState(jnp.zeros([], jnp.int32), jnp.zeros((a, a), p.dtype), jnp.zeros((b, b), p.dtype),
                         jnp.eye(a, dtype=p.dtype), jnp.eye(b, dtype=p.dtype), jnp.zeros_like(p), jnp.zeros_like(p))

    def update(g, s, params=None, refresh=True, **_):
        L = b2 * s.L + (1 - b2) * g @ g.T
        R = b2 * s.R + (1 - b2) * g.T @ g
        Ls, Rs = jax.lax.stop_gradient(L), jax.lax.stop_gradient(R)
        QL, QR = _refreshed(refresh, lambda: (jnp.linalg.eigh(Ls)[1], jnp.linalg.eigh(Rs)[1]), (s.QL, s.QR))
        m = b1 * s.m + (1 - b1) * g                     # the momentum stays in the original basis
        gr, mr = QL.T @ g @ QR, QL.T @ m @ QR
        v = b2 * s.v + (1 - b2) * gr ** 2
        u = QL @ (mr / (jnp.sqrt(v) + eps)) @ QR.T
        return -_lr_at(lr, s.count) * u, SoapState(s.count + 1, L, R, QL, QR, m, v)
    return _per_matrix(init, update)


class NorMuonState(NamedTuple):
    count: Any
    m: Any
    v: Any       # one second moment per row (neuron)


def normuon(lr, eps, b1=0.95, b2=0.95, ns_coeffs=(3.4445, -4.775, 2.0315), ns_steps=5):
    coeffs = jnp.asarray(ns_coeffs)

    def init(p):
        return NorMuonState(jnp.zeros([], jnp.int32), jnp.zeros_like(p), jnp.zeros((p.shape[0],), p.dtype))

    def update(g, s, params=None, **_):
        m = b1 * s.m + (1 - b1) * g
        o = _muon.orthogonalize_via_newton_schulz(m, coeffs, ns_steps)
        v = b2 * s.v + (1 - b2) * jnp.mean(o * o, axis=1)
        o_hat = o / (jnp.sqrt(v)[:, None] + eps)
        scale = 0.2 * (o.shape[0] * o.shape[1]) ** 0.5 / jnp.linalg.norm(o_hat)
        return -_lr_at(lr, s.count) * scale * o_hat, NorMuonState(s.count + 1, m, v)
    return _per_matrix(init, update)


def hyperball(lr, radius, base):
    """base: an optax transformation that gives the update direction u (optax.scale_by_adam, scale_by_muon)."""
    def init(p):
        return jnp.zeros([], jnp.int32), base.init(p)

    def update(g, s, params=None, **_):
        count, bs = s
        u, bs = base.update(g, bs, params)
        w = params - _lr_at(lr, count) * radius * u / jnp.linalg.norm(u)
        return radius * w / jnp.linalg.norm(w) - params, (count + 1, bs)
    return _per_matrix(init, update)
