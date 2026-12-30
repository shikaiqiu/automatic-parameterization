from __future__ import annotations

from typing import NamedTuple

import chex
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from optax import tree_utils as otu
from optax._src import base, numerics



def _matrix_slices(m: int, n: int, block_size: int) -> tuple[list[slice], list[slice]]:
    if block_size <= 0 or (m <= block_size and n <= block_size):
        return [slice(0, m)], [slice(0, n)]

    def make(dim: int) -> list[slice]:
        if dim <= block_size:
            return [slice(0, dim)]
        return [slice(start, min(start + block_size, dim)) for start in range(0, dim, block_size)]

    return make(m), make(n)


def _block_meta(shape: tuple[int, ...], block_size: int) -> tuple[list[slice], list[slice], int, int, int]:
    m, n = int(shape[-2]), int(shape[-1])
    row_slices, col_slices = _matrix_slices(m, n, block_size)
    row_block = max(rs.stop - rs.start for rs in row_slices)
    col_block = max(cs.stop - cs.start for cs in col_slices)
    num_blocks = len(row_slices) * len(col_slices)
    return row_slices, col_slices, row_block, col_block, num_blocks


def _stack_blocks_2d(
    x: jax.Array,
    row_slices: list[slice],
    col_slices: list[slice],
    row_block: int,
    col_block: int,
) -> jax.Array:
    blocks = []
    for rs in row_slices:
        for cs in col_slices:
            block = x[rs, cs]
            row_pad = row_block - (rs.stop - rs.start)
            col_pad = col_block - (cs.stop - cs.start)
            blocks.append(jnp.pad(block, ((0, row_pad), (0, col_pad))))
    return jnp.stack(blocks, axis=0)


def _merge_blocks_2d(
    blocks: jax.Array,
    shape: tuple[int, int],
    row_slices: list[slice],
    col_slices: list[slice],
) -> jax.Array:
    out = jnp.zeros(shape, dtype=blocks.dtype)
    idx = 0
    for rs in row_slices:
        for cs in col_slices:
            rows = rs.stop - rs.start
            cols = cs.stop - cs.start
            out = out.at[rs, cs].set(blocks[idx, :rows, :cols])
            idx += 1
    return out


def _map_matrix_stack(fn, *args):
    """Apply a 2D-matrix function independently over all leading axes."""
    first = next(arg for arg in args if arg is not None)
    if first.ndim == 2:
        return fn(*args)
    in_axes = tuple(0 if arg is not None else None for arg in args)
    return jax.vmap(lambda *xs: _map_matrix_stack(fn, *xs), in_axes=in_axes)(*args)


def _inverse_power_from_eigh(mat: jax.Array, power: float, eps: jax.Array, rel_eps: bool) -> jax.Array:
    eigval, eigvec = jnp.linalg.eigh(mat)
    eps = jnp.asarray(eps, dtype=mat.dtype)
    if rel_eps:
        eps = eps * jnp.max(jnp.abs(eigval))
    inv = (eigval + eps) ** (-power)
    return (eigvec * inv[..., None, :]) @ jnp.swapaxes(eigvec, -1, -2)


def _eigh_basis(mat: jax.Array, eps: jax.Array, rel_eps: bool) -> jax.Array:
    eps = jnp.asarray(eps, dtype=mat.dtype)
    if rel_eps:
        eigval, _ = jnp.linalg.eigh(mat)
        eps = eps * jnp.max(jnp.abs(eigval))
    eye = jnp.broadcast_to(jnp.eye(mat.shape[-1], dtype=mat.dtype), mat.shape)
    _, eigvec = jnp.linalg.eigh(mat + eps * eye)
    return eigvec


class ShampooState(NamedTuple):
    count: chex.Array
    mu: base.Updates
    left: base.Updates
    right: base.Updates


def scale_by_shampoo(
    *,
    b1: float = 0.9,
    b2: float = 0.95,
    matrix_eps: float = 1e-5,
    freq: int = 1,
    kl: float = 0.25,
    kr: float = 0.25,
    rel_eps: bool = True,
    block_size: int = 0,
    max_precond_dim: int = 10000,
    eigh: bool = True,
) -> base.GradientTransformation:
    """Shampoo preconditioner for matrix leaves.

    The implementation intentionally omits grafting and recomputes the
    preconditioner every step. `freq` and non-eigh inverse roots are rejected
    rather than silently tracing a different optimizer through the solver.
    """
    if freq != 1:
        raise NotImplementedError("Picodo Shampoo currently supports opt.freq=1")
    if not eigh:
        raise NotImplementedError("Picodo Shampoo currently supports eigh=True")

    def _init_leaf(param: jax.Array):
        if param.ndim < 2:
            return jnp.zeros_like(param), jnp.zeros_like(param)
        m, n = int(param.shape[-2]), int(param.shape[-1])
        if m > max_precond_dim or n > max_precond_dim:
            raise NotImplementedError("One-sided/disabled Shampoo preconditioning is not yet supported")
        _, _, row_block, col_block, num_blocks = _block_meta(param.shape, block_size)
        leading = tuple(param.shape[:-2])
        left = jnp.zeros((*leading, num_blocks, row_block, row_block), dtype=param.dtype)
        right = jnp.zeros((*leading, num_blocks, col_block, col_block), dtype=param.dtype)
        return left, right

    def init_fn(params):
        packed = jtu.tree_map(_init_leaf, params)
        is_pair = lambda x: isinstance(x, tuple) and len(x) == 2
        left = jtu.tree_map(lambda x: x[0], packed, is_leaf=is_pair)
        right = jtu.tree_map(lambda x: x[1], packed, is_leaf=is_pair)
        return ShampooState(
            count=jnp.zeros([], jnp.int32),
            mu=otu.tree_zeros_like(params),
            left=left,
            right=right,
        )

    def update_fn(updates, state: ShampooState, params=None):
        del params
        count_inc = numerics.safe_increment(state.count)
        mu = otu.tree_update_moment(updates, state.mu, b1, 1)
        mu_hat = otu.tree_bias_correction(mu, b1, count_inc)
        stat_correction = 1.0 - b2 ** count_inc

        def _update_2d(g, m, left, right):
            row_slices, col_slices, row_block, col_block, _ = _block_meta(g.shape, block_size)
            if len(row_slices) == 1 and len(col_slices) == 1:
                g_t = jnp.swapaxes(g, -1, -2)
                left = b2 * left[..., 0, :, :] + (1.0 - b2) * (g @ g_t)
                right = b2 * right[..., 0, :, :] + (1.0 - b2) * (g_t @ g)
                left_hat = left / stat_correction.astype(left.dtype)
                right_hat = right / stat_correction.astype(right.dtype)
                left_inv = _inverse_power_from_eigh(left_hat, kl, matrix_eps, rel_eps)
                right_inv = _inverse_power_from_eigh(right_hat, kr, matrix_eps, rel_eps)
                out = left_inv @ m @ right_inv
                return out, left[..., None, :, :], right[..., None, :, :]

            g_blocks = _stack_blocks_2d(g, row_slices, col_slices, row_block, col_block)
            m_blocks = _stack_blocks_2d(m, row_slices, col_slices, row_block, col_block)
            g_t = jnp.swapaxes(g_blocks, -1, -2)
            left = b2 * left + (1.0 - b2) * (g_blocks @ g_t)
            right = b2 * right + (1.0 - b2) * (g_t @ g_blocks)
            left_hat = left / stat_correction.astype(left.dtype)
            right_hat = right / stat_correction.astype(right.dtype)
            left_inv = jax.vmap(lambda x: _inverse_power_from_eigh(x, kl, matrix_eps, rel_eps))(left_hat)
            right_inv = jax.vmap(lambda x: _inverse_power_from_eigh(x, kr, matrix_eps, rel_eps))(right_hat)
            out_blocks = left_inv @ m_blocks @ right_inv
            return _merge_blocks_2d(out_blocks, g.shape, row_slices, col_slices), left, right

        def _update_leaf(g, m, left, right):
            if g.ndim < 2:
                return m, left, right
            return _map_matrix_stack(_update_2d, g, m, left, right)

        packed = jtu.tree_map(_update_leaf, updates, mu_hat, state.left, state.right)
        is_triple = lambda x: isinstance(x, tuple) and len(x) == 3
        out = jtu.tree_map(lambda x: x[0], packed, is_leaf=is_triple)
        left = jtu.tree_map(lambda x: x[1], packed, is_leaf=is_triple)
        right = jtu.tree_map(lambda x: x[2], packed, is_leaf=is_triple)
        return out, ShampooState(count=count_inc, mu=mu, left=left, right=right)

    return base.GradientTransformation(init_fn, update_fn)


class SOAPState(NamedTuple):
    count: chex.Array
    mu: base.Updates
    nu: base.Updates
    left: base.Updates
    right: base.Updates


def scale_by_soap(
    *,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    matrix_eps: float = 1e-10,
    freq: int = 1,
    rel_eps: bool = False,
    block_size: int = 0,
    max_precond_dim: int = 10000,
    eigh: bool = True,
    eigh_warmup_steps: int = 50,
) -> base.GradientTransformation:
    """SOAP optimizer without grafting.

    SOAP is implemented as Adam in the current Shampoo eigenbasis. The released
    OpenWebText sweep uses `eigh=True`; QR warmup is intentionally not included
    in this first Picodo implementation.
    """
    del eigh_warmup_steps
    if freq != 1:
        raise NotImplementedError("Picodo SOAP currently supports opt.freq=1")
    if not eigh:
        raise NotImplementedError("Picodo SOAP currently supports eigh=True")
    if rel_eps:
        raise NotImplementedError("Picodo SOAP currently supports rel_eps=False")

    def _init_leaf(param: jax.Array):
        if param.ndim < 2:
            return jnp.zeros_like(param), jnp.zeros_like(param), jnp.zeros_like(param)
        m, n = int(param.shape[-2]), int(param.shape[-1])
        if m > max_precond_dim or n > max_precond_dim:
            raise NotImplementedError("One-sided/disabled SOAP preconditioning is not yet supported")
        _, _, row_block, col_block, num_blocks = _block_meta(param.shape, block_size)
        leading = tuple(param.shape[:-2])
        left = jnp.zeros((*leading, num_blocks, row_block, row_block), dtype=param.dtype)
        right = jnp.zeros((*leading, num_blocks, col_block, col_block), dtype=param.dtype)
        nu = jnp.zeros((*leading, num_blocks, row_block, col_block), dtype=param.dtype)
        return left, right, nu

    def init_fn(params):
        packed = jtu.tree_map(_init_leaf, params)
        is_triple = lambda x: isinstance(x, tuple) and len(x) == 3
        left = jtu.tree_map(lambda x: x[0], packed, is_leaf=is_triple)
        right = jtu.tree_map(lambda x: x[1], packed, is_leaf=is_triple)
        nu = jtu.tree_map(lambda x: x[2], packed, is_leaf=is_triple)
        return SOAPState(
            count=jnp.zeros([], jnp.int32),
            mu=otu.tree_zeros_like(params),
            nu=nu,
            left=left,
            right=right,
        )

    def update_fn(updates, state: SOAPState, params=None):
        del params
        count_inc = numerics.safe_increment(state.count)
        mu = otu.tree_update_moment(updates, state.mu, b1, 1)
        bc1 = 1.0 - b1 ** count_inc
        bc2 = 1.0 - b2 ** count_inc

        def _update_2d(g, m, nu, left, right):
            row_slices, col_slices, row_block, col_block, _ = _block_meta(g.shape, block_size)
            if len(row_slices) == 1 and len(col_slices) == 1:
                g_t = jnp.swapaxes(g, -1, -2)
                left = b2 * left[..., 0, :, :] + (1.0 - b2) * (g @ g_t)
                right = b2 * right[..., 0, :, :] + (1.0 - b2) * (g_t @ g)
                left_hat = left / bc2.astype(left.dtype)
                right_hat = right / bc2.astype(right.dtype)
                left_q = _eigh_basis(left_hat, matrix_eps, rel_eps)
                right_q = _eigh_basis(right_hat, matrix_eps, rel_eps)
                left_q_t = jnp.swapaxes(left_q, -1, -2)
                g_proj = left_q_t @ g @ right_q
                nu = b2 * nu[..., 0, :, :] + (1.0 - b2) * (g_proj ** 2)
                m_proj = left_q_t @ m @ right_q
                update_proj = (m_proj / bc1.astype(m_proj.dtype)) / (
                    jnp.sqrt(nu / bc2.astype(nu.dtype)) + jnp.asarray(eps, dtype=nu.dtype)
                )
                out = left_q @ update_proj @ jnp.swapaxes(right_q, -1, -2)
                return out, nu[..., None, :, :], left[..., None, :, :], right[..., None, :, :]

            g_blocks = _stack_blocks_2d(g, row_slices, col_slices, row_block, col_block)
            m_blocks = _stack_blocks_2d(m, row_slices, col_slices, row_block, col_block)
            g_t = jnp.swapaxes(g_blocks, -1, -2)
            left = b2 * left + (1.0 - b2) * (g_blocks @ g_t)
            right = b2 * right + (1.0 - b2) * (g_t @ g_blocks)
            left_hat = left / bc2.astype(left.dtype)
            right_hat = right / bc2.astype(right.dtype)
            left_q = jax.vmap(lambda x: _eigh_basis(x, matrix_eps, rel_eps))(left_hat)
            right_q = jax.vmap(lambda x: _eigh_basis(x, matrix_eps, rel_eps))(right_hat)
            left_q_t = jnp.swapaxes(left_q, -1, -2)
            g_proj = left_q_t @ g_blocks @ right_q
            nu = b2 * nu + (1.0 - b2) * (g_proj ** 2)
            m_proj = left_q_t @ m_blocks @ right_q
            update_proj = (m_proj / bc1.astype(m_proj.dtype)) / (
                jnp.sqrt(nu / bc2.astype(nu.dtype)) + jnp.asarray(eps, dtype=nu.dtype)
            )
            out_blocks = left_q @ update_proj @ jnp.swapaxes(right_q, -1, -2)
            return _merge_blocks_2d(out_blocks, g.shape, row_slices, col_slices), nu, left, right

        def _update_leaf(g, m, nu, left, right):
            if g.ndim < 2:
                return m, nu, left, right
            return _map_matrix_stack(_update_2d, g, m, nu, left, right)

        packed = jtu.tree_map(_update_leaf, updates, mu, state.nu, state.left, state.right)
        is_quad = lambda x: isinstance(x, tuple) and len(x) == 4
        out = jtu.tree_map(lambda x: x[0], packed, is_leaf=is_quad)
        nu = jtu.tree_map(lambda x: x[1], packed, is_leaf=is_quad)
        left = jtu.tree_map(lambda x: x[2], packed, is_leaf=is_quad)
        right = jtu.tree_map(lambda x: x[3], packed, is_leaf=is_quad)
        return out, SOAPState(count=count_inc, mu=mu, nu=nu, left=left, right=right)

    return base.GradientTransformation(init_fn, update_fn)
