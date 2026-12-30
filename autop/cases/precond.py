"""Matrix-preconditioned optimizers: Shampoo and SOAP on a 3-layer MLP (width n).

Shampoo (Gupta et al. 2018) keeps L and R, moving averages of G G^T and G^T G for each matrix,
and updates with (L + eps I)^(-1/4) G (R + eps I)^(-1/4). SOAP (Vyas et al. 2024) runs Adam in the
eigenbasis of L and R. Both compute matrix functions through an eigendecomposition, as practical
implementations do. A vector (the readout) is a 1 x n matrix. The known answers are muP for these
optimizers, derived by hand in Qiu et al. (2025, Table 1, unblocked, e_L = e_R = 1/4 for Shampoo):
learning rate (fan_out / fan_in)^(1/2) for both, Shampoo's epsilon at the preconditioner's
eigenvalue |delta|^2 |x|^2, SOAP's epsilon at the rotated gradient's entry |delta| |x|.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .mlp import train


def _inv_root(A, eps, p):
    """(A + eps I)^(-1/p) for a symmetric positive semidefinite A, through its eigendecomposition
    (eigenvalues clipped at zero, as rounding can make the near-null ones slightly negative)."""
    w, V = jnp.linalg.eigh(A)
    return (V * ((jnp.maximum(w, 0.0) + eps) ** (-1.0 / p))[None, :]) @ V.T


def precond_update(opt, p, g, state, hp, t, b1=0.9, b2=0.95):
    """One step of Shampoo or SOAP on every parameter (vectors as 1 x n matrices)."""
    new_p, new_s = {}, {}
    for k in p:
        G = g[k] if g[k].ndim == 2 else g[k][None, :]
        L, R, m, v = state[k]
        L = b2 * L + (1 - b2) * G @ G.T
        R = b2 * R + (1 - b2) * G.T @ G
        eps = hp["eps"][k]
        # the preconditioners are not differentiated through (an eigendecomposition's derivative
        # divides by eigenvalue gaps, infinite on the degenerate bulk of zeros), so the learned
        # change holds them fixed, as an implementation that never differentiates them does
        Ls, Rs = jax.lax.stop_gradient(L), jax.lax.stop_gradient(R)
        if opt == "shampoo":
            U = _inv_root(Ls, eps, 4.0) @ G @ _inv_root(Rs, eps, 4.0)
        else:
            # SOAP: Adam in the eigenbasis of L and R (momentum kept in the original basis)
            _, QL = jnp.linalg.eigh(Ls)
            _, QR = jnp.linalg.eigh(Rs)
            m = b1 * m + (1 - b1) * G
            Gr = QL.T @ G @ QR
            mr = QL.T @ m @ QR
            v = b2 * v + (1 - b2) * Gr ** 2
            U = QL @ (mr / (jnp.sqrt(v) + eps)) @ QR.T
        U = U if g[k].ndim == 2 else U[0]
        new_p[k] = p[k] - hp["lr"][k] * U
        new_s[k] = (L, R, m, v)
    return new_p, new_s


def make(opt="shampoo", d_in=8, B=4):
    """3-layer relu MLP of width n trained with Shampoo or SOAP: W0 (n x d_in), W1 (n x n), wout (n)."""

    def program_at(sizes):
        n = sizes["width"]
        rng = np.random.default_rng(0)
        params = {"W0": rng.standard_normal((n, d_in)).astype(np.float32),
                  "W1": rng.standard_normal((n, n)).astype(np.float32),
                  "wout": rng.standard_normal((n,)).astype(np.float32)}
        drng = np.random.default_rng(1)
        data = {"x": drng.standard_normal((B, d_in)).astype(np.float32),
                "y": drng.standard_normal((B,)).astype(np.float32)}
        hp = {"lr": {k: np.float32(1e-2) for k in params}, "eps": {k: np.float32(1e-6) for k in params}}

        def fn(params, data, hp):
            def loss(p):
                h = jax.nn.relu(data["x"] @ p["W0"].T)
                h = jax.nn.relu(h @ p["W1"].T)
                return jnp.mean((h @ p["wout"] - data["y"]) ** 2)

            return loss(train(loss, params, opt, hp))

        return fn, (params, data, hp)

    return program_at


def expected(opt="shampoo"):
    """Exponents in n: muP inits; learning rate (fan_out / fan_in)^(1/2); epsilon at the
    preconditioner's eigenvalue (Shampoo) or the rotated gradient's entry (SOAP)."""
    e = {"init:W0": 0.0, "init:W1": -0.5, "init:wout": -1.0,
         "hp:lr/W0": 0.5, "hp:lr/W1": 0.0, "hp:lr/wout": -0.5}
    if opt == "shampoo":
        e.update({"hp:eps/W0": -1.0, "hp:eps/W1": 0.0, "hp:eps/wout": 1.0})
    else:
        e.update({"hp:eps/W0": -0.5, "hp:eps/W1": 0.0, "hp:eps/wout": 0.5})
    return e
