"""Temporal moments -> Legendre coefficients -> complexity ratio rho_2 (paper Sections 3-5).

Moments are stored as U with shape (B, 3, C, H, W): U[:, k] is u_k for k = 0, 1, 2.
Norms are mean squares over all pixels, so values are comparable across datasets.
"""
import torch

from debug import show

# Legendre coefficients from moments, c = LEGENDRE @ u (paper eq. c-from-u):
#   c_0 = u_0,  c_1 = 3 (2 u_1 - u_0),  c_2 = 5 (6 u_2 - 6 u_1 + u_0)
LEGENDRE = torch.tensor([[1.0, 0.0, 0.0],
                         [-3.0, 6.0, 0.0],
                         [5.0, -30.0, 30.0]])


def sqnorm(x):
    """Mean square over everything except the batch dimension."""
    return x.flatten(1).pow(2).mean(1)


def to_legendre(U):
    return torch.einsum("kj,bj...->bk...", LEGENDRE.to(U), U)


def energies(C):
    """Energy of each Legendre order, ||c_k||^2 / (2k+1), shape (B, 3)."""
    return torch.stack([sqnorm(C[:, k]) / (2 * k + 1) for k in range(C.shape[1])], 1)


def rho(C, eps=1e-8):
    """rho_2: share of the energy not explained by the average velocity (paper eq. rho)."""
    E = energies(C)
    show("moments/energies E_k (B, 3)", E, "||c_k||^2 / (2k+1)")
    return E[:, 1:].sum(1) / (E.sum(1) + eps)


def kappa(U, eps=1e-3):
    """Naive baseline (paper eq. kappa): deviations from the constant-velocity values u_k = u_0/(k+1)."""
    e1 = sqnorm(U[:, 1] - U[:, 0] / 2).sqrt()
    e2 = sqnorm(U[:, 2] - U[:, 0] / 3).sqrt()
    return (e1 + e2) / (sqnorm(U[:, 0]).sqrt() + eps)


def simpson_weights(n, like):
    """Weights of Simpson's rule on lambda = 0, 1/n, ..., 1 (n even): 1 4 2 4 ... 2 4 1, divided by 3n."""
    assert n % 2 == 0, "Simpson's rule needs an even number of intervals"
    w = torch.ones(n + 1, dtype=like.dtype, device=like.device)
    w[1:-1:2], w[2:-1:2] = 4, 2
    return w / (3 * n)


def moments_from_profile(V):
    """u_k = int_0^1 lambda^k v(lambda) dlambda (paper eq. moments) for k = 0, 1, 2.

    V: velocities at lambda = 0, 1/n, ..., 1, shape (n+1, B, C, H, W). Returns (B, 3, C, H, W).
    """
    n = V.shape[0] - 1
    lam = torch.linspace(0, 1, n + 1, dtype=V.dtype, device=V.device)
    w = simpson_weights(n, V)
    show("moments/lambda grid", lam)
    show("moments/Simpson weights (sum 1)", w)
    shape = (n + 1,) + (1,) * (V.dim() - 1)
    return torch.stack([((w * lam**k).view(shape) * V).sum(0) for k in range(3)], 1)
