"""Ground truth for random test intervals, from the trained model's own ODE.

For an interval [r, t] the model makes the one-step jump  z_r = z_t - h u_0(z_t, r, t).
The path the jump should follow is the ODE of the model's own instantaneous velocity
v(z, tau) = u_0(z, tau, tau). Integrating that ODE from t down to r with RK4 gives
  - the reference endpoint z_r^ref, hence the one-step error ||jump - z_r^ref||, and
  - the velocity along the way, hence the ground-truth moments u_k, Legendre
    coefficients c_k, rho_2 and kappa.
The same intervals also store what the trained heads predict (learned rho_2) and the
naive kappa, so compare.py can ask which quantity predicts the error.

Output: <run>/intervals.npz, one entry per test interval.

  python ground_truth.py --run runs/cifar10 --n 2000 --n_ref 16
"""
import argparse

import numpy as np
import torch

import moments as M
from data import load
import debug
from debug import section, show
from nets import load_model


@torch.no_grad()
def rk4(field, z, t, r, n):
    """Integrate dz/dtau = field(z, tau) from tau = t down to tau = r in n RK4 steps.

    t, r have shape (B,). Returns z at r and the velocities at the n+1 grid points,
    ordered from lambda = 0 (at r) to lambda = 1 (at t), shape (n+1, B, ...).
    """
    section("ground_truth.rk4 (first call only)")
    dt = ((t - r) / n).view(-1, 1, 1, 1)
    show("rk4/dt = h / n", dt.flatten(), f"n = {n} steps from t down to r")
    tau, V = t.clone(), []
    for _ in range(n):
        k1 = field(z, tau)
        show("rk4/k1 = v(z, tau) at the start", k1)
        V.append(k1)
        mid, nxt = tau - (t - r) / (2 * n), tau - (t - r) / n
        k2 = field(z - 0.5 * dt * k1, mid)
        k3 = field(z - 0.5 * dt * k2, mid)
        k4 = field(z - dt * k3, nxt)
        z = z - dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        tau = nxt
    V.append(field(z, r))
    show("rk4/tau at the end (= r)", tau)
    if debug.ON:
        show("rk4/V stacked, lambda 0 -> 1", torch.stack(V[::-1]), "(n+1, B, C, H, W)")
    return z, torch.stack(V[::-1])


def random_intervals(n, g, device):
    """t uniform in [0.02, 1], r uniform in [0, t]; 5% are the full jump r = 0, t = 1 used for generation."""
    t = 0.02 + 0.98 * torch.rand(n, device=device, generator=g)
    r = t * torch.rand(n, device=device, generator=g)
    full = torch.rand(n, device=device, generator=g) < 0.05
    return torch.where(full, 0.0, r), torch.where(full, 1.0, t)


@torch.no_grad()
def collect(net, x, n_ref, bs, seed=0):
    g = torch.Generator(device=x.device).manual_seed(seed + 1)
    r, t = random_intervals(len(x), g, x.device)
    eps = torch.randn(x.shape, device=x.device, generator=g)
    field = lambda z, tau: net(z, tau, tau)[:, 0]  # the model's instantaneous velocity
    rows = {}
    for i in range(0, len(x), bs):
        rb, tb = r[i:i + bs], t[i:i + bs]
        z = (1 - tb.view(-1, 1, 1, 1)) * x[i:i + bs] + tb.view(-1, 1, 1, 1) * eps[i:i + bs]
        h = (tb - rb).view(-1, 1, 1, 1)

        section("ground_truth.collect (first batch only)")
        show("gt/x (test images)", x[i:i + bs])
        show("gt/r", rb)
        show("gt/t", tb)
        show("gt/z at time t", z)
        U = net(z, rb, tb)                  # learned moments u_0, u_1, u_2
        C = M.to_legendre(U)
        show("gt/U learned (B, 3, C, H, W)", U)
        show("gt/C learned Legendre coeffs", C, "c = LEGENDRE @ u")
        z_ref, V = rk4(field, z, tb, rb, n_ref)
        U_gt = M.moments_from_profile(V)    # ground-truth moments of the model's own ODE
        C_gt = M.to_legendre(U_gt)
        section("ground_truth.collect, after RK4")
        show("gt/z_ref (RK4 endpoint at r)", z_ref)
        show("gt/U_gt from RK4 profile", U_gt)
        show("gt/C_gt", C_gt)
        if debug.ON:
            show("gt/one-step jump z - h u_0", z - h * U[:, 0], "compare with z_ref")
        for k in range(3 if debug.ON else 0):
            show(f"gt/c{k} size learned vs truth", f"{M.sqnorm(C[:, k]).sqrt().mean().item():.4f} vs "
                                                  f"{M.sqnorm(C_gt[:, k]).sqrt().mean().item():.4f}", "RMS, batch mean")

        new = {
            "h": tb - rb, "t": tb,
            "err": M.sqnorm(z - h * U[:, 0] - z_ref).sqrt(),               # one-step error
            "kappa": M.kappa(U),                                            # naive baseline
            "rho2": M.rho(C),                                               # learned rho_2
            "gt_kappa": M.kappa(U_gt),                                      # ground-truth kappa
            "gt_rho2": M.rho(C_gt),                                         # ground-truth rho_2
        }
        for k in range(3):  # how far each learned quantity is from its ground truth (relative)
            new[f"u{k}_relerr"] = (M.sqnorm(U[:, k] - U_gt[:, k]) / (M.sqnorm(U_gt[:, k]) + 1e-8)).sqrt()
            new[f"c{k}_relerr"] = (M.sqnorm(C[:, k] - C_gt[:, k]) / (M.sqnorm(C_gt[:, k]) + 1e-8)).sqrt()
            new[f"c{k}_size"] = (M.sqnorm(C_gt[:, k]) / (M.sqnorm(C_gt[:, 0]) + 1e-8)).sqrt()  # ||c_k|| / ||c_0||
        for key, val in new.items():
            show(f"gt/row {key}", val, "one number per interval")
            rows.setdefault(key, []).append(val.float().cpu())
    return {key: torch.cat(v).numpy() for key, v in rows.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=2000, help="number of test intervals")
    p.add_argument("--n_ref", type=int, default=16, help="RK4 steps for the ground truth (even)")
    p.add_argument("--bs", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    net, cfg = load_model(a.run)
    x = load(cfg["data"], "test")
    g = torch.Generator(device=x.device).manual_seed(a.seed)
    x = x[torch.randint(0, len(x), (a.n,), device=x.device, generator=g)]
    R = collect(net, x, a.n_ref, a.bs, a.seed)
    np.savez(f"{a.run}/intervals.npz", n_ref=a.n_ref, **R)
    print(f"wrote {a.run}/intervals.npz ({a.n} intervals, {a.n_ref} RK4 steps)")


if __name__ == "__main__":
    main()
