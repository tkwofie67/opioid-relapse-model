"""Opioid addiction and recovery model with contact-driven relapse.

State y = (S, P, A, R); rates are per month. Names follow the manuscript:
a_xy = alpha_xy, b_xy = beta_xy, mu_x = removal rate, sigma = rho_s * beta_sr.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

BASE = dict(Lam=2000.0, mu_s=1.11e-3, mu_p=1.3e-3, mu_a=2.5e-3, mu_r=1.5e-3,
            a_ar=0.3, a_ra=0.2, a_rs=0.05, a_sp=0.05, a_ps=0.8,
            b_pa=2e-8, a_pa=0.0, b_sa=0.0, b_ra=0.0, sigma=0.0)


def rhs(t, y, p):
    S, P, A, R = y
    new = p["b_sa"] * S * A / (1 + p["sigma"] * S * R)
    prog = p["b_pa"] * A * P
    rel = p["b_ra"] * R * A
    return np.array([
        p["Lam"] - (p["a_sp"] + p["mu_s"]) * S - new + p["a_ps"] * P + p["a_rs"] * R,
        p["a_sp"] * S - prog - (p["a_ps"] + p["a_pa"] + p["mu_p"]) * P,
        p["a_pa"] * P + p["a_ra"] * R + new + prog + rel - (p["mu_a"] + p["a_ar"]) * A,
        p["a_ar"] * A - rel - (p["mu_r"] + p["a_ra"] + p["a_rs"]) * R])


def thresholds(p):
    """Closed-form quantities of Section 3 (prescription-control case, no protection)."""
    D = p["a_sp"] * p["mu_p"] + p["mu_s"] * (p["a_ps"] + p["mu_p"])
    S0 = p["Lam"] * (p["a_ps"] + p["mu_p"]) / D
    P0 = p["Lam"] * p["a_sp"] / D
    k3, k4 = p["mu_a"] + p["a_ar"], p["mu_r"] + p["a_ra"] + p["a_rs"]
    Delta = p["mu_a"] * p["mu_r"] + p["mu_a"] * (p["a_ra"] + p["a_rs"]) + p["a_ar"] * p["mu_r"]
    kappa = k3 - p["a_ar"] * p["a_ra"] / k4
    q = p["b_pa"] * P0
    bs = (kappa - q) / S0
    K = (bs * ((p["a_ps"] + p["mu_p"]) * Delta / k4 - p["mu_p"] * q)
         + p["b_pa"] * (p["a_sp"] * Delta / k4 + p["mu_s"] * q)) / D
    crit = k4**2 / ((p["mu_r"] + p["a_rs"]) * p["a_ar"]) * K
    return dict(D=D, S0=S0, P0=P0, k3=k3, k4=k4, Delta=Delta, kappa=kappa, q=q,
                b_sa_star=bs, K=K, b_ra_crit=crit)


def R0(p):
    th = thresholds(p)
    return (p["b_sa"] * th["S0"] + th["q"]) / th["kappa"]


def b_sa_for_R0(p, r):
    th = thresholds(p)
    return (r * th["kappa"] - th["q"]) / th["S0"]


def state_given_A(A, p):
    """Solve S' = P' = R' = 0 for given A."""
    R = p["a_ar"] * A / (p["mu_r"] + p["a_ra"] + p["a_rs"] + p["b_ra"] * A)

    def S_of_P(P):
        return (p["b_pa"] * A + p["a_ps"] + p["a_pa"] + p["mu_p"]) * P / p["a_sp"]

    def residual(P):
        S = S_of_P(P)
        return rhs(0, (S, P, A, R), p)[0]

    P = brentq(residual, 0, 1e9, xtol=1e-9, rtol=1e-14)
    return np.array([S_of_P(P), P, A, R])


def is_stable(y, p):
    J = np.zeros((4, 4))
    for j in range(4):
        h = max(1e-6 * y[j], 1e-3)
        e = np.zeros(4)
        e[j] = h
        J[:, j] = (rhs(0, y + e, p) - rhs(0, y - e, p)) / (2 * h)
    return np.linalg.eigvals(J).real.max() < 0


def equilibria(p, n=500):
    """Endemic equilibria as (state, stable), in order of increasing A."""
    m = min(p[k] for k in ("mu_s", "mu_p", "mu_a", "mu_r"))
    grid = np.geomspace(0.1, p["Lam"] / m, n)

    def G(A):
        return rhs(0, state_given_A(A, p), p)[2] / A

    v = np.array([G(A) for A in grid])
    roots = [brentq(G, grid[i], grid[i + 1], rtol=1e-12)
             for i in np.where(v[:-1] * v[1:] < 0)[0]]
    states = [state_given_A(A, p) for A in roots]
    return [(y, is_stable(y, p)) for y in states]


def simulate(p, y0, times):
    sol = solve_ivp(rhs, (times[0], times[-1]), y0, args=(p,), method="LSODA",
                    rtol=1e-9, atol=1e-6, t_eval=times)
    return sol.y
