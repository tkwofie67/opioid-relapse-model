"""Print the numbers reported in Sections 3 to 5 and write the figure data (CSV).

Usage: python reproduce.py [analysis|map|protection|hysteresis|release|draws|fit]
With no argument every part is run. Random draws use a fixed seed.
"""
import sys
import numpy as np
from scipy.optimize import least_squares
from opioid_model import (BASE, R0, b_sa_for_R0, equilibria, simulate,
                          state_given_A, thresholds, is_stable, rhs)
from scipy.optimize import brentq

TH = thresholds(BASE)
CRIT, BS = TH["b_ra_crit"], TH["b_sa_star"]


def analysis():
    print({k: float(f"{v:.4g}") for k, v in TH.items()})
    print("ratio b_ra_crit / b_sa*:", CRIT / BS)
    for a in (0.05, 0.2, 0.8):
        print("a_ra", a, "b_ra_crit", thresholds({**BASE, "a_ra": a})["b_ra_crit"])
    d, e = TH["Delta"] / TH["k4"], BASE["a_rs"] * BASE["a_ar"] / TH["k4"]
    th, s = BASE["mu_p"] / (BASE["a_ps"] + BASE["mu_p"]), BASE["mu_s"] / BASE["a_sp"]
    print("condition without contact relapse, two sides:", th**2 * (d + e), 4 * (th + s) * d)
    m = BASE["mu_s"]
    print("global threshold at R0=1, b_sa entry:", BASE["Lam"] / m * BS / TH["kappa"])
    lim = TH["kappa"] * m / BASE["Lam"] * TH["k4"] / (BASE["mu_r"] + BASE["a_rs"])
    print("largest b_ra allowed:", lim, "relative to critical:", lim / CRIT)
    h = 1e-4
    for k in [k for k in BASE if BASE[k] > 0] + ["b_sa"]:
        base = {**BASE, "b_sa": BS}
        up, dn = {**base, k: base[k] * (1 + h)}, {**base, k: base[k] * (1 - h)}
        er = (R0(up) - R0(dn)) / (2 * h)
        ec = (thresholds(up)["b_ra_crit"] - thresholds(dn)["b_ra_crit"]) / (2 * h * CRIT)
        print(f"elasticity {k:5s} R0 {er:6.2f}  b_ra_crit {ec:6.2f}")
    for mult in (0.995, 1.005):
        p = {**BASE, "b_ra": mult * CRIT, "b_sa": b_sa_for_R0(BASE, 1 - 1e-5)}
        print("just below R0=1 at", mult, "x critical:", len(equilibria(p, 900)), "endemic states")


def branch(p, levels):
    """Endemic branch parametrised by A: rows (R0, A, stable)."""
    rows = []
    for A in levels:
        def G(b):
            q = {**p, "b_sa": b}
            return rhs(0, state_given_A(A, q), q)[2] / A
        try:
            b = brentq(G, 0, 20 * BS, rtol=1e-11)
        except ValueError:
            continue
        q = {**p, "b_sa": b}
        rows.append((R0(q), A, is_stable(state_given_A(A, q), q)))
    return np.array(rows, float)


def top(mult, r):
    p = {**BASE, "b_ra": mult * CRIT, "b_sa": b_sa_for_R0(BASE, r)}
    e = equilibria(p, 400)
    return e[-1] if e else None


def map_():
    levels = np.concatenate([np.geomspace(100, 2e4, 14), np.linspace(2.4e4, 6.4e5, 150)])
    for mult in (0.5, 1.1, 1.5, 3):
        b = branch({**BASE, "b_ra": mult * CRIT}, levels)
        np.savetxt(f"fig2a_{mult}.csv", b, delimiter=",", header="R0,A,stable", fmt="%.6g")
        print("branch", mult, "smallest R0 with an endemic state:", round(b[:, 0].min(), 4))
    lo, hi = 1.5, 1.8
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if top(mid, 1 - 1e-7)[1] else (mid, hi)
    print("upper state at R0=1 becomes stable at", round(hi, 3), "x critical")
    lo, hi = 1.02, 1.2
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if top(mid, 1 - 1e-7)[1] else (lo, mid)
    print("narrow stable interval next to the critical rate ends at", round(hi, 3), "x critical")
    rows = []
    for mult in (1.1, 1.3, 1.5, 1.7, 2, 2.5, 3, 3.5, 4):
        fold = branch({**BASE, "b_ra": mult * CRIT}, np.geomspace(500, 7e5, 500))[:, 0].min()
        lo, hi = fold + 0.003, 1.15
        while hi - lo > 1e-4:
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if top(mult, mid)[1] else (mid, hi)
        rows.append((mult, fold, hi))
        print("fold and Hopf R0 at", mult, "x critical:", round(fold, 4), round(hi, 4))
    np.savetxt("fig2b.csv", rows, delimiter=",", header="b_ra/crit,R0_fold,R0_Hopf", fmt="%.6g")
    for r in (0.95, 0.97, 0.99, 1.03):
        p = {**BASE, "b_ra": 1.5 * CRIT, "b_sa": b_sa_for_R0(BASE, r)}
        y = equilibria(p, 400)[-1][0] * np.array([1, 1, 1.02, 1.02])
        A = simulate(p, y, np.linspace(0, 1e5, 40001))[2][-10000:]
        up = np.where((A[:-1] < A.mean()) & (A[1:] >= A.mean()))[0]
        period = np.diff(up).mean() * 2.5 / 12 if A.max() > 1 and len(up) > 1 else None
        print("1.5 x critical, R0", r, "late A range:", A.min().round(), A.max().round(),
              "period (years):", period)


def protection():
    crit_sigma = TH["K"] / (BS * TH["S0"]**2 * BASE["a_ar"] / TH["k4"])
    print("sigma*:", crit_sigma)
    for m in (0, 1, 1.1, 2, 2.5):
        b = branch({**BASE, "b_ra": 2 * CRIT, "sigma": m * crit_sigma}, np.linspace(1e2, 6e5, 200))
        np.savetxt(f"fig3a_{m}.csv", b, delimiter=",", header="R0,A,stable", fmt="%.6g")
        print("sigma/sigma*", m, "smallest R0 with an endemic state:", round(b[:, 0].min(), 3))


FULL = {**BASE, "b_ra": 3 * CRIT, "b_sa": 0.8 * BS}


def hysteresis():
    print("R0 in the prescription-control case:", R0(FULL))
    lo, hi = 1e-3, 3e-3
    for _ in range(18):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if len(equilibria({**FULL, "a_pa": mid}, 600)) == 3 else (lo, mid)
    print("low state lost at a_pa =", lo)
    rows = []
    for a in np.r_[0, np.linspace(1e-4, lo * 0.999, 16), np.linspace(lo * 1.05, 3e-3, 4)]:
        rows += [(a, y[2], s) for y, s in equilibria({**FULL, "a_pa": a})]
    np.savetxt("fig3b.csv", rows, delimiter=",", header="a_pa,A,stable", fmt="%.6g")
    print("states at the fold:", [round(y[2]) for y, _ in equilibria({**FULL, "a_pa": lo}, 600)])
    low = equilibria({**FULL, "a_pa": 1.5e-3}, 900)[0][0]
    A = simulate({**FULL, "a_pa": 2e-3}, low, [0, 480, 960, 2400])[2]
    print("addicted 0, 40, 80, 200 years after a_pa rises from 1.5e-3 to 2e-3:", A.round())


def release():
    p = {**FULL, "a_pa": 2e-3}
    y0 = equilibria(p, 900)[-1][0]
    changes = [("none", {}), ("a_sp halved", dict(a_sp=0.025)), ("a_pa = 0", dict(a_pa=0.0)),
               ("a_ra halved", dict(a_ra=0.1)), ("a_ar +25%", dict(a_ar=0.375)),
               ("a_ar doubled", dict(a_ar=0.6)), ("b_ra -25%", dict(b_ra=2.25 * CRIT)),
               ("b_ra halved", dict(b_ra=1.5 * CRIT)), ("b_sa halved", dict(b_sa=0.4 * BS))]
    for name, ch in changes:
        A = simulate({**p, **ch}, y0, [0, 60, 120, 60000])[2]
        print(f"{name:14s} 5 y {A[1]:9.0f}  10 y {A[2]:9.0f}  long run {A[3]:9.0f}")


def draws():
    rng = np.random.default_rng(1)
    keys = ("mu_s", "mu_p", "mu_a", "mu_r", "a_ar", "a_ra", "a_rs", "a_sp", "a_ps", "b_pa")

    def draw():
        while True:
            p = dict(BASE)
            for k in keys:
                p[k] = BASE[k] * 2 ** rng.uniform(-1, 1)
            if p["mu_s"] <= min(p["mu_p"], p["mu_a"], p["mu_r"]) and thresholds(p)["b_sa_star"] > 0:
                return p

    th = [thresholds(draw()) for _ in range(20000)]
    ratio = [t["b_ra_crit"] / t["b_sa_star"] for t in th]
    print("share with K > 0:", np.mean([t["K"] > 0 for t in th]))
    print("ratio 5%, 50%, 95%:", np.quantile(ratio, [0.05, 0.5, 0.95]))
    sets = [draw() for _ in range(200)]
    for mult in (1.25, 2, 3):
        found = [equilibria({**p, "b_ra": mult * thresholds(p)["b_ra_crit"],
                             "b_sa": b_sa_for_R0(p, 0.95)}, 160) for p in sets]
        pair = [len(e) >= 2 for e in found]
        print(mult, "x critical: endemic pair", np.mean(pair), " upper state stable",
              np.mean([b and e[-1][1] for b, e in zip(pair, found)]))


def fit():
    obs = np.loadtxt("wv_deaths.csv", delimiter=",", skiprows=1, usecols=1)
    n_fit = 24

    def model(x, A0, a_pa, a_sp=BASE["a_sp"]):
        delta, b_sa = np.exp(x)
        p = {**BASE, "a_sp": a_sp, "mu_a": BASE["mu_s"] + delta, "b_sa": b_sa, "b_ra": 0.5 * CRIT, "a_pa": a_pa}
        R = p["a_ar"] * A0 / (p["mu_r"] + p["a_ra"] + p["a_rs"])
        f = p["a_sp"] / (p["a_ps"] + a_pa + p["mu_p"])
        rest = 1.84e6 - A0 - R
        fine = np.linspace(0, 46, 46 * 20 + 1)
        A = simulate(p, [rest / (1 + f), rest * f / (1 + f), A0, R], fine)[2]
        D = np.r_[0, np.cumsum((A[1:] + A[:-1]) / 2 * (fine[1] - fine[0]))] * delta
        D = D[::20]
        return D[12:47] - D[:35], R0(p)

    def rmse(v):
        return round(float(np.sqrt(np.mean(v**2))), 2)

    for A0, a_pa in ((40000, 1e-3), (20000, 1e-3), (80000, 1e-3)):
        best = min((least_squares(lambda x: model(x, A0, a_pa)[0][:n_fit] - obs[:n_fit], np.log(g))
                    for g in ([1e-3, 3e-8], [3e-3, 5e-8])), key=lambda r: r.cost)
        y, r = model(best.x, A0, a_pa)
        print("A0", A0, "delta_a %.3g b_sa %.4g" % tuple(np.exp(best.x)), "R0 %.3f" % r,
              "error fit", rmse(y[:n_fit] - obs[:n_fit]), "held out", rmse(y[n_fit:] - obs[n_fit:]))
        if A0 == 40000:
            np.savetxt("fig4.csv", np.c_[np.arange(35), obs, y], delimiter=",",
                       header="month,observed,model", fmt="%.6g")
    free = least_squares(lambda x: model(x[:2], 40000, np.exp(x[2]), np.exp(x[3]))[0][:n_fit] - obs[:n_fit],
                         np.log([1.1e-3, 4.5e-8, 1e-3, 0.05]),
                         bounds=(np.log([1e-5, 1e-10, 1e-5, 5e-3]), np.log([0.1, 1e-6, 1e-2, 0.2])))
    y, _ = model(free.x[:2], 40000, *np.exp(free.x[2:]))
    print("a_pa and a_sp also free: a_pa %.3g a_sp %.3g" % tuple(np.exp(free.x[2:])),
          "error fit", rmse(y[:n_fit] - obs[:n_fit]))
    t = np.arange(35)
    line = np.polyval(np.polyfit(t[:n_fit], obs[:n_fit], 1), t)
    print("straight line: error fit", rmse(line[:n_fit] - obs[:n_fit]),
          "held out", rmse(line[n_fit:] - obs[n_fit:]))


PARTS = dict(analysis=analysis, map=map_, protection=protection, hysteresis=hysteresis,
             release=release, draws=draws, fit=fit)

if __name__ == "__main__":
    for name in sys.argv[1:] or PARTS:
        print(f"--- {name}")
        PARTS[name]()
