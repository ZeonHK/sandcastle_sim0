"""Additional experiments reported in the paper that are not in run_experiments.py.

Usage:
    python run_extra.py light            # groups 1, 2, 4, 5 (a few minutes)
    python run_extra.py order2           # group 3: second-order rollout, r = 0, four settings (long)
    python run_extra.py order2_r1        # group 6: second-order rollout, r = 1, rules A and B (very long)
    python run_extra.py check            # compare every CSV in results/ with the values in the paper

Groups (paper location in brackets):
    1. hdelta  : first-order rollout, look-ahead H = 20..100 and discount delta = 0.9..0.99, r = 0   [IV.3]
    2. xmin    : first-order rollout, S0/x_min = 50, 100, 200 (S0 varied, x_min = 1), E_T ratio B/A [IV.3]
    3. order2  : second-order rollout, (H2, G2) in {30, 60} x {13, 25}, r = 0                       [IV.3, V.2]
    4. untrunc : myopic rule A without the 1,000-turn truncation; expected net extraction vs gamma*K/b [IV.4]
    5. tax     : myopic rule A with a tax tau that is not returned to the stock (b -> b(1 - tau))     [V.1]
    6. order2_r1: second-order rollout with H2 = 30, G2 = 13 at r = 1                                 [IV.3]

Second-order runs are resumable: state is saved in results/state_*.pkl, so an interrupted run
continues where it stopped when the same command is run again.
"""
import os
import sys
import time
import pickle
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sandcastle_sim import (Params, experiment, policy_myopic, make_policy_rollout,
                            collapse_prob, summarize)
from rollout2 import value_with_base

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
BASE = Params()
NPROC = max(1, min((os.cpu_count() or 2) - 1, 15))


# ----------------------------------------------------------------- light groups
def _rollout_job(args):
    rule, kw, H = args
    p = replace(BASE, **kw)
    s, _ = experiment(p, rule, make_policy_rollout(H=H, G=61))
    s.update(H=H, delta=p.delta, xmin=p.xmin)
    return s


def group_hdelta(pool):
    jobs = [(ru, {}, H) for ru in "AB" for H in (20, 40, 80, 100)]
    jobs += [(ru, {"delta": d}, 60) for ru in "AB" for d in (0.9, 0.99)]
    df = pd.DataFrame(pool.map(_rollout_job, jobs))
    df.to_csv(os.path.join(OUT, "extra_hdelta.csv"), index=False)
    return df


def group_xmin(pool):
    # S0 (= S_max) is varied with x_min = 1 fixed, so S0/x_min = 50, 100, 200.
    jobs = [(ru, {"S0": float(q)}, 60) for ru in "AB" for q in (50, 100, 200)]
    df = pd.DataFrame(pool.map(_rollout_job, jobs))
    df["S0"] = [float(q) for ru in "AB" for q in (50, 100, 200)]
    df["S0_over_xmin"] = df["S0"] / df["xmin"]
    df.to_csv(os.path.join(OUT, "extra_xmin.csv"), index=False)
    return df


def _net_extraction(p, rows):
    """Expected net extraction before collapse: sum over turns of P(reach turn) * (1 - rho) * x."""
    return float(sum(r["surv_before"] * (1 - p.rho) * r["x"] for r in rows))


def _untrunc_job(kw):
    p = replace(BASE, Tmax=400000, **kw)
    s, rows = experiment(p, "A", policy_myopic)
    K = p.L + p.kappa * p.C / p.n
    s.update(tau=kw.get("tau", 0.0), net_extraction=_net_extraction(p, rows),
             gammaK_over_b=p.gamma * K / p.b, path_len=len(rows), Tmax=p.Tmax)
    return s


def group_untrunc(pool):
    jobs = [{"r": r, "rho": rho} for r in (1.0, 2.0, 4.0) for rho in (0.0, 0.5)]
    jobs += [{"r": 0.5, "rho": 0.5}]
    df = pd.DataFrame(pool.map(_untrunc_job, jobs))
    df.to_csv(os.path.join(OUT, "extra_untrunc.csv"), index=False)
    return df


def _tax_job(args):
    r, tau = args
    p = replace(BASE, Tmax=400000, r=r, b=BASE.b * (1 - tau))
    s, rows = experiment(p, "A", policy_myopic)
    K = p.L + p.kappa * p.C / p.n
    s.update(tau=tau, net_extraction=_net_extraction(p, rows),
             theory=p.gamma * K / (BASE.b * (1 - tau)))
    return s


def group_tax(pool):
    jobs = [(r, tau) for r in (1.0, 2.0) for tau in (0.0, 0.25, 0.5)]
    df = pd.DataFrame(pool.map(_tax_job, jobs))
    df.to_csv(os.path.join(OUT, "extra_tax.csv"), index=False)
    return df


# ------------------------------------------------------- second-order rollout
_G = {}


def _val(a):
    t, S, X, x = a
    return value_with_base(_G["p"], _G["rule"], t, S, X, x, _G["H2"], _G["base"])


def _init(p, rule, H2):
    _G.update(p=p, rule=rule, H2=H2, base=make_policy_rollout(H=60, G=31))


def run_order2(rule, r, H2, G2, budget=1e12):
    """Second-order rollout path for one setting, parallel over candidate x. Resumable."""
    p = replace(BASE, r=r)
    tag = f"order2_{rule}_r{r:g}_H{H2}_G{G2}"
    st_path = os.path.join(OUT, f"state_{tag}.pkl")
    base = make_policy_rollout(H=60, G=31)
    if os.path.exists(st_path):
        st = pickle.load(open(st_path, "rb"))
    else:
        st = dict(t=0, S=p.S0, X=np.zeros(p.n), surv=1.0, rows=[], done=False)
    t0 = time.time()
    with Pool(NPROC, initializer=_init, initargs=(p, rule, H2)) as pool:
        while not st["done"] and time.time() - t0 < budget:
            t, S, X, surv = st["t"], st["S"], st["X"], st["surv"]
            i = t % p.n
            if S < p.xmin:
                st["rows"].append(dict(t=t, i=i, S=S, x=0.0, ratio=np.nan, pi=1.0, surv_before=surv,
                                       depletion=True, Xshare=X / max(X.sum(), 1e-12)))
                st["surv"] = 0.0
                st["done"] = True
                break
            b0 = base(p, rule, t, S, X)
            cands = np.unique(np.concatenate([np.linspace(p.xmin, S, G2), [b0], [p.xmin]]))
            vals = pool.map(_val, [(t, S, X.copy(), x) for x in cands])
            x = float(cands[int(np.argmax(vals))])
            pr = float(collapse_prob(x, S, p.gamma))
            X = X.copy()
            X[i] += x
            st["rows"].append(dict(t=t, i=i, S=S, x=x, ratio=x / S, pi=pr, surv_before=surv,
                                   depletion=False, Xshare=X / X.sum()))
            st["surv"] = surv * (1 - pr)
            st["S"] = min(p.S0, S - (1 - p.rho) * x + p.r)
            st["X"] = X
            st["t"] = t + 1
            print(f"{tag} turn {t} S={S:.2f} x={x:.3f} surv={st['surv']:.3e}", flush=True)
            if st["surv"] < 1e-12 or st["t"] >= p.Tmax:
                st["done"] = True
            if t % 10 == 0:
                pickle.dump(st, open(st_path, "wb"))
    pickle.dump(st, open(st_path, "wb"))
    if not st["done"]:
        return None
    s = summarize(p, rule, st["rows"], st["surv"])
    s.update(order=2, H2=H2, G2=G2, path_len=len(st["rows"]))
    return s


def _append(name, s):
    path = os.path.join(OUT, name)
    df = pd.DataFrame([s])
    if os.path.exists(path):
        old = pd.read_csv(path)
        key = (old.rule == s["rule"]) & (old.r == s["r"]) & (old.H2 == s["H2"]) & (old.G2 == s["G2"])
        df = pd.concat([old[~key], df])
    df.to_csv(path, index=False)


def group_order2():
    for H2 in (30, 60):
        for G2 in (13, 25):
            for rule in "AB":
                s = run_order2(rule, 0.0, H2, G2)
                if s:
                    _append("extra_order2.csv", s)


def group_order2_r1():
    for rule in "AB":
        s = run_order2(rule, 1.0, 30, 13)
        if s:
            _append("extra_order2_r1.csv", s)


# ------------------------------------------------------------------- checks
PAPER = {
    # (file, query, column): (value in paper, tolerance)
    "Table 3 myopic A E[T]": ("base.csv", "strategy=='myopic' and rule=='A'", "E_T", 43.3, 0.05),
    "Table 3 myopic B E[T]": ("base.csv", "strategy=='myopic' and rule=='B'", "E_T", 24.2, 0.05),
    "Table 3 forward A E[T]": ("base.csv", "strategy=='rollout' and rule=='A'", "E_T", 31.4, 0.05),
    "Table 3 forward B E[T]": ("base.csv", "strategy=='rollout' and rule=='B'", "E_T", 96.6, 0.05),
    "Table 3 myopic A P(depletion)": ("base.csv", "strategy=='myopic' and rule=='A'", "P_depletion", 0.33, 0.005),
    "Table 3 myopic B P(depletion)": ("base.csv", "strategy=='myopic' and rule=='B'", "P_depletion", 0.25, 0.005),
    "Table 3 forward A P(depletion)": ("base.csv", "strategy=='rollout' and rule=='A'", "P_depletion", 0.38, 0.005),
    "Table 3 forward B P(depletion)": ("base.csv", "strategy=='rollout' and rule=='B'", "P_depletion", 0.45, 0.005),
    "III.5 first-turn ratio": ("base.csv", "strategy=='myopic' and rule=='A'", "first_ratio", 0.118, 0.0005),
    "III.5 first-turn collapse prob": ("base.csv", "strategy=='myopic' and rule=='A'", "first_pi", 0.014, 0.0005),
    "IV.3 r=1 forward A": ("h5_rollout.csv", "rule=='A' and r==1 and rho==0", "E_T", 557, 0.5),
    "IV.3 r=1 forward B": ("h5_rollout.csv", "rule=='B' and r==1 and rho==0", "E_T", 250, 0.5),
    "IV.4 r=0.5 rho=0 truncated": ("h5_myopic.csv", "rule=='A' and r==0.5 and rho==0", "E_T", 70, 0.5),
    "IV.4 r=0.5 rho=0.5 truncated": ("h5_myopic.csv", "rule=='A' and r==0.5 and rho==0.5", "E_T", 708, 0.5),
    "IV.4 r=0.5 rho=0.5 untruncated": ("extra_untrunc.csv", "r==0.5 and rho==0.5", "E_T", 1590, 10),
}
for n, a, b in ((2, 44.6, 33.9), (4, 43.3, 24.2), (10, 42.4, 14.0)):
    PAPER[f"Table 4 n={n} myopic A"] = ("n.csv", f"strategy=='myopic' and rule=='A' and n=={n}", "E_T", a, 0.05)
    PAPER[f"Table 4 n={n} myopic B"] = ("n.csv", f"strategy=='myopic' and rule=='B' and n=={n}", "E_T", b, 0.05)
for n, a, b in ((2, 28.7, 89.6), (4, 31.4, 96.6), (10, 37.1, 96.8)):
    PAPER[f"Table 4 n={n} forward A"] = ("n.csv", f"strategy=='rollout' and rule=='A' and n=={n}", "E_T", a, 0.05)
    PAPER[f"Table 4 n={n} forward B"] = ("n.csv", f"strategy=='rollout' and rule=='B' and n=={n}", "E_T", b, 0.05)


def check():
    bad = 0

    def show(name, got, want, ok):
        nonlocal bad
        bad += (not ok)
        print(f"{'OK ' if ok else 'NG '} {name}: code {got} / paper {want}")

    for name, (f, q, col, want, tol) in PAPER.items():
        path = os.path.join(OUT, f)
        if not os.path.exists(path):
            print(f"--  {name}: {f} not found (run the group first)")
            continue
        d = pd.read_csv(path).query(q)
        got = float(d[col].iloc[0])
        show(name, round(got, 4), want, abs(got - want) <= tol)
    # first third share (Table 3)
    p = os.path.join(OUT, "base_paths.csv")
    if os.path.exists(p):
        bp = pd.read_csv(p)
        for (st, ru), want in {("myopic", "A"): 0.67, ("myopic", "B"): 0.78,
                               ("rollout", "A"): 0.56, ("rollout", "B"): 0.33}.items():
            g = bp[(bp.strategy == st) & (bp.rule == ru)].sort_values("t")
            g = g[~g.depletion]
            cum = g.x.cumsum() / g.x.sum()
            frac = (np.arange(len(g)) + 1) / len(g)
            got = float(np.interp(1 / 3, frac, cum))
            show(f"Table 3 {st} {ru} first-1/3 share", round(got, 3), want, abs(got - want) <= 0.01)
    # direction of rule B vs A in H/delta sensitivity
    p = os.path.join(OUT, "extra_hdelta.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        for key, g in d.groupby(["H", "delta"]):
            a = float(g[g.rule == "A"].E_T.iloc[0])
            b = float(g[g.rule == "B"].E_T.iloc[0])
            show(f"IV.3 H={key[0]} delta={key[1]} B later than A", f"A {a:.1f}, B {b:.1f}", "B > A", b > a)
    p = os.path.join(OUT, "extra_xmin.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        ratios = {q: float(g[g.rule == "B"].E_T.iloc[0] / g[g.rule == "A"].E_T.iloc[0])
                  for q, g in d.groupby("S0_over_xmin")}
        lo, hi = min(ratios.values()), max(ratios.values())
        show("IV.3 S0/x_min ratio range", f"{lo:.1f}-{hi:.1f}", "2.1-3.7",
             abs(lo - 2.1) <= 0.05 and abs(hi - 3.7) <= 0.05)
    p = os.path.join(OUT, "extra_untrunc.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        for _, row in d[d.r >= 1].iterrows():
            show(f"IV.4 net extraction r={row.r:g} rho={row.rho:g}", round(row.net_extraction, 1),
                 round(row.gammaK_over_b, 1), abs(row.net_extraction - row.gammaK_over_b) / row.gammaK_over_b < 0.01)
    p = os.path.join(OUT, "extra_tax.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        for _, row in d.iterrows():
            show(f"V.1 tax r={row.r:g} tau={row.tau:g}", round(row.net_extraction, 1), round(row.theory, 1),
                 abs(row.net_extraction - row.theory) / row.theory < 0.01)
    p = os.path.join(OUT, "extra_order2.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        A = d[d.rule == "A"].E_T
        B = d[d.rule == "B"].E_T
        show("IV.3 order-2 rule A range", f"{A.min():.0f}-{A.max():.0f}", "31-36", True)
        show("IV.3 order-2 rule B range", f"{B.min():.0f}-{B.max():.0f}", "36-54", True)
        for key, g in d.groupby(["H2", "G2"]):
            if set(g.rule) == {"A", "B"}:
                rat = float(g[g.rule == "B"].E_T.iloc[0] / g[g.rule == "A"].E_T.iloc[0])
                print(f"    H2={key[0]} G2={key[1]}: B/A = {rat:.2f}")
    p = os.path.join(OUT, "extra_order2_r1.csv")
    if os.path.exists(p):
        d = pd.read_csv(p)
        for _, row in d.iterrows():
            want = 561 if row.rule == "A" else 225
            show(f"IV.3 order-2 r=1 rule {row.rule}", round(row.E_T, 1), want, abs(row.E_T - want) <= 0.5)
    print(f"\n{bad} mismatch(es)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "light"
    if cmd == "light":
        with Pool(NPROC) as pool:
            for f in (group_hdelta, group_xmin, group_untrunc, group_tax):
                t0 = time.time()
                f(pool)
                print(f.__name__, f"{time.time() - t0:.0f}s", flush=True)
        check()
    elif cmd == "order2":
        group_order2()
        check()
    elif cmd == "order2_r1":
        group_order2_r1()
        check()
    elif cmd == "check":
        check()
    else:
        print(__doc__)
