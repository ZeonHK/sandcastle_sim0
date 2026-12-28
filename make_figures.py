"""Fig. 1-3 of the paper (from results/*.csv plus an extra sweep over r)."""
import os
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sandcastle_sim import Params, experiment, policy_myopic

RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.family"] = ["Liberation Sans", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Colors
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e5e4e0", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})

LABEL = {("myopic", "A"): "Myopic, rule A", ("myopic", "B"): "Myopic, rule B",
         ("rollout", "A"): "Forward-looking, rule A", ("rollout", "B"): "Forward-looking, rule B"}
COLOR = {("myopic", "A"): BLUE, ("myopic", "B"): ORANGE,
         ("rollout", "A"): AQUA, ("rollout", "B"): YELLOW}


# ---------------------------------------------------------------- Fig. 1
def fig1():
    p = pd.read_csv(os.path.join(RES, "base_paths.csv"))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for key, g in p.groupby(["strategy", "rule"]):
        g = g[~g.depletion]
        T = len(g)
        u = np.arange(1, T + 1) / T
        cum = g.x.cumsum().values / g.x.sum()
        ax.plot(np.r_[0, u], np.r_[0, cum], color=COLOR[key], lw=2, label=f"{LABEL[key]} ({T} turns)")
        k = int(T / 3) - 1
        ax.plot(u[k], cum[k], "o", ms=8, color=COLOR[key], mec=SURF, mew=2, zorder=5)
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=INK2)
    ax.text(0.62, 0.55, "Uniform extraction", color=INK2, fontsize=9, rotation=33)
    ax.axvline(1 / 3, color=INK2, lw=0.8, ls=":")
    ax.text(1 / 3 + 0.01, 0.04, "First third of game", color=INK2, fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Fraction of turns elapsed (no-collapse path)")
    ax.set_ylabel("Cumulative share of extraction")
    
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Fig1_front_loading.jpg"), dpi=300, pil_kwargs={"quality": 95})
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 2
def fig2():
    base = pd.read_csv(os.path.join(RES, "base.csv"))
    sens = pd.read_csv(os.path.join(RES, "sens.csv"))
    df = pd.concat([base, sens])
    def cond(r):
        if r.gamma != 2.0: return f"γ = {r.gamma:g}"
        if r.L != 400: return f"L = {r.L:g}"
        if r.kappa != 0.1: return f"κ = {r.kappa:g}"
        return "Baseline"
    df["cond"] = df.apply(cond, axis=1)
    order = ["Baseline", "γ = 1.5", "γ = 3", "L = 100", "L = 1000", "κ = 0.05", "κ = 0.3"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), sharey=True)
    for ax, st, title in zip(axes, ["myopic", "rollout"], ["Myopic players", "Forward-looking players"]):
        d = df[df.strategy == st].pivot_table(index="cond", columns="rule", values="E_T").reindex(order)
        y = np.arange(len(order))[::-1]
        for yy, (a, b) in zip(y, d[["A", "B"]].values):
            ax.plot([a, b], [yy, yy], color=GRID, lw=3, zorder=1)
        ax.plot(d.A, y, "o", ms=9, color=BLUE, mec=SURF, mew=2, label="Rule A (last-mover liability)", zorder=3)
        ax.plot(d.B, y, "o", ms=9, color=ORANGE, mec=SURF, mew=2, label="Rule B (proportional liability)", zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(order)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Expected collapse time E[T] (turns)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 110)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Fig2_liability_rule.jpg"), dpi=300, pil_kwargs={"quality": 95})
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 3
def sweep_r():
    rows = []
    for rho in (0.0, 0.25, 0.5):
        for r in np.round(np.arange(0, 4.01, 0.125), 3):
            s, _ = experiment(Params(r=float(r), rho=rho), "A", policy_myopic)
            rows.append(s)
    for L in (100, 400, 1000, 2000):
        for r in np.round(np.arange(0, 4.01, 0.125), 3):
            s, _ = experiment(Params(r=float(r), L=float(L)), "A", policy_myopic)
            rows.append(s)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "h5_sweep_r_en.csv"), index=False)
    return df


def fig3(df):
    base = Params()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.5), sharey=True)
    ax = axes[0]
    d = df[(df.L == 400)]
    for rho, col in zip((0.0, 0.25, 0.5), (BLUE, ORANGE, AQUA)):
        g = d[d.rho == rho].sort_values("r")
        ax.plot(g.r, g.E_T, color=col, lw=2, label=f"Restitution ρ = {rho:g}")
    # Theory: steady-state collapse probability b r / (γ K), expectation truncated at 1000 turns
    K = base.L + base.kappa * base.C / base.n
    rr = np.linspace(1.0, 4, 100)
    pstar = base.b * rr / (base.gamma * K)
    ax.plot(rr, (1 - (1 - pstar) ** base.Tmax) / pstar, ls="--", lw=1.2, color=INK2)
    ax.text(2.3, 470, "Theory: π* = br/(γK)", color=INK2, fontsize=9)
    ax.set_title("(a) New sand r and restitution ρ", loc="left")
    ax.set_xlabel("New sand r (per turn)")
    ax.set_ylabel("Expected collapse time E[min(T, 1000)] (turns)")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    ax = axes[1]
    d = df[(df.rho == 0.0)]
    for L, col in zip((100, 400, 1000, 2000), (BLUE, ORANGE, AQUA, YELLOW)):
        g = d[d.L == L].sort_values("r")
        ax.plot(g.r, g.E_T, color=col, lw=2, label=f"L = {L}")
    ax.set_title("(b) New sand r and liability L (ρ = 0)", loc="left")
    ax.set_xlabel("New sand r (per turn)")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    for a in axes:
        a.set_xlim(0, 4); a.set_ylim(0, 1000)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "Fig3_new_sand_paradox.jpg"), dpi=300, pil_kwargs={"quality": 95})
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3(sweep_r())
    print("done")
