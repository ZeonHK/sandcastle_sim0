"""
Sandcastle Flag Game simulation.
- n players take turns extracting x from the remaining stock S (x_min <= x <= S).
- Collapse probability pi(x, S) = (x / S)^gamma; if S < x_min, depletion collapse occurs with probability 1.
- Rule A: only the player who caused the collapse bears L.
  Rule B: L is shared in proportion to cumulative extraction X_i / sum(X).
- All players share the fraction kappa of the social cost equally; society bears the rest.
- Stock: S' = min(S_max, S - (1 - rho) x + r); private benefit b (1 - rho) x.

Player choices depend only on the state (S, cumulative extraction) and are deterministic, so the
no-collapse path is unique. The path is computed once and the exact distribution of the collapse
time follows from the per-turn survival probabilities, without Monte Carlo sampling.
"""
from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class Params:
    n: int = 4            # number of players
    S0: float = 100.0     # initial stock (= S_max)
    xmin: float = 1.0     # minimum extraction
    b: float = 1.0        # private benefit per unit
    gamma: float = 2.0    # collapse-risk exponent
    L: float = 400.0      # liability penalty
    C: float = 1000.0     # social cost of collapse
    kappa: float = 0.1    # players' share of C
    r: float = 0.0        # new sand per turn
    rho: float = 0.0      # restitution rate
    delta: float = 0.95   # discount factor (rollout only)
    Tmax: int = 1000      # horizon; paths surviving to Tmax are truncated


def collapse_prob(x, S, gamma):
    return np.clip((np.asarray(x) / S) ** gamma, 0.0, 1.0)


def _own_share(rule, Xi, Xtot, x):
    """Share of L borne by this player if collapse happens now."""
    if rule == "A":
        return 1.0
    return (Xi + x) / (Xtot + x)


# ---------------------------------------------------------------------------
# Strategy 1: myopic player (considers only the collapse risk on its own turn)
# ---------------------------------------------------------------------------
def myopic_choice(p, rule, S, Xi, Xtot):
    if S < p.xmin:
        return None
    bp = p.b * (1 - p.rho)
    c = p.kappa * p.C / p.n
    if rule == "A":
        K = p.L + c
        x = S * (bp * S / (K * p.gamma)) ** (1.0 / (p.gamma - 1.0))
        return float(np.clip(x, p.xmin, S))
    # Rule B: the share depends on x, so use a two-stage grid search
    def obj(g):
        return bp * g - collapse_prob(g, S, p.gamma) * (p.L * (Xi + g) / (Xtot + g) + c)
    g = np.linspace(p.xmin, S, 400)
    k = int(np.argmax(obj(g)))
    lo, hi = g[max(k - 1, 0)], g[min(k + 1, len(g) - 1)]
    g2 = np.linspace(lo, hi, 200)
    return float(g2[int(np.argmax(obj(g2)))])


def policy_myopic(p, rule, t, S, X):
    i = t % p.n
    return myopic_choice(p, rule, S, X[i], X.sum())


# ---------------------------------------------------------------------------
# Strategy 2: rollout player (looks H turns ahead)
#   For each candidate x, assume every later player (including itself) follows the myopic rule,
#   compute own expected discounted gain minus expected discounted penalty, and pick the maximum.
#   (Rollout in the sense of Bertsekas; base policy = myopic rule.)
# ---------------------------------------------------------------------------
def _rollout_value(p, rule, t, S, X, x, H):
    i = t % p.n
    bp = p.b * (1 - p.rho)
    c = p.kappa * p.C / p.n
    Smax = p.S0
    X = X.copy()
    # current turn
    pr = float(collapse_prob(x, S, p.gamma))
    X[i] += x
    share = 1.0 if rule == "A" else X[i] / X.sum()
    v = bp * x - pr * (p.L * share + c)
    surv = 1.0 - pr
    S = min(Smax, S - (1 - p.rho) * x + p.r)
    disc = 1.0
    for k in range(1, H + 1):
        if surv < 1e-12:
            break
        disc *= p.delta
        s = t + k
        j = s % p.n
        xs = myopic_choice(p, rule, S, X[j], X.sum())
        if xs is None:  # depletion collapse
            sh = (1.0 if j == i else 0.0) if rule == "A" else X[i] / X.sum()
            v -= surv * disc * (p.L * sh + c)
            surv = 0.0
            break
        prs = float(collapse_prob(xs, S, p.gamma))
        X[j] += xs
        if j == i:
            v += surv * disc * bp * xs
        sh = (1.0 if j == i else 0.0) if rule == "A" else X[i] / X.sum()
        v -= surv * prs * disc * (p.L * sh + c)
        surv *= 1.0 - prs
        S = min(Smax, S - (1 - p.rho) * xs + p.r)
    return v


def myopic_choice_vec(p, rule, S, Xj, Xtot):
    """Vectorized myopic_choice for many candidate paths at once; nan on depletion."""
    bp = p.b * (1 - p.rho)
    c = p.kappa * p.C / p.n
    dep = S < p.xmin
    Ss = np.where(dep, p.xmin, S)
    if rule == "A":
        K = p.L + c
        x = Ss * (bp * Ss / (K * p.gamma)) ** (1.0 / (p.gamma - 1.0))
        x = np.clip(x, p.xmin, Ss)
    else:
        u = np.linspace(0, 1, 400)[None, :]
        g = p.xmin + (Ss[:, None] - p.xmin) * u
        obj = bp * g - np.clip((g / Ss[:, None]) ** p.gamma, 0, 1) * (
            p.L * (Xj[:, None] + g) / (Xtot[:, None] + g) + c)
        k = np.argmax(obj, axis=1)
        step = (Ss - p.xmin) / 399.0
        lo = np.maximum(g[np.arange(len(k)), k] - step, p.xmin)
        hi = np.minimum(g[np.arange(len(k)), k] + step, Ss)
        u2 = np.linspace(0, 1, 100)[None, :]
        g2 = lo[:, None] + (hi - lo)[:, None] * u2
        obj2 = bp * g2 - np.clip((g2 / Ss[:, None]) ** p.gamma, 0, 1) * (
            p.L * (Xj[:, None] + g2) / (Xtot[:, None] + g2) + c)
        x = g2[np.arange(len(k)), np.argmax(obj2, axis=1)]
    return np.where(dep, np.nan, x)


def _rollout_values_vec(p, rule, t, S0, X0, cands, H):
    """_rollout_value for all candidates x at once."""
    m = len(cands)
    i = t % p.n
    bp = p.b * (1 - p.rho)
    c = p.kappa * p.C / p.n
    X = np.tile(X0, (m, 1)).astype(float)
    x = np.asarray(cands, float)
    pr = np.clip((x / S0) ** p.gamma, 0, 1)
    X[:, i] += x
    share = np.ones(m) if rule == "A" else X[:, i] / X.sum(1)
    v = bp * x - pr * (p.L * share + c)
    surv = 1.0 - pr
    S = np.minimum(p.S0, S0 - (1 - p.rho) * x + p.r)
    disc = 1.0
    alive = surv > 0
    for k in range(1, H + 1):
        if not np.any(alive & (surv > 1e-12)):
            break
        disc *= p.delta
        j = (t + k) % p.n
        xs = myopic_choice_vec(p, rule, S, X[:, j], X.sum(1))
        dep = np.isnan(xs) & alive
        xs = np.where(np.isnan(xs), 0.0, xs)
        # depletion collapse
        sh_dep = (np.full(m, 1.0 if j == i else 0.0) if rule == "A"
                  else X[:, i] / np.maximum(X.sum(1), 1e-12))
        v -= np.where(dep, surv * disc * (p.L * sh_dep + c), 0.0)
        surv = np.where(dep, 0.0, surv)
        alive = alive & ~dep
        prs = np.where(alive, np.clip((xs / np.maximum(S, 1e-12)) ** p.gamma, 0, 1), 0.0)
        X[:, j] += np.where(alive, xs, 0.0)
        if j == i:
            v += np.where(alive, surv * disc * bp * xs, 0.0)
        sh = (np.full(m, 1.0 if j == i else 0.0) if rule == "A"
              else X[:, i] / np.maximum(X.sum(1), 1e-12))
        v -= np.where(alive, surv * prs * disc * (p.L * sh + c), 0.0)
        surv = surv * (1.0 - prs)
        S = np.where(alive, np.minimum(p.S0, S - (1 - p.rho) * xs + p.r), S)
    return v


def make_policy_rollout(H=60, G=61):
    def policy(p, rule, t, S, X):
        if S < p.xmin:
            return None
        i = t % p.n
        base = myopic_choice(p, rule, S, X[i], X.sum())
        cands = np.unique(np.concatenate([np.linspace(p.xmin, S, G), [base]]))
        vals = _rollout_values_vec(p, rule, t, S, X, cands, H)
        k = int(np.argmax(vals))
        # refine around the best candidate
        lo, hi = cands[max(k - 1, 0)], cands[min(k + 1, len(cands) - 1)]
        c2 = np.linspace(lo, hi, 15)
        v2 = _rollout_values_vec(p, rule, t, S, X, c2, H)
        return float(c2[int(np.argmax(v2))])
    return policy


# ---------------------------------------------------------------------------
# Path and summary statistics
# ---------------------------------------------------------------------------
def run_path(p, rule, policy):
    S = p.S0
    X = np.zeros(p.n)
    surv = 1.0
    rows = []
    for t in range(p.Tmax):
        i = t % p.n
        x = policy(p, rule, t, S, X)
        if x is None:
            rows.append(dict(t=t, i=i, S=S, x=0.0, ratio=np.nan, pi=1.0,
                             surv_before=surv, depletion=True, Xshare=X / max(X.sum(), 1e-12)))
            surv = 0.0
            break
        pr = float(collapse_prob(x, S, p.gamma))
        X[i] += x
        rows.append(dict(t=t, i=i, S=S, x=x, ratio=x / S, pi=pr,
                         surv_before=surv, depletion=False, Xshare=X / X.sum()))
        surv *= 1.0 - pr
        S = min(p.S0, S - (1 - p.rho) * x + p.r)
        if surv < 1e-12:
            break
    return rows, surv


def summarize(p, rule, rows, surv_end):
    bp = p.b * (1 - p.rho)
    P_coll = np.array([r["surv_before"] * r["pi"] for r in rows])
    reach = np.array([r["surv_before"] for r in rows])
    x = np.array([r["x"] for r in rows])
    t = np.array([r["t"] for r in rows])
    p_collapse = P_coll.sum()
    # E[min(T, Tmax)]: collapse on turn t gives T = t + 1; a surviving path counts its length
    ET = float((P_coll * (t + 1)).sum() + surv_end * len(rows))
    p_dep = float(sum(r["surv_before"] for r in rows if r["depletion"]))
    # expected liability penalty per player
    EL = np.zeros(p.n)
    for r, pc in zip(rows, P_coll):
        if rule == "A":
            EL[r["i"]] += p.L * pc
        else:
            EL += p.L * pc * r["Xshare"]
    total_ext = float((reach * x).sum())
    player_gain = bp * total_ext
    return dict(rule=rule, n=p.n, r=p.r, rho=p.rho, gamma=p.gamma, L=p.L, kappa=p.kappa,
                E_T=ET, P_collapse=float(p_collapse), P_depletion=p_dep,
                P_survive=float(surv_end), E_extraction=total_ext,
                E_player_gain=player_gain,
                E_player_penalty=float(EL.sum() + p.kappa * p.C * p_collapse),
                E_spectator_cost=float((1 - p.kappa) * p.C * p_collapse),
                E_social_welfare=float(player_gain - p.C * p_collapse),
                first_ratio=rows[0]["ratio"], first_pi=rows[0]["pi"],
                L_burden_max_share=float(EL.max() / EL.sum()) if EL.sum() > 0 else np.nan)


def experiment(p, rule, policy):
    rows, s = run_path(p, rule, policy)
    return summarize(p, rule, rows, s), rows
