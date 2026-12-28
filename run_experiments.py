"""Main experiments. Results are written to results/*.csv."""
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sandcastle_sim import Params, experiment, policy_myopic, make_policy_rollout

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
BASE = Params()
ROLL = make_policy_rollout(H=60, G=61)
STRATS = {"myopic": policy_myopic, "rollout": ROLL}


def one(args):
    strat, rule, kw = args
    p = replace(BASE, **kw)
    s, rows = experiment(p, rule, STRATS[strat])
    s["strategy"] = strat
    return s, rows


def main():
    jobs = {}
    # Baseline, four strategy-rule combinations (paths are saved too): Table 3, Fig. 1
    jobs["base"] = [(st, ru, {}) for st in STRATS for ru in "AB"]
    # Number of players: Table 4
    jobs["n"] = [(st, ru, {"n": n}) for st in STRATS for ru in "AB" for n in (2, 3, 4, 6, 8, 10)]
    # New sand r x restitution rho: IV.3, IV.4
    rs = (0, 0.25, 0.5, 1, 2, 4)
    jobs["h5_myopic"] = [("myopic", ru, {"r": r, "rho": rho}) for ru in "AB" for r in rs
                         for rho in (0, 0.1, 0.2, 0.3, 0.4, 0.5)]
    jobs["h5_rollout"] = [("rollout", ru, {"r": r, "rho": rho}) for ru in "AB" for r in (0, 0.5, 1, 2, 4)
                          for rho in (0, 0.25, 0.5)]
    # New sand r x liability penalty L: Fig. 3(b)
    jobs["h5_L"] = [("myopic", ru, {"r": r, "L": L}) for ru in "AB" for r in (0.5, 1, 2)
                    for L in (100, 400, 1000, 2000)]
    # Sensitivity of the rule A vs B comparison to gamma, L, kappa (r = 0): Fig. 2
    sens = [{"gamma": g} for g in (1.5, 3.0)] + [{"L": L} for L in (100, 1000)] + \
           [{"kappa": k} for k in (0.05, 0.3)]
    jobs["sens"] = [(st, ru, kw) for st in STRATS for ru in "AB" for kw in sens]

    with Pool(2) as pool:
        for name, js in jobs.items():
            res = pool.map(one, js)
            df = pd.DataFrame([s for s, _ in res])
            df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
            print(name, len(df), "rows", flush=True)
            if name == "base":
                paths = []
                for (st, ru, _), (_, rows) in zip(js, res):
                    for r in rows:
                        paths.append(dict(strategy=st, rule=ru, t=r["t"], player=r["i"] + 1,
                                          S=r["S"], x=r["x"], ratio=r["ratio"], pi=r["pi"],
                                          survival=r["surv_before"], depletion=r["depletion"]))
                pd.DataFrame(paths).to_csv(os.path.join(OUT, "base_paths.csv"), index=False)


if __name__ == "__main__":
    main()
