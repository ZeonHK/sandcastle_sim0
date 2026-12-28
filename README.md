# Sandcastle Flag Game: simulation code

Code for the paper "Sandcastle Flag Game: A Model of AI Development Competition under Sequential Depletion and Liability Allocation" (Hyeong-Gi Jeon and Kyoung-Hee Lee, Journal of The Korea Society of Computer and Information).

## Model in brief

- n players take turns extracting x from a shared stock S (x_min ≤ x ≤ S).
- After each extraction the stock collapses with probability π(x, S) = (x/S)^γ. If S < x_min, depletion collapse occurs with probability 1.
- Stock dynamics: S ← min(S_max, S − (1 − ρ)x + r). Private benefit: b(1 − ρ)x.
- Rule A (last-mover liability): only the player who caused the collapse bears L.
- Rule B (proportional liability): L is shared in proportion to cumulative extraction X_i / ΣX_j, including the extraction on the collapse turn.
- Every player also bears κC/n of the social cost C.
- Player choices are deterministic, so the no-collapse path is unique. The code computes this path once and obtains the exact distribution of the collapse time from the per-turn collapse probabilities. No Monte Carlo sampling is used.

## Requirements

Python 3.10 or later, with numpy, pandas and matplotlib (`pip install -r requirements.txt`).

## Files

| File | Contents |
|---|---|
| `sandcastle_sim.py` | Model, myopic strategy (closed form for rule A, grid search for rule B), first-order rollout, exact collapse-time distribution |
| `rollout2.py` | Rollout value with an arbitrary base policy, used for the second-order rollout |
| `run_experiments.py` | Baseline, number of players, new sand × restitution, new sand × liability, γ/L/κ sensitivity |
| `run_extra.py` | Experiments not covered by `run_experiments.py` (see below) and a check against the paper's values |
| `make_figures.py` | Fig. 1–3 |
| `results/` | Output CSV files |
| `figures/` | Figures as used in the paper |

## Where each result comes from

| Paper | Script | Output |
|---|---|---|
| Table 3, Fig. 1 | `run_experiments.py` | `results/base.csv`, `results/base_paths.csv` |
| Table 4 | `run_experiments.py` | `results/n.csv` |
| Fig. 2 (γ, L, κ sensitivity) | `run_experiments.py` | `results/sens.csv` |
| IV.3: H = 20–100 and δ = 0.9–0.99 | `run_extra.py light` | `results/extra_hdelta.csv` |
| IV.3: S0/x_min = 50–200 (S0 varied, x_min = 1) | `run_extra.py light` | `results/extra_xmin.csv` |
| IV.3, V.2: second-order rollout, r = 0 | `run_extra.py order2` | `results/extra_order2.csv` |
| IV.3: r = 1, first-order rollout | `run_experiments.py` | `results/h5_rollout.csv` |
| IV.3: r = 1, second-order rollout | `run_extra.py order2_r1` | `results/extra_order2_r1.csv` |
| IV.4, Fig. 3 | `run_experiments.py`, `make_figures.py` | `results/h5_myopic.csv`, `results/h5_sweep_r_en.csv` |
| IV.4: untruncated runs, net extraction = γK/b | `run_extra.py light` | `results/extra_untrunc.csv` |
| V.1: tax τ | `run_extra.py light` | `results/extra_tax.csv` |

## How to run

```
python run_experiments.py      # about 10 minutes on 4 cores
python make_figures.py
python run_extra.py light      # under a minute
python run_extra.py order2     # second-order rollout, r = 0, eight runs; a few minutes
python run_extra.py order2_r1  # second-order rollout, r = 1; rule A about 12 minutes, rule B many hours
python run_extra.py check      # compares results/ with the values reported in the paper
```

On Windows, the `.bat` files run the same commands. The second-order runs use up to 15 processes and save their state in `results/state_*.pkl`. An interrupted run resumes when the same command is run again.

`results/state_order2_B_r1_H30_G13.pkl` holds the completed path of the r = 1, rule B second-order run, so `check` can report it without the long recomputation. Delete it to recompute from scratch.

## Notes

- The main indicator is E[min(T, 1000)]. The untruncated runs set the horizon to 400,000 turns and stop once the survival probability falls below 1e-12.
- Inside the rollout, the myopic rule B choice is computed with a 400-point grid followed by a 100-point refinement. The myopic players themselves use a 400-point grid followed by a 200-point refinement.
- Parameter values are illustrative settings for comparison, not calibrated estimates (see Section III.5 of the paper).

## Use of generative AI

The code was written with the assistance of Claude (Anthropic) under the authors' direction. The authors checked the code and verified that it reproduces the results reported in the paper.

## License

MIT License (see `LICENSE`).
