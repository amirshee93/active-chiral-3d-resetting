# Torque-induced nonmonotonic spreading of a resetting active particle in three dimensions

Simulation, analysis and figure code for the paper

> **Torque-induced nonmonotonic spreading of a resetting active particle in three dimensions**
> Anweshika Pattanayak (Tata Institute of Fundamental Research, Mumbai) and Amir Shee (University of Vermont)

The model is a three-dimensional active Brownian particle (speed `v0`, translational diffusion `D`,
rotational diffusion `D_r`) whose heading precesses at frequency `omega` about the torque axis `z`.
At Poissonian rate `r` the position is reset to the origin and the orientation to a fixed unit vector
`u0 = (sqrt(1-u0z^2), 0, u0z)`. With partial resetting, each event maps `r -> a r` (`0 <= a < 1`)
and still resets the orientation completely.

## Repository layout

```
simulation/   Langevin simulation codes (Python + Numba)
slurm/        task generators and Slurm array scripts for each simulation campaign (run on the UVM VACC cluster)
analysis/     post-processing: pooling of replicas, estimators (MSD, variance, C_r, kurtosis), chi^2 comparisons
theory/       steady-state moment hierarchy (kurtosis) and phase-diagram thresholds
figures/      one script per paper figure (Figs. 1-7) plus two helper modules with the exact MSD / a* theory
data/         processed data and theory caches (git-ignored; see data/README.md)
```

### simulation/

All three codes use the same Cartesian integrator for the orientation on the unit sphere (no polar-angle
singularity, valid at `u0z = 1`): exact rotation about `z` by `omega*dt` for the torque, a geodesic step of
the projected Gaussian noise for rotational diffusion (renormalised), a midpoint position update, and a
reset with probability `1 - exp(-r dt)` per step. Errors are standard errors over independent groups of
particles (jackknife for the kurtosis).

| File | Purpose |
|---|---|
| `partial_reset_sim.py` | Steady `<r^2>`, `<r>`, variance under complete (`a = 0`) and partial resetting (Figs. 2, 3) |
| `partial_reset_kurtosis_sim.py` | Same dynamics; also records `<r^4>` and the excess kurtosis `K = <r^4>/<r^2>^2 - 5/3` (Figs. 4, 5) |
| `cr_sim.py` | Orientation autocorrelation `C_r(t) = <u(t).u0>` under orientation resetting (Fig. 1(e)-(g)) |

Each writes one JSON file with the parameters, the estimates with errors and the exact theory values.

### slurm/

Each subfolder is one campaign: `make_tasks*.py` writes `tasks.tsv` (one row per array task, including
seeds), `run_*.sbatch` runs one row per array index, `test_*.sbatch` is a short validation job.

| Folder | Paper figure | Simulation code |
|---|---|---|
| `partial/` | Fig. 3(a),(b); the `a = 0` rows also give Fig. 2(a) | `partial_reset_sim.py` |
| `astar/` | Fig. 3(d) (`D = 0`, around the `a*` boundary) | `partial_reset_sim.py` |
| `final_rev/` | Fig. 1(e)-(g) (`tasks_cr.tsv`), Fig. 2(b) and the large-`D_r` top-up of Fig. 2(a) (`tasks_msd.tsv`) | `cr_sim.py`, `partial_reset_sim.py` |
| `kurtosis_limits/` | Fig. 5(a) (passive and ballistic limits) | `partial_reset_kurtosis_sim.py` |
| `kurtosis_active/` | Figs. 4 and 5(b),(c) | `partial_reset_kurtosis_sim.py` |

### analysis/

| File | Purpose |
|---|---|
| `collect_partial.py` | Tables of MSD, variance, `|<r>|^2` (with theory columns) from `partial/` and `astar/` results |
| `collect_msd.py` | Pools the `final_rev` MSD replicas into the Fig. 2 data; writes the chi^2 summary `msd_agreement.txt` |
| `collect_kurtosis.py` | Pools replicas of the kurtosis-limit runs (jackknife error of `K`) for Fig. 5(a) |
| `collect_kurtosis_active.py` | Pools replicas of the active kurtosis scans S1-S4 for Figs. 4, 5(b),(c); adds the hierarchy value |
| `analyze_kurtosis_sims.py` | Chi^2 comparison of all Langevin `K` values with the moment hierarchy (`sim_vs_theory.txt`) |
| `mc_check_kurtosis.py` | Optional independent Langevin cross-check of the hierarchy `K` (parallel Numba, not production data) |

The `C_r(t)` comparison (max deviation, chi^2/n) is computed and printed by `cr_sim.py` itself.

### theory/

| File | Purpose |
|---|---|
| `hierarchy.py` | Steady moment hierarchy up to fourth order, generated symbolically (SymPy) from the Fokker-Planck operator with partial resetting; `solve(...)` returns `<r^2>`, `<r^4>`, `K`; `msd_exact(...)` is the closed-form MSD |
| `theory_grids.py` | Kurtosis curves, map and ridges for Figs. 4, 5 -> `data/theory/theory_kurtosis.npz` (~40 s on a multi-core machine) |
| `phase2.py` | Kurtosis threshold `u0z^K(omega/r)` and the secondary-maximum region for Fig. 6 -> `data/theory/phase2.npz` (CPU-heavy) |
| `phase_thresholds.py` | Independent local-maximum scan of the same thresholds and the onsets `omega_c/r` (cross-check) |

The exact MSD formulas, the `u0z*` threshold and the `a*` boundary live in
`figures/msd_partial_common.py` and `figures/astar_common.py`, which also run analytic self-checks.

### figures/

| Script | Paper figure | Output (`figures/output/`) | Inputs |
|---|---|---|---|
| `fig1.py` | Fig. 1: schematic, deterministic paths, sample trajectories, `C_r(t)` | `fig1_final_rev.{pdf,png}` | `slurm/final_rev/results_cr/*.json` |
| `fig2.py` | Fig. 2: steady MSD under complete resetting | `fig2_msd_final_rev.*` | `data/msd_pooled` |
| `fig3.py` | Fig. 3: partial resetting and the `a*` boundary | `fig3_partial_final_rev.*` | `data/partial`, `data/astar` |
| `fig4.py` | Fig. 4: excess kurtosis, complete resetting | `fig4_final_rev.*` | `data/theory/theory_kurtosis.npz`, `data/kurtosis_active` |
| `fig5.py` | Fig. 5: excess kurtosis, partial resetting | `fig5_final.*` (also `fig4_merged.*`, an earlier version of Fig. 4) | `data/theory/theory_kurtosis.npz`, `data/kurtosis_limits`, `data/kurtosis_active` |
| `fig6.py` | Fig. 6: nonmonotonic regimes in the (`omega/r`, `u0z`) plane | `fig6_phase_final_rev.*` | `data/theory/phase2.npz` |
| `fig7.py` | Fig. 7 (appendix): exact MSD cuts at `D = 0` | `fig_app_msd.*` | none (theory only) |

All paths default to locations inside the repository and can be overridden with command-line options
(`--data-dir`, `--output-dir`/`--out`, etc.; see each script's docstring).

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

No compilation step is needed: the simulation kernels are compiled just in time by Numba on first use
(set `NUMBA_CACHE_DIR` to a writable directory on clusters). No LaTeX installation is needed for the figures.

## Running a simulation

Single run on a laptop (a few seconds):

```bash
python simulation/partial_reset_sim.py --Dr 0.5 --a 0.5 --uz0 0.3 --N 2000 --tmeas 10 --out test/p.json
python simulation/partial_reset_kurtosis_sim.py --Dr 0.5 --a 0 --uz0 0 --N 2000 --tmeas 10 --out test/k.json
python simulation/cr_sim.py --omega 2 --uz0 0.5 --N 20000 --T 2 --out test/c.json
```

Defaults: `r = 1`, `omega = 2.5`, `D = 1`, `v0 = 10`; `--dt 0` and `--teq 0` choose the time step and the
equilibration time automatically. Each run prints the estimates next to the exact theory.

Production runs on a Slurm cluster (example: Fig. 3(a),(b)):

```bash
cd slurm/partial
python make_tasks.py                                   # writes tasks.tsv
sbatch -A <account> --array=0-$(( $(wc -l < tasks.tsv) - 2 )) run_partial.sbatch
```

The scripts call `python3` and the codes in `../../simulation`. Override with `PY=/path/to/python` and
`SIM_DIR=/path/to/simulation`, e.g. `sbatch --export=ALL,PY=$HOME/miniconda3/bin/python ...`.
The account line is commented out; pass `-A <account>` or edit the `#SBATCH` header for your cluster.
For `final_rev`, run `python make_tasks.py` (writes `tasks_cr.tsv` and `tasks_msd.tsv`) and submit
`run_cr.sbatch` with `--array=0-8` and `run_msd.sbatch` with `--export=ALL,TASKS=tasks_msd.tsv`.

## Reproducing the figures

From the repository root, after the campaigns have finished:

```bash
# 1. pool the simulation results
python analysis/collect_partial.py slurm/partial/results data/partial
python analysis/collect_partial.py slurm/astar/results   data/astar
python analysis/collect_msd.py
python analysis/collect_kurtosis.py slurm/kurtosis_limits/results data/kurtosis_limits
python analysis/collect_kurtosis_active.py slurm/kurtosis_active/results data/kurtosis_active
python analysis/analyze_kurtosis_sims.py data/kurtosis_active      # chi^2 summary

# 2. theory caches
python theory/theory_grids.py
python theory/phase2.py 8                                          # number of processes

# 3. figures -> figures/output/
for f in 1 2 3 4 5 6 7; do python figures/fig$f.py; done
```

Figure 7 and panels (a)-(d) of Fig. 1 need no simulation data. Panel (c) of Fig. 3 is pure theory.
With the processed data used for the paper, the scripts reproduce Figs. 1-6 of the submitted
manuscript byte for byte (PNG output); Fig. 7 reproduces the submitted file exactly when run with
matplotlib 3.10.3 (other matplotlib versions may shift text placement by about a pixel).

## Notes

* Paper figure numbers refer to the current manuscript. Some docstrings and comments keep the
  VACC job numbers of the production runs for provenance.
* Raw simulation output, Slurm logs and processed data are not part of the repository.
* No license has been chosen yet; until one is added, all rights are reserved by the authors.
