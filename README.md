# Torque-induced nonmonotonic spreading of a resetting active particle in three dimensions

Simulation, analysis and figure code for the paper

> **Torque-induced nonmonotonic spreading of a resetting active particle in three dimensions**
> Amir Shee (University of Vermont), Anweshika Pattanayak (Tata Institute of Fundamental Research, Mumbai) and P. S. Pal (Korea Institute for Advanced Study)

The model is a three-dimensional active Brownian particle (speed `v0`, translational diffusion `D`,
rotational diffusion `D_r`) whose heading precesses at frequency `omega` about the torque axis `z`.
At Poissonian rate `r` the position is reset to the origin and the orientation to a fixed unit vector
`u0 = (sqrt(1-u0z^2), 0, u0z)`. With partial resetting, each event maps `r -> a r` (`0 <= a < 1`)
and still resets the orientation completely.

The steady excess kurtosis is the JCP definition of Pattanayak, Shee, Chaudhuri and Chaudhuri,
J. Chem. Phys. **163**, 244902 (2025),

```
Kst = <r^4> / mu4 - 1
mu4 = (tr C)^2 + 2 tr(C^2) + 2 |m|^2 tr C + 4 m^T C m + |m|^4
```

with `m = <r>` and `C` the covariance. Equivalently
`mu4 = <r^2>^2 + 2 Σ_ij <ri rj>^2 - 2 |m|^4`. `mu4` is `<r^4>` of the Gaussian with the same
mean and covariance, so `Kst = 0` for every Gaussian. In the manuscript the symbol is
\(\mathcal{K}^{\rm st}\); in the code the value is `Kst` (and `K`, the same number). The threshold
in the `(omega/r, u0z)` plane is `u0z^K`.

The retired raw normalization `<r^4>/<r^2>^2 - 5/3` is not the paper quantity. It is kept only as
`K_raw` on the hierarchy output, for comparison. It is nonzero for a displaced or anisotropic
Gaussian, and its partial-resetting limit `-2/3` is not what the paper reports.

## What Kst does in this model

Parameters below are `r = 1`, `v0 = 10` unless noted. `D/v0^2 = 0.01` is `D = 1`.

* Passive limit (`v0 = 0`, `a = 0`): `Kst = 1`. Ballistic limit (`D = D_r = omega = 0`, `a = 0`): `Kst = 7/5`.
  Straight run (`D_r -> 0`, `omega = 0`, `D/v0^2 = 0.01`): `Kst ≈ 1.42`.
* No onset torque. `Kst(D_r)` has a maximum even at `omega = 0`. For `omega/r ≲ 0.68`
  (`0.49` at `D/v0^2 = 0.1`) that maximum exists at every reset alignment.
* At `u0z = 0`, `omega/r = 2.5`, `D = 1` the maximum is `Kst ≈ 2.00` at `D_r ≈ 0.091`.
* No platykurtic regime under partial resetting. As `a -> 1`, `Kst -> 0` (a Gaussian) from above,
  in both the passive and ballistic limits and for the active particle. The old `-2/3` limit is not the Kst limit.
* The kurtosis window is still wider than the MSD window: `u0z^K ≈ 0.82` against `u0z* ≈ 0.51` at `omega/r = 2.5`.
* Fig. 6 hatches alignments that have an extra local maximum of topographic prominence `> 1e-3`.
  That region starts near `omega/r ≈ 0.7`, not only at strong torque.

## Repository layout

```
simulation/   Langevin simulation codes (Python + Numba)
slurm/        task generators and Slurm array scripts for each simulation campaign (run on the UVM VACC cluster)
analysis/     post-processing: pooling of replicas, estimators (MSD, variance, C_r, Kst), chi^2 comparisons
theory/       steady-state moment hierarchy (Kst) and phase-diagram thresholds
figures/      one script per paper figure (Figs. 1-8) plus helpers
data/         processed data and theory caches (see data/README.md)
```

### simulation/

All three codes use the same Cartesian integrator for the orientation on the unit sphere (no polar-angle
singularity, valid at `u0z = 1`): exact rotation about `z` by `omega*dt` for the torque, a geodesic step of
the projected Gaussian noise for rotational diffusion (renormalised), a midpoint position update, and a
reset with probability `1 - exp(-r dt)` per step. Errors are standard errors over independent groups of
particles (jackknife for `Kst`).

| File | Purpose |
|---|---|
| `partial_reset_sim.py` | Steady `<r^2>`, `<r>`, variance under complete (`a = 0`) and partial resetting (Figs. 2, 3) |
| `partial_reset_kurtosis_sim.py` | Same dynamics; records the mean, the second-moment tensor and `<r^4>`, and `Kst = <r^4>/mu4 - 1` (Figs. 4, 5) |
| `cr_sim.py` | Orientation autocorrelation `C_r(t) = <u(t).u0>` under orientation resetting (Fig. 1(e)-(g)) |

Each writes one JSON file with the parameters, the estimates with errors and the exact theory values.
Kurtosis runs store a 14-column `group_acc` (mean, six second moments, orientation moments, count, `<r^4>`).

### slurm/

Each subfolder is one campaign: `make_tasks*.py` writes `tasks.tsv` (one row per array task, including
seeds), `run_*.sbatch` runs one row per array index, `test_*.sbatch` is a short validation job.

| Folder | Paper figure | Simulation code |
|---|---|---|
| `partial/` | Fig. 3(a),(b); the `a = 0` rows also give Fig. 2(a) | `partial_reset_sim.py` |
| `astar/` | Fig. 3(d) (`D = 0`, around the `a*` boundary) | `partial_reset_sim.py` |
| `final_rev/` | Fig. 1(e)-(g) (`tasks_cr.tsv`), Fig. 2(b) and the large-`D_r` top-up of Fig. 2(a) (`tasks_msd.tsv`) | `cr_sim.py`, `partial_reset_sim.py` |
| `kurtosis_limits/` | Fig. 5(a) (passive and ballistic limits of `Kst`) | `partial_reset_kurtosis_sim.py` |
| `kurtosis_active/` | Figs. 4 and 5(b),(c) | `partial_reset_kurtosis_sim.py` |

### analysis/

| File | Purpose |
|---|---|
| `collect_partial.py` | Tables of MSD, variance, `|<r>|^2` (with theory columns) from `partial/` and `astar/` results |
| `collect_msd.py` | Pools the `final_rev` MSD replicas into the Fig. 2 data; writes the chi^2 summary `msd_agreement.txt` |
| `collect_kurtosis.py` | Pools replicas of the kurtosis-limit runs (jackknife error of `Kst`) for Fig. 5(a) |
| `collect_kurtosis_active.py` | Pools replicas of the active kurtosis scans S1-S4 for Figs. 4, 5(b),(c); adds the hierarchy `Kst` |
| `analyze_kurtosis_sims.py` | Chi^2 comparison of all Langevin `Kst` values with the moment hierarchy (`sim_vs_theory.txt`) |
| `mc_check_kurtosis.py` | Optional independent Langevin cross-check of the hierarchy `Kst` (parallel Numba, not production data) |

The `C_r(t)` comparison (max deviation, chi^2/n) is computed and printed by `cr_sim.py` itself.

### theory/

| File | Purpose |
|---|---|
| `hierarchy.py` | Steady moment hierarchy up to fourth order. `solve(...)` returns `<r^2>`, `<r^4>`, `mu4`, `Kst` (and `K`, the same value). `K_raw` is the retired `5/3` normalization and is not a paper quantity. `msd_exact(...)` is the closed-form MSD |
| `theory_grids.py` | `Kst` curves, map and ridges for Figs. 4, 5 -> `data/theory/theory_kurtosis.npz` |
| `phase2.py` | `u0z^K(omega/r)` from the interior-maximum definition, and the prominence `> 1e-3` local-maximum boundary for Fig. 6 -> `data/theory/phase2.npz` |
| `phase_thresholds.py` | Independent scan of the same thresholds, including the largest `omega/r` at which the maximum still exists for every alignment |

The exact MSD formulas, the `u0z*` threshold and the `a*` boundary live in
`figures/msd_partial_common.py` and `figures/astar_common.py`, which also run analytic self-checks.

### figures/

| Script | Paper figure | Output (`figures/output/`) | Inputs |
|---|---|---|---|
| `fig1.py` | Fig. 1: schematic, deterministic paths, sample trajectories, `C_r(t)` | `fig1_final_rev.{pdf,png}` | `slurm/final_rev/results_cr/*.json` |
| `fig2.py` | Fig. 2: steady MSD under complete resetting | `fig2_msd_final_rev.*` | `data/msd_pooled` |
| `fig3.py` | Fig. 3: partial resetting and the `a*` boundary | `fig3_partial_final_rev.*` | `data/partial`, `data/astar` |
| `fig4.py` | Fig. 4: `Kst`, complete resetting | `fig4.{pdf,png}` | `data/theory/theory_kurtosis.npz`, `data/kurtosis_active` |
| `fig5.py` | Fig. 5: `Kst`, partial resetting | `fig5.{pdf,png}` | `data/theory/theory_kurtosis.npz`, `data/kurtosis_limits`, `data/kurtosis_active` |
| `fig6.py` | Fig. 6: nonmonotonic regimes in the (`omega/r`, `u0z`) plane | `fig6.{pdf,png}` | `data/theory/phase2.npz` |
| `fig7.py` | Fig. 7 (appendix): exact MSD cuts at `D = 0` | `fig_app_msd.*` | none (theory only) |
| `fig8.py` | Fig. 8 (appendix): steady position distributions | `fig8.{pdf,png}` | `data/posdist/samples_*.npy` (not in git) |

Axis labels use `\(\mathcal{K}^{\rm st}\)`. Langevin symbols are drawn only when the collected
tables are present. The tracked `fig4`–`fig6` and `fig8` files are the manuscript renderings
(with the renewal-sample symbols on Figs. 4 and 5). Re-running `fig4.py` or `fig5.py` without
those tables redraws the hierarchy curves only. Re-running `fig8.py` needs the position-sample
pools. `kst_style.py` holds the shared style.

The manuscript has Figs. 1–8. There is no Fig. 9.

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

Langevin runs — production campaigns, parameter sweeps, smoke tests and single-step checks —
are submitted to the UVM VACC cluster with the Slurm scripts in `slurm/`. They are not launched
locally. From a login node, after `rsync` of this repository to the project scratch directory:

```bash
cd slurm/kurtosis_limits
sbatch -A <account> test_kurtosis.sbatch          # short Kst check in the closed limits
python make_tasks_kurtosis.py                     # writes tasks.tsv; task lists are git-ignored
sbatch -A <account> --array=0-$(( $(wc -l < tasks.tsv) - 2 )) run_kurtosis.sbatch
```

Defaults inside the Python entry points: `r = 1`, `omega = 2.5`, `D = 1`, `v0 = 10`; `--dt 0` and
`--teq 0` choose the time step and the equilibration time automatically. Each run prints the
estimates next to the exact theory. In the two closed limits the kurtosis run prints `Kst` next to
`(1-a^2)/(1+a^2)` or the ballistic formula above.

Production example (Fig. 3(a),(b)):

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

# 2. theory caches for Figs. 4-6 are already in data/theory/ (manuscript Kst scan).
#    Regenerating them solves the moment hierarchy on a dense grid. That is not a
#    Langevin run; if it is redone, do it on a VACC compute node:
#    python theory/theory_grids.py 4 && python theory/phase2.py 4

# 3. figures -> figures/output/
for f in 1 2 3 4 5 6 7 8; do python figures/fig$f.py; done
```

`python theory/hierarchy.py` checks the passive, ballistic, straight-run and circling limits of `Kst`
and that a Gaussian sample has `Kst ≈ 0`.

Figure 7 and panels (a)-(d) of Fig. 1 need no simulation data. Panel (c) of Fig. 3 is pure theory.
Figs. 4–6 read the tracked theory caches and add Langevin symbols when `data/kurtosis_active` and
`data/kurtosis_limits` exist. Fig. 8 reads `data/posdist/` and is not regenerated from the repository alone.

## Notes

* Paper figure numbers refer to the current manuscript (Figs. 1–8). Some docstrings and comments keep the
  VACC job numbers of the production runs for provenance.
* Raw simulation output, Slurm logs and processed sample tables are not part of the repository.
  The tracked theory caches and the manuscript renderings of Figs. 4, 5, 6 and 8 are.
* No license has been chosen yet; until one is added, all rights are reserved by the authors.
