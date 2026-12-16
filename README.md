# Noise-enhanced spreading of a helical swimmer under stochastic resetting

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25281169.svg)](https://doi.org/10.5281/zenodo.25281169)

Code and data for the manuscript

> **Noise-enhanced spreading of a helical swimmer under stochastic resetting**
> Amir Shee, Anweshika Pattanayak and P. S. Pal
> SciPost Physics (submitted)

Amir Shee and Anweshika Pattanayak contributed equally.
Affiliations: Department of Physics, University of Vermont (A.S.); Department of Theoretical Physics, Tata Institute of
Fundamental Research, Mumbai (A.P.); School of Computational Sciences, Korea Institute for Advanced Study, Seoul (P.S.P.).

The repository contains the Langevin simulation codes, the Slurm campaigns, the processed data, the theory
(closed forms and the steady moment hierarchy) and one script per manuscript figure. Every figure of the
manuscript can be rebuilt from the data in this repository in under a minute.

## Model

A three-dimensional chiral active Brownian particle with self-propulsion speed `v0`, translational diffusion
`D`, rotational diffusion `D_r` and a constant torque that makes the heading precess about `z` at frequency
`omega`. At rate `r` the particle is reset, `(r, u) -> (a r, u0)` with `u0 = (sqrt(1-u0z^2), 0, u0z)`:
`a = 0` is complete resetting, `0 < a < 1` partial resetting. Defaults: `r = 1`, `omega = 2.5`, `D = 1`, `v0 = 10`.

Quantities, in the notation of the manuscript:

| Symbol | Meaning |
|---|---|
| `<r^2>^st` | steady-state MSD |
| `S_zz = <u_z^2>^st` | steady-state axial orientational fraction |
| `K^st = <r^4>/mu_4 - 1` | excess kurtosis, `mu_4 = <r^2>^2 + 2 sum_ij <r_i r_j>^2 - 2 |<r>|^4`; passive complete resetting gives `K^st = 1` |
| `u0z^star`, `a^star` | thresholds for a maximum of `<r^2>^st` in `D_r` |
| `u0z^K`, `a^K` | thresholds for a maximum of `K^st` in `D_r` |

## Figures

| Figure | Content | Script | Data |
|---|---|---|---|
| Fig. 1 | model schematic, helical paths, sample trajectories, orientation correlation `C_r(t)` | `figures/fig1.py` | `data/fig1/results_cr/` |
| Fig. 2 | `<r^2>^st` under complete resetting vs `D_r` and `u0z`; steady position densities | `figures/fig2.py` | `data/fig2/` |
| Fig. 3 | partial resetting: `<r^2>^st` vs `a` and `D_r`, the boundary `a^star`, position-only resetting | `figures/fig3.py` | `data/fig3/` |
| Fig. 4 | `K^st` under complete resetting and its `(D_r, u0z)` map | `figures/fig4.py` | `data/kurtosis/`, `data/theory/fig4_theory.npz` |
| Fig. 5 | `K^st` under partial resetting: ballistic and passive limits, `a` and `D_r` dependence | `figures/fig5.py` | `data/kurtosis/` |
| Fig. 6 | regimes in the `(omega/r, u0z)` and `(a, u0z)` planes | `figures/fig6.py` | `data/theory/phase2.npz`, `data/theory/phase_b_bis.npz` |
| Fig. 7 | appendix: `<r^2>^st` at `D = 0` vs `omega`, `r` and `D_r` (theory only) | `figures/fig7.py` | none |
| Fig. 8 | steady position distributions in the five regimes of Fig. 6 | `figures/fig8.py` | `data/fig8/`, `data/theory/` |

In every figure, lines are theory and symbols are Langevin simulations. Each script writes
`figures/output/figN.pdf` and `figures/output/figN.png`; the rendered files are tracked for reference.

## Reproducing the figures

Requirements: Python 3.10 or newer with the packages in `requirements.txt` (numpy, scipy, numba,
matplotlib, sympy). Tested with Python 3.13, numpy 2.5, scipy 1.18, numba 0.68, matplotlib 3.11 and sympy 1.14.

```bash
git clone https://github.com/amirshee93/active-chiral-3d-resetting.git
cd active-chiral-3d-resetting
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
for n in 1 2 3 4 5 6 7 8; do python figures/fig$n.py; done      # -> figures/output/
```

The scripts read only the files under `data/`. Figs. 4 and 5 solve the moment hierarchy for a few
curves at run time; the eight figures take well under a minute in total on an 8-core machine.

## Repository layout

```
figures/      one script per manuscript figure (fig1.py ... fig8.py); astar_common.py (a^star boundary, Fig. 3)
theory/       hier.py             steady moment hierarchy up to fourth order (symbolic; used by the figures)
              hierarchy.py        independent numerical implementation of the same hierarchy (used by analysis/)
              msd_closed_form.py  closed-form <r^2>^st, complete and partial resetting
              fig4_theory.py, phase2.py, phase_b.py, fig8_theory.py  -> theory tables in data/theory/
simulation/   partial_reset_sim.py           <r^2>^st, <r>, variance (Figs. 2, 3)
              partial_reset_kurtosis_sim.py  <r^4> and the second-moment tensor (Figs. 4, 5)
              cr_sim.py                      orientation correlation C_r(t) (Fig. 1)
              position_only_reset_sim.py     position-only resetting (r,u) -> (a r,u) (Fig. 3(e))
              density_samples.py             steady positions for the densities of Fig. 2(c)-(e)
              renewal_samples.py             steady positions for the distributions of Fig. 8
slurm/        Slurm campaigns: make_tasks*.py writes the task list, run_*.sbatch runs one row per array index
analysis/     pooling of the simulation output into the tables in data/, kurtosis conversion, histograms
data/         processed data and theory tables read by the figure scripts (see data/README.md)
```

The two hierarchy implementations give the same `<r^2>^st` and `K^st` to round-off.

All Langevin codes use the same Cartesian integrator for the heading on the unit sphere (valid at `u0z = 1`):
exact rotation about `z` by `omega dt`, a geodesic step of the projected rotational noise (renormalised), and a
reset with probability `1 - exp(-r dt)` per step. `density_samples.py` and `renewal_samples.py` draw steady
positions directly: the time since the last reset is exponential with rate `r`, and the particle is integrated
from the reset state for that time.

### Slurm campaigns

| Folder | Figure | Code |
|---|---|---|
| `slurm/complete_reset/` | Fig. 1(e)-(g) (`tasks_cr.tsv`), Fig. 2(b) and the large-`D_r` points of Fig. 2(a) (`tasks_msd.tsv`) | `cr_sim.py`, `partial_reset_sim.py` |
| `slurm/partial/` | Fig. 3(a),(b); the `a = 0` rows also give Fig. 2(a) | `partial_reset_sim.py` |
| `slurm/astar/` | Fig. 3(d) (`D = 0`) | `partial_reset_sim.py` |
| `slurm/kurtosis_limits/` | Fig. 5(a) | `partial_reset_kurtosis_sim.py` |
| `slurm/kurtosis_active/` | Figs. 4 and 5(b),(c) | `partial_reset_kurtosis_sim.py` |

Example (Fig. 3(a),(b)):

```bash
cd slurm/partial
python make_tasks.py                                    # writes tasks.tsv (git-ignored)
sbatch -A <account> --array=0-$(( $(wc -l < tasks.tsv) - 2 )) run_partial.sbatch
```

The batch scripts call `python3` and the codes in `../../simulation`; override with `PY=/path/to/python` and
`SIM_DIR=/path/to/simulation`. Set the account with `-A <account>` or in the `#SBATCH` header.

### From raw output to the tables in data/

```bash
python analysis/collect_partial.py slurm/partial/results data/fig3/partial
python analysis/collect_partial.py slurm/astar/results   data/fig3/astar
python analysis/collect_msd.py                                   # -> data/fig2/msd_pooled
python analysis/convert_kurtosis.py                              # data/kurtosis/pooled_legacy -> data/kurtosis
python simulation/position_only_reset_sim.py 2000 200            # -> data/fig3/position_only_reset.json
python simulation/position_only_reset_sim.py --topup
python simulation/density_samples.py 0.01 2000000 12             # -> data/samples/ (not tracked)
python simulation/density_samples.py 0.33 2000000 11
python simulation/density_samples.py 10   2000000 13
python analysis/fig2_density_histograms.py                       # -> data/fig2/density_Dr=*.npz
python simulation/renewal_samples.py                             # -> data/samples/ (not tracked)
python analysis/fig8_histograms.py                               # -> data/fig8/histograms.npz
python theory/fig4_theory.py && python theory/phase2.py && python theory/phase_b.py && python theory/fig8_theory.py
```

The position samples in `data/samples/` (about 140 MB) are not tracked; the tracked histograms are computed
from them. `theory/phase2.py` and `theory/phase_b.py` take several minutes on 8 cores.

## Citation

See `CITATION.cff`. Please cite the manuscript when you use this code or data.

How to cite: Shee, A., Pattanayak, A. and Pal, P. S., *Noise-enhanced spreading of a helical swimmer under stochastic resetting*,
code and data, Zenodo (2026), [doi:10.5281/zenodo.25281169](https://doi.org/10.5281/zenodo.25281169)
(all versions); version v1.0: [doi:10.5281/zenodo.25281170](https://doi.org/10.5281/zenodo.25281170).

## License

MIT; see `LICENSE`.
