# data/

Processed data and theory tables read by the scripts in `figures/`. All Langevin values are pooled estimates with
standard errors over independent groups of particles. Parameters are `r = 1`, `omega = 2.5`, `D = 1`, `v0 = 10`
unless a file name or header says otherwise.

| Path | Content | Written by | Used by |
|---|---|---|---|
| `fig1/results_cr/CR_w=<omega>_uz0=<u0z>.json` | orientation correlation `C_r(t)` (Langevin and theory), `D_r = 0.5` | `simulation/cr_sim.py` (`slurm/complete_reset`) | Fig. 1(e)-(g) |
| `fig2/msd_pooled/fig2a_uz0=<u0z>.dat` | `D_r`, `<r^2>^st`, error, theory, flag for the large-`D_r` points | `analysis/collect_msd.py` | Fig. 2(a) |
| `fig2/msd_pooled/fig2b_Dr=<D_r>.dat` | `u0z`, `<r^2>^st`, error, theory | `analysis/collect_msd.py` | Fig. 2(b) |
| `fig2/msd_pooled/msd_agreement.txt` | summary of the Fig. 2 comparison | `analysis/collect_msd.py` | none |
| `fig2/density_Dr=<D_r>.npz` | 2D histograms of the steady position `(x, z)` (2,000,000 Langevin samples, `u0z = 0`): `H2` on the plotted window, `Hw` on `[-60, 60]^2` | `simulation/density_samples.py` + `analysis/fig2_density_histograms.py` | Fig. 2(c)-(e) |
| `fig3/partial/full_vs_a_Dr=0.5_uz0=<u0z>.dat`, `full_vs_Dr_partial_a=<a>_uz0=<u0z>.dat` | `x`, `<r^2>^st`, error, variance, error, variance·(1-a²), `|<r>|^2`, error, and the three theory values | `analysis/collect_partial.py` (`slurm/partial`) | Figs. 2(a), 3(a),(b) |
| `fig3/astar/full_vs_Dr_partial_a=<a>_uz0=<u0z>.dat` | same columns, `D = 0` | `analysis/collect_partial.py` (`slurm/astar`) | Fig. 3(d) |
| `fig3/position_only_reset.json` | `<r^2>^st` under position-only resetting `(r,u) -> (a r,u)`, `a = 0, 0.5, 0.9` | `simulation/position_only_reset_sim.py` | Fig. 3(e) |
| `kurtosis/K_vs_*.dat` | excess kurtosis `K^st` (see below) | `analysis/convert_kurtosis.py` | Figs. 4, 5 |
| `kurtosis/pooled_legacy/K_vs_*.dat` | the pooled kurtosis runs as collected (see below) | `analysis/collect_kurtosis*.py` | `analysis/convert_kurtosis.py` |
| `theory/fig4_theory.npz` | `K^st` curves, map and ridges | `theory/fig4_theory.py` | Fig. 4 |
| `theory/phase2.npz` | `u0z^K(omega/r)`, key `uK` with columns `D`, `omega/r`, `u0z^K` | `theory/phase2.py` | Figs. 6(a), 8 |
| `theory/phase_b_bis.npz` | `a^K(u0z)` at `omega/r = 2.5`, key `aK` with columns `D`, `u0z`, `a^K` | `theory/phase_b.py` | Figs. 6(b), 8 |
| `theory/fig8_theory.json` | `<r^2>^st` and `K^st` at the five regime points of Fig. 8 | `theory/fig8_theory.py` | Fig. 8 |
| `fig8/histograms.npz` | histograms of `|r|` and of `s = |r|/<r^2>^{1/2}`, sample `K^st` and MSD (500,000 Langevin samples per set) | `simulation/renewal_samples.py` + `analysis/fig8_histograms.py` | Fig. 8 |

## Kurtosis tables

The figures use the excess kurtosis of the manuscript,

    K^st = <r^4> / mu_4 - 1,   mu_4 = <r^2>^2 + 2 sum_ij <r_i r_j>^2 - 2 |<r>|^4,

which equals 1 for a passive particle under complete resetting. The Langevin runs behind Figs. 4 and 5 recorded
the pooled `<r^4>` with its error. `analysis/convert_kurtosis.py` divides them by `mu_4` from theory at each point:
the exact closed forms in the ballistic and passive limits, and the moment hierarchy (`theory/hier.py`) for the
active points. The resulting tables in `data/kurtosis/` have the columns

    x  Kst  Kst_err  Kst_th  msd  msd_err  msd_th  r4  r4_err  r4_th  mu4_th  N  groups

where `x` is `a`, `D_r` or `u0z` as stated in each header. The `K` column of the tables in `pooled_legacy/` uses an
older normalisation and is not used anywhere.

## Not tracked

`data/samples/` holds the raw position samples (about 140 MB) from `simulation/density_samples.py` and
`simulation/renewal_samples.py`; the tracked histograms are computed from them. The per-task JSON output of the
Slurm campaigns stays in `slurm/*/results*/` and is not tracked either.
