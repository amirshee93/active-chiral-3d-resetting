# data/

Processed simulation data and theory caches go here. Raw simulation pools and the
collected `.dat` tables are git-ignored. The Kst theory caches used by Figs. 4–6 are
tracked because they are small and are the manuscript curves:

| Path | Produced by | Used by |
|---|---|---|
| `data/partial/` | `analysis/collect_partial.py slurm/partial/results data/partial` | Figs. 2(a), 3(a),(b); `collect_msd.py` |
| `data/astar/` | `analysis/collect_partial.py slurm/astar/results data/astar` | Fig. 3(d) |
| `data/msd_pooled/` | `analysis/collect_msd.py` (reads `slurm/final_rev/results_msd`, `data/partial`) | Fig. 2 |
| `data/kurtosis_limits/` | `analysis/collect_kurtosis.py slurm/kurtosis_limits/results data/kurtosis_limits` | Fig. 5(a) symbols |
| `data/kurtosis_active/` | `analysis/collect_kurtosis_active.py slurm/kurtosis_active/results data/kurtosis_active` | Figs. 4, 5(b),(c) symbols |
| `data/posdist/` | steady position samples `samples_Dr=<Dr>.npy`, `samples_Dr=<Dr>_a=<a>.npy` (not in git) | Fig. 8 |
| `data/theory/theory_kurtosis.npz` | `theory/theory_grids.py` | Figs. 4, 5 |
| `data/theory/phase2.npz` | manuscript scan shipped with the repo; `theory/phase2.py` regenerates it on a compute node | Fig. 6 |
| `data/theory/phase_thresholds.npz` | `theory/phase_thresholds.py` on a compute node (not shipped) | cross-check of Fig. 6 |

Fig. 1(e)-(g) reads the raw C_r(t) JSON files directly from `slurm/final_rev/results_cr/`.

`theory_kurtosis.npz` and `phase2.npz` store the JCP excess kurtosis \(K^{\rm st}\), not the
retired raw normalization \(\langle r^4\rangle/\langle r^2\rangle^2-5/3\).
