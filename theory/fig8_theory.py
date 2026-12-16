#!/usr/bin/env python
"""Theory values printed in Fig. 8: steady-state MSD <r^2>^st (closed form, theory/msd_closed_form.py) and K^st
(moment hierarchy theory/hier.py) at the five regime points of Fig. 6, for a range of D_r.
r=1, D=1, v0=10.  Usage (repo root):  python theory/fig8_theory.py   ->  data/theory/fig8_theory.json
"""
import sys, json
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'theory'))
from msd_closed_form import msd_partial
import hier

PTS = [  # key, omega/r, u0z, a
    ('onlyK_weak', 0.3, 0.0, 0.0),
    ('both', 2.5, 0.0, 0.0),
    ('onlyK', 2.5, 0.6, 0.0),
    ('onlyMSD', 2.5, 0.0, 0.6),
    ('bothmono', 2.5, 1.0, 0.0),
]
DRS = [1e-3, 0.01, 0.05, 0.1, 0.2, 0.33, 0.5, 1.0, 2.0, 10.0, 100.0]

if __name__ == '__main__':
    solve, _ = hier.numeric_solver(4)
    out = {}
    for name, w, uz, a in PTS:
        out[name] = []
        for Dr in DRS:
            s = solve(10., 1., Dr, w, 1., a, uz)
            out[name].append(dict(Dr=Dr, r2=float(msd_partial(Dr, 1, w, 1, 10, uz, a)), r2_hier=float(s['r2']),
                                  K=float(s['K']), m=float(np.linalg.norm(s['mean']))))
    dst = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / 'data' / 'theory' / 'fig8_theory.json'
    json.dump(out, open(dst, 'w'), indent=1); print('wrote', dst)
