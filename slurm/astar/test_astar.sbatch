#!/bin/bash
# Fig. 3(c),(d) (a* boundary) validation at D=0: theory match, dt bias at large Dr, timing.
#SBATCH --job-name=atp3d_astar_test
##SBATCH --account=<your_allocation>   # enable and set, or pass: sbatch -A <account> ...
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs test
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
PY="${PY:-python3}"                                   # override: PY=/path/to/python sbatch ...
SIM_DIR="${SIM_DIR:-${SLURM_SUBMIT_DIR}/../../simulation}"   # simulation/ of this repo
echo "host=$(hostname) $(lscpu | grep "Model name")"
$PY "$SIM_DIR/partial_reset_sim.py" --D 0 --Dr 0.1 --a 0.5 --uz0 0.3 --N 6000 --tmeas 60 --seed 21 --out test/t1.json
$PY "$SIM_DIR/partial_reset_sim.py" --D 0 --Dr 0.1 --a 0.9 --uz0 0.3 --N 4000 --tmeas 60 --seed 22 --out test/t2.json
$PY "$SIM_DIR/partial_reset_sim.py" --D 0 --Dr 27 --a 0.5 --uz0 0.3 --N 3000 --tmeas 60 --dt 1.85e-4 --seed 23 --out test/t3.json
$PY "$SIM_DIR/partial_reset_sim.py" --D 0 --Dr 27 --a 0.5 --uz0 0.3 --N 3000 --tmeas 60 --dt 7.4e-4 --seed 24 --out test/t4.json
rm -rf "${NUMBA_CACHE_DIR}"
echo TEST_OK
