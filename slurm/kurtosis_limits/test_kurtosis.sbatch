#!/bin/bash
# Fig. 5(a) validation on VACC: Kst in the passive and ballistic limits, dt bias, timing.
#SBATCH --job-name=atp3d_kurt_test
##SBATCH --account=<your_allocation>   # enable and set, or pass: sbatch -A <account> ...
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=01:00:00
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
B="--Dr 0 --omega 0 --D 0 --v0 10 --uz0 0.5"
P="--Dr 0 --omega 0 --D 1 --v0 0 --uz0 0.5"
$PY "$SIM_DIR/partial_reset_kurtosis_sim.py" $P --a 0.5  --N 8000  --tmeas 100 --seed 31 --out test/p05.json
$PY "$SIM_DIR/partial_reset_kurtosis_sim.py" $B --a 0.0  --N 40000 --tmeas 200 --seed 32 --out test/b00.json
$PY "$SIM_DIR/partial_reset_kurtosis_sim.py" $B --a 0.5  --N 40000 --tmeas 200 --seed 33 --out test/b05.json
$PY "$SIM_DIR/partial_reset_kurtosis_sim.py" $B --a 0.5  --N 40000 --tmeas 200 --dt 4e-3 --seed 34 --out test/b05_dt4.json
$PY "$SIM_DIR/partial_reset_kurtosis_sim.py" $B --a 0.9  --N 40000 --tmeas 200 --seed 35 --out test/b09.json
$PY "$SIM_DIR/partial_reset_kurtosis_sim.py" $P --a 0.9  --N 4000  --tmeas 100 --seed 36 --out test/p09.json
rm -rf "${NUMBA_CACHE_DIR}"
echo TEST_OK
