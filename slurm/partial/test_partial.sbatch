#!/bin/bash
# Short validation job: three points vs theory, and timing (ns per particle-step).
#SBATCH --job-name=atp3d_test
##SBATCH --account=<your_allocation>   # enable and set, or pass: sbatch -A <account> ...
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:20:00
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
$PY "$SIM_DIR/partial_reset_sim.py" --Dr 0.5 --a 0   --uz0 0 --N 10000 --tmeas 50 --seed 11 --out test/t_a0_uz0.json
$PY "$SIM_DIR/partial_reset_sim.py" --Dr 0.5 --a 0.6 --uz0 0 --N 10000 --tmeas 50 --seed 12 --out test/t_a0.6_uz0.json
$PY "$SIM_DIR/partial_reset_sim.py" --Dr 0.5 --a 0.9 --uz0 1 --N 10000 --tmeas 50 --seed 13 --out test/t_a0.9_uz1.json
echo TEST_OK
