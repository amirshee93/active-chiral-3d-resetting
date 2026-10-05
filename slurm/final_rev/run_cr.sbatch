#!/bin/bash
# Final revision: C_r(t) for Fig. 1(e)-(g) with the exact-rotation Cartesian integrator (cr_sim.py).
#   sbatch --array=0-8 --export=ALL,TASKS=tasks_cr.tsv run_cr.sbatch
#SBATCH --job-name=atp3d_frev_cr
##SBATCH --account=<your_allocation>   # enable and set, or pass: sbatch -A <account> ...
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results_cr
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "${NUMBA_CACHE_DIR}"
PY="${PY:-python3}"                                   # override: PY=/path/to/python sbatch ...
SIM_DIR="${SIM_DIR:-${SLURM_SUBMIT_DIR}/../../simulation}"   # simulation/ of this repo
TASKS="${TASKS:-tasks_cr.tsv}"
LINE=$(awk -F"\t" -v i="${SLURM_ARRAY_TASK_ID}" 'NR>1 && $1==i' "${TASKS}")
if [[ -z "${LINE}" ]]; then echo "no task for index ${SLURM_ARRAY_TASK_ID}"; exit 1; fi
IFS=$'\t' read -r IDX TAG W UZ N G DT T SDT SEED <<<"${LINE}"
OUT="results_cr/${TAG}.json"
if [[ "${TASKS}" == *test* ]]; then OUT="results_test/${TAG}.json"; fi
if [[ -s "${OUT}" ]]; then echo "exists: ${OUT}"; exit 0; fi
echo "host=$(hostname) task=${IDX} tag=${TAG} start=$(date)"
"${PY}" "${SIM_DIR}/cr_sim.py" --omega "${W}" --uz0 "${UZ}" --N "${N}" --groups "${G}" --dt "${DT}" --T "${T}" \
    --sample-dt "${SDT}" --seed "${SEED}" --out "${OUT}"
rm -rf "${NUMBA_CACHE_DIR}"
echo "TASK_OK ${TAG} end=$(date)"
