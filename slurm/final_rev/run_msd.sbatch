#!/bin/bash
# Final revision: complete-resetting MSD for Fig. 2(a) top-up and Fig. 2(b), Cartesian partial_reset_sim.py at a=0.
#   cd slurm/final_rev
#   sbatch --array=0-$(( $(wc -l < tasks_msd.tsv) - 2 )) --export=ALL,TASKS=tasks_msd.tsv run_msd.sbatch
#SBATCH --job-name=atp3d_frev_msd
##SBATCH --account=<your_allocation>   # enable and set, or pass: sbatch -A <account> ...
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results_msd
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "${NUMBA_CACHE_DIR}"
PY="${PY:-python3}"                                   # override: PY=/path/to/python sbatch ...
SIM_DIR="${SIM_DIR:-${SLURM_SUBMIT_DIR}/../../simulation}"   # simulation/ of this repo
TASKS="${TASKS:-tasks_msd.tsv}"
LINE=$(awk -F"\t" -v i="${SLURM_ARRAY_TASK_ID}" 'NR>1 && $1==i' "${TASKS}")
if [[ -z "${LINE}" ]]; then echo "no task for index ${SLURM_ARRAY_TASK_ID}"; exit 1; fi
IFS=$'\t' read -r IDX TAG CASE A R D DR OMEGA V0 UZ N G DT TEQ TMEAS SEED <<<"${LINE}"
OUT="results_msd/${TAG}.json"
if [[ "${TASKS}" == *test* ]]; then OUT="results_test/${TAG}.json"; fi
if [[ -s "${OUT}" ]]; then echo "exists: ${OUT}"; exit 0; fi
echo "host=$(hostname) task=${IDX} tag=${TAG} start=$(date)"
"${PY}" "${SIM_DIR}/partial_reset_sim.py" --a "${A}" --r "${R}" --D "${D}" --Dr "${DR}" --omega "${OMEGA}" \
    --v0 "${V0}" --uz0 "${UZ}" --N "${N}" --groups "${G}" --dt "${DT}" --teq "${TEQ}" \
    --tmeas "${TMEAS}" --seed "${SEED}" --out "${OUT}"
rm -rf "${NUMBA_CACHE_DIR}"
echo "TASK_OK ${TAG} end=$(date)"
