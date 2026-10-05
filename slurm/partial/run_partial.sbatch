#!/bin/bash
# Partial-resetting Langevin runs: Fig. 3(a),(b) (and the a=0 points of Fig. 2(a)).
#   cd slurm/partial
#   python make_tasks.py            # writes tasks.tsv
#   sbatch --array=0-$(( $(wc -l < tasks.tsv) - 2 )) run_partial.sbatch
#SBATCH --job-name=atp3d_partial
##SBATCH --account=<your_allocation>   # enable and set, or pass: sbatch -A <account> ...
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs results

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "${NUMBA_CACHE_DIR}"
PY="${PY:-python3}"                                   # override: PY=/path/to/python sbatch ...
SIM_DIR="${SIM_DIR:-${SLURM_SUBMIT_DIR}/../../simulation}"   # simulation/ of this repo

LINE=$(awk -F'\t' -v i="${SLURM_ARRAY_TASK_ID}" 'NR>1 && $1==i' tasks.tsv)
if [[ -z "${LINE}" ]]; then echo "no task for index ${SLURM_ARRAY_TASK_ID}"; exit 1; fi
IFS=$'\t' read -r IDX TAG SCAN DR A UZ N DT TEQ TMEAS SEED <<<"${LINE}"
OUT="results/${TAG}.json"
if [[ -s "${OUT}" ]]; then echo "exists: ${OUT}"; exit 0; fi
echo "host=$(hostname) task=${IDX} tag=${TAG} start=$(date)"
"${PY}" "${SIM_DIR}/partial_reset_sim.py" --Dr "${DR}" --a "${A}" --uz0 "${UZ}" --N "${N}" \
    --dt "${DT}" --teq "${TEQ}" --tmeas "${TMEAS}" --seed "${SEED}" --out "${OUT}"
rm -rf "${NUMBA_CACHE_DIR}"
echo "TASK_OK ${TAG} end=$(date)"
