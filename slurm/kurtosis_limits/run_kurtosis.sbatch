#!/bin/bash
# Fig. 5(a) Langevin runs: excess kurtosis Kst vs a in the passive and
# ballistic limits of partial resetting.
#   cd slurm/kurtosis_limits
#   python make_tasks_kurtosis.py
#   sbatch --array=0-$(( $(wc -l < tasks.tsv) - 2 )) run_kurtosis.sbatch
#SBATCH --job-name=atp3d_kurt
##SBATCH --account=<your_allocation>   # enable and set, or pass: sbatch -A <account> ...
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=01:00:00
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

LINE=$(awk -F"\t" -v i="${SLURM_ARRAY_TASK_ID}" 'NR>1 && $1==i' tasks.tsv)
if [[ -z "${LINE}" ]]; then echo "no task for index ${SLURM_ARRAY_TASK_ID}"; exit 1; fi
IFS=$'\t' read -r IDX TAG CASE A R D DR OMEGA V0 UZ N G DT TEQ TMEAS SEED <<<"${LINE}"
OUT="results/${TAG}.json"
if [[ -s "${OUT}" ]]; then echo "exists: ${OUT}"; exit 0; fi
echo "host=$(hostname) task=${IDX} tag=${TAG} start=$(date)"
"${PY}" "${SIM_DIR}/partial_reset_kurtosis_sim.py" --a "${A}" --r "${R}" --D "${D}" --Dr "${DR}" --omega "${OMEGA}" \
    --v0 "${V0}" --uz0 "${UZ}" --N "${N}" --groups "${G}" --dt "${DT}" --teq "${TEQ}" \
    --tmeas "${TMEAS}" --seed "${SEED}" --out "${OUT}"
rm -rf "${NUMBA_CACHE_DIR}"
echo "TASK_OK ${TAG} end=$(date)"
