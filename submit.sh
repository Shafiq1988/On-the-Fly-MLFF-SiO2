#!/bin/bash
#SBATCH --job-name=mlff-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=128
#SBATCH --time=72:00:00
#SBATCH --partition=small
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=1
: "${VASP_GAM:?Set VASP_GAM to the licensed Gamma executable}"
: "${MLFF_TOOL:?Set MLFF_TOOL to the absolute path of mlff.py}"
if [[ -n ${VASP_ENV:-} ]]; then source "$VASP_ENV"; fi
test -x "$VASP_GAM"
python3 "$MLFF_TOOL" validate . --licensed
set -o noclobber
sha256sum POSCAR INCAR KPOINTS POTCAR > INPUT_SHA256SUMS
srun --distribution=block:block "$VASP_GAM" > vasp.stdout
python3 "$MLFF_TOOL" check .
printf 'job_id=%s\n' "$SLURM_JOB_ID" > VASP_COMPLETE
