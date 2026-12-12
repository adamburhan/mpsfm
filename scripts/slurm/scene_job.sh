#!/bin/bash
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

# One array task = one scene: every mode, config and repeat in sequence, so
# the per-scene feature/depth cache is never shared between tasks.
# Usage: scene_job.sh <experiment> <repo>   (array index in SLURM_ARRAY_TASK_ID)

name=$1
repo=$2
source "$repo/experiments/$name.sh"
scene=${SCENES[$SLURM_ARRAY_TASK_ID]}
if [ -z "$scene" ]; then
    echo "no scene for task $SLURM_ARRAY_TASK_ID in $name"
    exit 1
fi

module load singularity
# writable caches outside the read-only sif
export SINGULARITYENV_TORCH_HOME=$SCRATCH/mpsfm/torch-cache
export SINGULARITYENV_CUPY_CACHE_DIR=$SCRATCH/mpsfm/cupy_cache
export SINGULARITYENV_MPLCONFIGDIR=/tmp/mpl

run="singularity exec --nv --cleanenv --no-home -B $repo:/mpsfm -B $SCRATCH --pwd /mpsfm $SCRATCH/mpsfm/mpsfm_ab45bc79.sif"
diag=""
if [ "${DIAG:-0}" = 1 ]; then
    diag=--diag
fi
nomasks=""
if [ "${NO_MASKS:-0}" = 1 ]; then
    nomasks=--no-masks
fi

echo "[$(date)] $name task $SLURM_ARRAY_TASK_ID: scene=$scene"
for mode in "${MODES[@]}"; do
    for conf in "${CONFIGS[@]}"; do
        for ((r = 0; r < REPEATS; r++)); do
            export SINGULARITYENV_MPSFM_COMMIT=$(git -C "$repo" rev-parse HEAD)
            $run env HOME=/tmp python scripts/benchmark.py -d "$DATASET" -c "$conf" -m "$mode" -s "$scene" \
                --repeat "$r" --save_sparse $diag $nomasks ||
                echo "FAILED scene=$scene mode=$mode conf=$conf repeat=$r"
        done
    done
done
echo "[$(date)] $name task $SLURM_ARRAY_TASK_ID done: scene=$scene"
