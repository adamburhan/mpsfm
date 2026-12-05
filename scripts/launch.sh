#!/bin/bash
# Usage: scripts/launch.sh <experiment> [--dry-run]
# Submits one array task per scene of experiments/<experiment>.sh. Login node only.
set -euo pipefail

usage="Usage: scripts/launch.sh <experiment> [--dry-run]"
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
name=${1:-}
dry=${2:-}
if [ -z "$name" ] || { [ -n "$dry" ] && [ "$dry" != "--dry-run" ]; }; then
    echo "$usage" >&2
    exit 1
fi
if [ ! -f "$repo/experiments/$name.sh" ]; then
    echo "No experiment file $repo/experiments/$name.sh" >&2
    exit 1
fi
: "${SCRATCH:?SCRATCH is not set}"
source "$repo/experiments/$name.sh"

# results record the commit, so it must describe the code that runs
dirty=$(git -C "$repo" status --porcelain --ignore-submodules=untracked -- . ':!local/benchmarks')
if [ -n "$dirty" ]; then
    echo "Refusing to launch with uncommitted changes:" >&2
    echo "$dirty" >&2
    exit 1
fi

echo "$name @ $(git -C "$repo" rev-parse --short HEAD): ${#SCENES[@]} scenes, configs (${CONFIGS[*]}), modes (${MODES[*]}), $REPEATS repeats"
mkdir -p "$SCRATCH/mpsfm/logs"
cmd=(sbatch --job-name="$name" --array=0-$((${#SCENES[@]} - 1)) --output="$SCRATCH/mpsfm/logs/${name}_%A_%a.out"
    "$repo/scripts/slurm/scene_job.sh" "$name" "$repo")
if [ "$dry" = "--dry-run" ]; then
    echo "${cmd[*]}"
else
    "${cmd[@]}"
fi
