#!/bin/bash
# Usage: scripts/fetch.sh <experiment> <local_dir>
# Copies the result files (full_results.yaml, provenance.yaml) of the experiment's dataset from the cluster.
set -euo pipefail

if [ $# -ne 2 ]; then
    echo "Usage: scripts/fetch.sh <experiment> <local_dir>" >&2
    exit 1
fi
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
name=$1
local_dir=$2
if [ ! -f "$repo/experiments/$name.sh" ]; then
    echo "No experiment file $repo/experiments/$name.sh" >&2
    exit 1
fi
source "$repo/experiments/$name.sh"

HOST=${MPSFM_HOST:-mila}
if [ -z "${MPSFM_REMOTE:-}" ]; then
    scratch=$(ssh "$HOST" 'echo $SCRATCH')
    if [ -z "$scratch" ]; then
        echo "SCRATCH is not set on $HOST; set MPSFM_REMOTE" >&2
        exit 1
    fi
    REMOTE=$scratch/mpsfm/benchmarks
else
    REMOTE=$MPSFM_REMOTE
fi

mkdir -p "$local_dir/reconstruction"
rsync -a --prune-empty-dirs --include='*/' --include='full_results.yaml' --include='provenance.yaml' --exclude='*' \
    "$HOST:$REMOTE/$DATASET/experiments/reconstruction/" "$local_dir/reconstruction/"
