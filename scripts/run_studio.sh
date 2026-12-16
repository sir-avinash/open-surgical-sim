#!/usr/bin/env bash
# Launch the teleoperation studio with the Isaac Sim conda environment (see run_surrol.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
export SIM_MODULE=scripts.run_studio
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
exec bash scripts/run_surrol.sh "$@"
