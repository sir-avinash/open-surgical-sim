#!/usr/bin/env bash
set -euo pipefail
# Isaac Sim asks you to accept the NVIDIA Omniverse EULA; export OMNI_KIT_ACCEPT_EULA=YES
# yourself once you have read and accepted it. This launcher does not accept it for you.
export PXR_WORK_THREAD_LIMIT="${PXR_WORK_THREAD_LIMIT:-1}"
export OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/.."
SIM_PYTHON="${SIM_PYTHON:-$(command -v python3)}"
SIM_NCCL="$($SIM_PYTHON -c 'import sysconfig; print(sysconfig.get_paths()["purelib"] + "/nvidia/nccl/lib/libnccl.so.2")')"
if [[ -f "$SIM_NCCL" ]]; then
    export LD_PRELOAD="$SIM_NCCL${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec "$SIM_PYTHON" -u -m "${SIM_MODULE:-scripts.preview_surrol}" "$@"
