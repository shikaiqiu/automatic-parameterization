#!/bin/bash
# P=.. CPU0=.. bash run_jobs.sh SCRIPT JOBS.txt: every line 'ID ARGS...' of JOBS.txt runs as `python SCRIPT ARGS...
# res/ID.json` in the current directory, one process pinned to one core (CPU0 plus its xargs slot), P at a time,
# results in res/, logs in out/, a finished ID skipped. Pinned, because JAX spreads one process over every core.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export SCRIPT=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
export JAX_PLATFORMS=cpu PYTHONPATH=$ROOT:$(dirname "$SCRIPT") OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export CPU0=${CPU0:-0}
mkdir -p out res
xargs -P "${P:-8}" --process-slot-var=SLOT -L1 bash -c 'id=$0; [ -f res/$id.json ] && exit 0; nice -n 19 taskset -c $((CPU0 + SLOT)) timeout 21600 python3 "$SCRIPT" "$@" res/$id.json > out/run.$id.log 2>&1' < "$2"
