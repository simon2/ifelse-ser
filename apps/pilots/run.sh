#!/bin/bash
# Build and run the adaptive integration of the Lorenz equations on the machine this script starts
# on: 512 x 512 tasks, a reorder call or a ray every 128 attempted steps; then the hardware
# counters of the OptiX launches with Nsight Compute.
# Environment: NCU (1, the default, collects the counters), TAG, OPTIX, ARCH, CUDA_HOME as in
# ../twoway/sweep.sh.
# Output in ../../results/<host>-<timestamp>-<TAG>/: pilots.csv, ncu.csv, devices.log, build.log.
set -euo pipefail
cd "$(dirname "$0")"
OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
export PATH=$CUDA_HOME/bin:$PATH
out=../../results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-${TAG:-pilots}
mkdir -p "$out"
echo "results in $out" >&2
make OPTIX="$OPTIX" ARCH="${ARCH:-120}" > "$out/build.log" 2>&1 || { cat "$out/build.log"; exit 1; }

{
    ./pilot_bench raygen.ptx lorenz 512 128 9 lorenz_hitmiss.ptx
} 2> >(tee "$out/devices.log" >&2) | awk 'NR == 1 || !/^task,/' | tee "$out/pilots.csv"

if [[ ${NCU:-1} == 1 ]]; then
    # The first three OptiX launches are the validation calls: plain, ser, hm_ser.
    export KERNEL=optixLaunch
    {
        HEADER=1 ../common/ncu.sh "$out/ncu/ode128" "lorenz 128" 3 ./pilot_bench raygen.ptx lorenz 512 128 9 lorenz_hitmiss.ptx
    } | tee "$out/ncu.csv"
fi
