#!/bin/bash
# Build and run the photon transport experiment on the machine this script starts on: the cube
# case, then its hardware counters with Nsight Compute.
# Environment: N (packets per launch, default 1048576), INTERVALS (hops between two reorder
# calls, default 16), NCU (1, the default, collects the counters), TAG, OPTIX, ARCH, CUDA_HOME.
set -euo pipefail
cd "$(dirname "$0")"
N=${N:-1048576}
INTERVALS=${INTERVALS:-16}
NCU=${NCU:-1}
TAG=${TAG:-mcml}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h}
ARCH=${ARCH:-120}
export PATH=$CUDA_HOME/bin:$PATH CUDA_HOME

out=../../results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$TAG
mkdir -p "$out"
make OPTIX="$OPTIX" ARCH="$ARCH" > "$out/build.log" 2>&1 || { cat "$out/build.log"; exit 1; }

for interval in $INTERVALS; do
  ./mc_bench raygen.ptx cube "$N" "$interval" 9 hitmiss.ptx 2>> "$out/run.err"
done > "$out/mcml.tmp"
awk 'NR == 1 || $0 !~ /^case,/' "$out/mcml.tmp" > "$out/mcml.csv" && rm "$out/mcml.tmp"
cat "$out/mcml.csv"

if [ "$NCU" = 1 ]; then
  # The program runs every path once for the check: the two CUDA kernels, then the OptiX
  # launches in the order plain, ser, hm_ser.
  interval=${INTERVALS%% *}
  {
    KERNEL='regex:history_kernel|refill_kernel' HEADER=1 ../common/ncu.sh "$out/ncu/cuda" "cube interval=$interval" 2 \
      ./mc_bench raygen.ptx cube "$N" "$interval" 9 hitmiss.ptx || echo "cuda counters failed"
    KERNEL=optixLaunch ../common/ncu.sh "$out/ncu/optix" "cube interval=$interval" 3 \
      ./mc_bench raygen.ptx cube "$N" "$interval" 9 hitmiss.ptx || echo "optix counters failed"
  } > "$out/ncu.csv"
  cat "$out/ncu.csv"
fi
echo "results in $out"
