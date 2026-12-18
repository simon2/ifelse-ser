#!/bin/bash
# Build and run the RSBench lookup experiment on the machine this script starts on: both reactor
# models and two block sizes for the CUDA kernels; then the hardware counters with Nsight
# Compute.
# Environment: LOOKUPS (default 10200000, RSBench's default), BLOCKS (default "256 512"),
# TRIALS (default 9), NCU (1, the default, collects the counters), TAG, OPTIX, ARCH, CUDA_HOME.
set -euo pipefail
cd "$(dirname "$0")"
LOOKUPS=${LOOKUPS:-10200000}
BLOCKS=${BLOCKS:-"256 512"}
TRIALS=${TRIALS:-9}
NCU=${NCU:-1}
TAG=${TAG:-rsbench}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h}
ARCH=${ARCH:-120}
export PATH=$CUDA_HOME/bin:$PATH CUDA_HOME

out=../../results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$TAG
mkdir -p "$out"
make OPTIX="$OPTIX" ARCH="$ARCH" > "$out/build.log" 2>&1 || { cat "$out/build.log"; exit 1; }

for model in small large; do
  for block in $BLOCKS; do
    ./rs_bench raygen.ptx "$model" "$LOOKUPS" "$block" "$TRIALS" hitmiss.ptx 2>> "$out/run.err"
  done
done > "$out/rsbench.tmp"
awk 'NR == 1 || $0 !~ /^model,/' "$out/rsbench.tmp" > "$out/rsbench.csv" && rm "$out/rsbench.tmp"
cat "$out/rsbench.csv"

if [ "$NCU" = 1 ]; then
  # The program runs every path once for the check: the CUDA kernels, then the OptiX launches
  # in the order plain, ser, hm_ser.
  header=1
  for model in small large; do
    KERNEL='regex:baseline_kernel|ordered_kernel' HEADER=$header ../common/ncu.sh "$out/ncu/$model-cuda" "$model" 2 \
      ./rs_bench raygen.ptx "$model" "$LOOKUPS" 256 3 hitmiss.ptx || echo "$model,cuda counters failed"
    KERNEL=optixLaunch ../common/ncu.sh "$out/ncu/$model-optix" "$model" 3 \
      ./rs_bench raygen.ptx "$model" "$LOOKUPS" 256 3 hitmiss.ptx || echo "$model,optix counters failed"
    header=0
  done > "$out/ncu.csv"
  cat "$out/ncu.csv"
fi
echo "results in $out"
