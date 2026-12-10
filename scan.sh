#!/bin/bash
# Build the benchmark and run a sweep on the node this script is started on.
#   ./scan.sh [repeats]     repeats = number of full sweeps (default 3)
# Environment:
#   N        tasks per launch            (default 1048576)
#   ROUNDS   loop lengths to sweep       (default "0 4 16 64 256 512", the README sweep)
#   LAYOUTS  input layouts to sweep      (default "grouped alternating shuffled")
#   TAG      suffix of the result folder (default readme)
#   OPTIX    directory holding include/optix.h, ARCH = SM number, CUDA_HOME = toolkit root
# Results go to results/<host>-<timestamp>-<tag>/: build.log, gpu.txt, measurements-<k>.csv.
set -euo pipefail
cd "$(dirname "$0")"
repeats=${1:-3}
N=${N:-1048576}
ROUNDS=${ROUNDS:-"0 4 16 64 256 512"}
LAYOUTS=${LAYOUTS:-"grouped alternating shuffled"}
TAG=${TAG:-readme}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
OPTIX=${OPTIX:-$PWD/../rt-range/third_party/optix-dev}
ARCH=${ARCH:-120}
export PATH=$CUDA_HOME/bin:$PATH

out=results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$TAG
mkdir -p "$out"

make OPTIX="$OPTIX" ARCH="$ARCH" > "$out/build.log" 2>&1 || { cat "$out/build.log"; exit 1; }

{
  hostname
  uname -m
  nvcc --version | tail -n 2
  nvidia-smi --query-gpu=index,name,driver_version,memory.used,utilization.gpu --format=csv
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
} > "$out/gpu.txt" 2>&1

for k in $(seq 1 "$repeats"); do
  for layout in $LAYOUTS; do
    for rounds in $ROUNDS; do
      ./ifelse_bench raygen.ptx "$N" "$rounds" "$layout" 15 2>> "$out/sweep.err"
    done
  done > "$out/measurements.tmp"
  awk 'NR == 1 || $0 !~ /^n,/' "$out/measurements.tmp" > "$out/measurements-$k.csv"
  rm "$out/measurements.tmp"
  echo "== sweep $k =="
  cat "$out/measurements-$k.csv"
done
echo "results in $out"
