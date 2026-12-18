#!/bin/bash
# Build and run the two-way if/else experiment on the machine this script starts on: a sweep over
# the input layout and the loop length of the branches, and the Nsight Compute counters of one
# case.
# Environment:
#   N        tasks per launch            (default 1048576)
#   ROUNDS   loop lengths to sweep       (default "0 4 16 64 256 512 1024 2048 4096 8192")
#   LAYOUTS  input layouts to sweep      (default "grouped alternating shuffled")
#   NCU      "LAYOUT:ROUNDS" of the case to profile, empty for none (default alternating:2048)
#   TAG        suffix of the result folder (default twoway)
#   OPTIX      directory holding include/optix.h
#   ARCH       SM number of the GPU, for example 120
#   CUDA_HOME  root of the CUDA Toolkit
# Output in ../../results/<host>-<timestamp>-<TAG>/: twoway.csv (one line per case), ncu.csv (one
# line per profiled launch), sweep.err, build.log.
set -euo pipefail
cd "$(dirname "$0")"
N=${N:-1048576}
ROUNDS=${ROUNDS:-"0 4 16 64 256 512 1024 2048 4096 8192"}
LAYOUTS=${LAYOUTS:-"grouped alternating shuffled"}
NCU=${NCU-alternating:2048}
TAG=${TAG:-twoway}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h}
ARCH=${ARCH:-120}
export PATH=$CUDA_HOME/bin:$PATH CUDA_HOME

out=$PWD/../../results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$TAG
mkdir -p "$out"
make OPTIX="$OPTIX" ARCH="$ARCH" > "$out/build.log" 2>&1 || { cat "$out/build.log"; exit 1; }

for layout in $LAYOUTS; do
  for rounds in $ROUNDS; do
    ./twoway_bench raygen.ptx hitmiss.ptx "$N" "$rounds" "$layout" 15 2>> "$out/sweep.err"
  done
done > "$out/twoway.tmp"
awk 'NR == 1 || $0 !~ /^n,/' "$out/twoway.tmp" > "$out/twoway.csv" && rm "$out/twoway.tmp"
cat "$out/twoway.csv"

if [ -n "$NCU" ]; then
  # The program runs every path once for verification before timing: the CUDA kernels, then
  # the OptiX launches in the order plain, ser, hm_ser.
  layout=${NCU%:*}; rounds=${NCU#*:}
  {
    KERNEL='regex:direct_kernel|ordered_kernel' HEADER=1 ../common/ncu.sh "$out/ncu/cuda" "$layout x$rounds" 2 \
      ./twoway_bench raygen.ptx hitmiss.ptx "$N" "$rounds" "$layout" 15 || echo "cuda counters failed"
    KERNEL=optixLaunch ../common/ncu.sh "$out/ncu/optix" "$layout x$rounds" 3 \
      ./twoway_bench raygen.ptx hitmiss.ptx "$N" "$rounds" "$layout" 15 || echo "optix counters failed"
  } > "$out/ncu.csv"
  cat "$out/ncu.csv"
fi
echo "results in $out"
