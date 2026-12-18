#!/bin/bash
# Build and run the sweeps of the multi-branch benchmark on the machine this script starts on.
#   ratio.csv  two branches, branch 0 is the only one doing work; its share and length vary
#   kway.csv   K equally likely branches of equal length; K and the length vary
#   ideal.csv  the same K-way cases with the tasks already grouped by branch
#   ncu.csv    the Nsight Compute counters of three cases: a rare branch with all the work,
#              8 branches and 32 branches
# Environment: N (tasks per launch, default 1048576), NCU (1, the default, collects the
# counters), TAG, OPTIX, ARCH, CUDA_HOME as in ../twoway/sweep.sh.
set -euo pipefail
cd "$(dirname "$0")"
N=${N:-1048576}
NCU=${NCU:-1}
TAG=${TAG:-skew}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h}
ARCH=${ARCH:-120}
export PATH=$CUDA_HOME/bin:$PATH

out=../../results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$TAG
mkdir -p "$out"
make OPTIX="$OPTIX" ARCH="$ARCH" > "$out/build.log" 2>&1 || { cat "$out/build.log"; exit 1; }

run() { ./skew_bench raygen.ptx hitmiss.ptx "$N" "$@" 15 2>> "$out/sweep.err"; }
dedupe() { awk 'NR == 1 || $0 !~ /^n,/' "$1" > "$2" && rm "$1"; }

for share in 0.015625 0.03125 0.0625 0.125 0.25 0.5; do
  for rounds in 256 1024 4096 16384; do
    run 2 "$share" "$rounds" 0 shuffled
  done
done > "$out/ratio.tmp"
dedupe "$out/ratio.tmp" "$out/ratio.csv"

for k in 2 4 8 16 32; do
  for rounds in 64 256 1024 4096; do
    run "$k" eq "$rounds" "$rounds" shuffled
  done
done > "$out/kway.tmp"
dedupe "$out/kway.tmp" "$out/kway.csv"

for k in 2 4 8 16 32; do
  for rounds in 256 4096; do
    run "$k" eq "$rounds" "$rounds" grouped
  done
done > "$out/ideal.tmp"
dedupe "$out/ideal.tmp" "$out/ideal.csv"

if [ "$NCU" = 1 ]; then
  # The program launches every path once for the check: the two CUDA kernels, then the OptiX
  # launches in the order plain, ser, hm_ser.
  header=1
  for c in "rare:2 0.015625 4096 0" "k8:8 eq 1024 1024" "k32:32 eq 1024 1024"; do
    label=${c%%:*}; arguments=${c#*:}
    KERNEL='regex:direct_kernel|ordered_kernel' HEADER=$header ../common/ncu.sh "$out/ncu/$label-cuda" "$label" 2 \
      ./skew_bench raygen.ptx hitmiss.ptx "$N" $arguments shuffled 15 || echo "$label,cuda counters failed"
    KERNEL=optixLaunch ../common/ncu.sh "$out/ncu/$label-optix" "$label" 3 \
      ./skew_bench raygen.ptx hitmiss.ptx "$N" $arguments shuffled 15 || echo "$label,optix counters failed"
    header=0
  done > "$out/ncu.csv"
  cat "$out/ncu.csv"
fi
echo "results in $out"
