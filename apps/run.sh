#!/bin/bash
# Builds and runs the applications on the machine this script starts on, after fetch.sh.
#   ./run.sh [APP ...]     default: all applications, see APPS below
# Environment:
#   ORDERS   task orders, out of "file shuffled" (default both; applications with generated
#            input run once, since their tasks are in random order already)
#   BLOCK    threads per block of the CUDA kernels (default 256)
#   TRIALS   timing trials, odd (default 9)
#   NCU      1 (default) collects the Nsight Compute counters, 0 skips them
#   MAX_REGISTERS   registers per thread of the OptiX programs (default: 255 for delaunay, the
#            default of OptiX for the others)
#   TAG, OPTIX, ARCH, CUDA_HOME as in twoway/sweep.sh
# Output in ../results/<host>-<timestamp>-<TAG>/: <app>.csv (one line per order), ncu.csv (one
# line per profiled launch), run.err (sizes and checks of every run).
set -uo pipefail
cd "$(dirname "$0")"
APPS=${*:-poisson polygon geodesic igamma steam impvol cascade gasoptics transit kepler setjoin lattice flow delaunay}
ORDERS=${ORDERS:-"file shuffled"}
BLOCK=${BLOCK:-256}
TRIALS=${TRIALS:-9}
NCU=${NCU:-1}
TAG=${TAG:-apps}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
export OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h} ARCH=${ARCH:-120}
export PATH=$CUDA_HOME/bin:$PATH
out=$PWD/../results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$TAG
mkdir -p "$out"
for app in $APPS; do
  make APP=$app >> "$out/build.log" 2>&1 || { tail -n 20 "$out/build.log"; exit 1; }
done
header=1
registers=${MAX_REGISTERS:-}
for app in $APPS; do
  label=$app orders=$ORDERS
  # The exact arithmetic of delaunay needs more registers than OptiX allows by default.
  export MAX_REGISTERS=${registers:-0}
  [ -z "$registers" ] && [ $app = delaunay ] && export MAX_REGISTERS=255
  case $app in igamma|steam|impvol|kepler) orders=file ;; esac
  for order in $orders; do
    echo "== $label, $order" >> "$out/run.err"
    ./$app/bench $app 0 $order $BLOCK $TRIALS 2>> "$out/run.err" || echo "$label $order failed, see run.err" >&2
  done | awk 'NR == 1 || !/^app,/' | tee "$out/$label.csv"
  if [ "$NCU" = 1 ]; then
    # The program launches every path once for the check: the CUDA kernels, then the OptiX
    # launches in the order of the CSV columns.
    launches=$(head -1 "$out/$label.csv" | tr ',' '\n' | grep -c "^raygen_\|^rt_")
    kernels=$(head -1 "$out/$label.csv" | tr ',' '\n' | grep -c "^cuda")
    for order in $orders; do
      KERNEL='regex:direct_kernel|ordered_kernel' HEADER=$header common/ncu.sh "$out/ncu/$label-$order-cuda" "$label $order" $kernels \
        ./$app/bench $app 0 $order $BLOCK 0 || echo "$label $order cuda counters failed" >&2
      header=0
      KERNEL=optixLaunch HEADER=0 common/ncu.sh "$out/ncu/$label-$order-optix" "$label $order" $launches \
        ./$app/bench $app 0 $order $BLOCK 0 || echo "$label $order optix counters failed" >&2
    done >> "$out/ncu.csv"
  fi
done
echo "results in $out"
