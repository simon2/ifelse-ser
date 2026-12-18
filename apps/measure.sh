#!/bin/bash
# Runs the measurements: the times and the counters of the applications.
#   ./measure.sh [APP ...]     default: all applications; on the machine with the GPU, after
#                              check.sh has passed (it also fetches and builds Quicksilver
#                              and MC-GPU)
# Every application is measured by a script with the settings below: the script in its
# directory, or run.sh for the applications that have none. The header of that script lists
# the environment variables that change the settings.
# Every script writes its own folder ../results/<host>-<timestamp>-*.
set -uo pipefail
cd "$(dirname "$0")"
: "${OPTIX:?set OPTIX to the directory that contains include/optix.h}"
SHARED="poisson polygon geodesic igamma steam impvol cascade gasoptics transit kepler setjoin lattice flow delaunay"
APPS=${*:-twoway skew xsbench rsbench mcml quicksilver mcgpu swalign treewalk pilots $SHARED}
failed=0
together=
for app in $APPS; do
  # The applications measured by run.sh go into one call of it.
  if [[ " $SHARED " == *" $app "* ]]; then together="$together $app"; continue; fi
  echo "== $app, $(date +%H:%M)"
  case $app in
    twoway)      twoway/sweep.sh ;;
    skew)        skew/sweep.sh ;;
    xsbench)     GRIDS=unionized BLOCKS=256 xsbench/run.sh ;;
    rsbench)     BLOCKS=256 rsbench/run.sh ;;
    mcml)        mcml/run.sh ;;
    quicksilver) CASES="1:16:163840 1:32:1310720" quicksilver/run.sh ;;
    mcgpu)       REPEATS=2 EVENTS=0 mcgpu/run.sh ;;
    swalign)     QUERIES=P01008 SUBSETS=262144:3072 swalign/run.sh ;;
    treewalk)    # The faster block size of the CUDA kernels for each input.
                 BLOCK=1024 NN_CASES="bigcross.bin:2000000:32" treewalk/run.sh &&
                 NN_CASES="wave.bin:200000:256 susy.bin:500000:256" treewalk/run.sh ;;
    pilots)      pilots/run.sh ;;
    *)           echo "unknown application $app"; false ;;
  esac || { echo "$app failed"; failed=$((failed + 1)); }
done
if [ -n "$together" ]; then
  echo "==$together, $(date +%H:%M)"
  ./run.sh $together || { echo "run.sh failed"; failed=$((failed + 1)); }
fi
exit $failed
