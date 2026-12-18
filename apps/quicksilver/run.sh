#!/bin/bash
# Run Quicksilver's CORAL2 benchmark problems through its CUDA kernel and through the OptiX ray
# generation program without and with the reorder call, or with the branch on the segment
# outcome turned into a ray (rt_hm_ser). One batch per cycle, so that a launch covers all
# particles.
#   ./run.sh                 after ./build.sh
# Environment: CASES, a list of "problem:mesh:particles[:steps]" (mesh cells per side; steps
# replaces the 100 time steps of the benchmark input), PATHS, TAG, LIMIT, the seconds after
# which a run is stopped and counted as failed (default 1800), and GPU_TIME: with 1, the
# default, Nsight Compute then adds up the GPU time of the first 48 tracking launches of every
# case and path, each launch executed once (quicksilver-gpu-time.csv). Quicksilver keeps its
# data in memory shared by CPU and GPU, and a launch that the profiler replays to collect many
# counters finds the data in place: its GPU time is then too short.
set -euo pipefail
cd "$(dirname "$0")"
CASES=${CASES:-"1:16:163840 1:32:1310720 2:16:163840 2:32:1310720"}
PATHS=${PATHS:-"cuda raygen_plain raygen_ser rt_hm_ser"}
TAG=${TAG:-quicksilver}
out=$PWD/../../results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$TAG
mkdir -p "$out"
cd upstream/src

echo "problem,mesh,particles,steps,path,tracking_kernel_s,cycle_tracking_s,segments_per_s,tally_md5" > "$out/quicksilver.csv"
for c in $CASES; do
  IFS=: read -r problem mesh particles steps <<< "$c"
  steps=${steps:-100}
  input="$out/Coral2_P$problem-$steps.inp"
  sed -E "s/^( *nSteps:).*/\\1 $steps/" ../Examples/CORAL2_Benchmark/Problem$problem/Coral2_P$problem.inp > "$input"
  size="-X $mesh -Y $mesh -Z $mesh -x $mesh -y $mesh -z $mesh -n $particles -b 1"
  for path in $PATHS; do
    exe=./qs; unset QS_PTX
    case $path in
      cuda) ;;
      raygen_plain) export QS_PTX=$PWD/qs_plain.ptx ;;
      raygen_ser) export QS_PTX=$PWD/qs_ser.ptx ;;
      rt_hm_ser) export QS_PTX=$PWD/qs_hm_ser.ptx ;;
      *) echo "unknown path $path" >&2; exit 1 ;;
    esac
    log="$out/p$problem-$mesh-$particles-$steps-$path.log"
    timeout "${LIMIT:-1800}" $exe -i "$input" $size > "$log" 2>&1 ||
      { status=$?; tail -n 5 "$log"; echo "$path failed with exit status $status (124: time limit)" >&2; exit 1; }
    # the integer tallies of every cycle; the last two columns are floating-point sums and times
    md5=$(grep -E "^ +[0-9]+ " "$log" | awk '{ for (i = 1; i <= 12; ++i) printf "%s ", $i; print "" }' | md5sum | cut -c1-12)
    awk -v p="$problem" -v m="$mesh" -v n="$particles" -v steps="$steps" -v path="$path" -v md5="$md5" '
      $1 == "cycleTracking_Kernel" { kernel = $4 / 1e6 }
      $1 == "cycleTracking" { tracking = $4 / 1e6 }
      /Figure Of Merit/ { fom = $4 }
      END { printf "%s,%s,%s,%s,%s,%.3f,%.3f,%s,%s\n", p, m, n, steps, path, kernel, tracking, fom, md5 }' "$log" >> "$out/quicksilver.csv"
  done
done
column -s, -t "$out/quicksilver.csv"

if [ "${GPU_TIME:-1}" = 1 ]; then
  export PATH=${CUDA_HOME:-/usr/local/cuda-13.4}/bin:$PATH
  echo "problem,mesh,particles,path,launches,gpu_ms" > "$out/quicksilver-gpu-time.csv"
  for c in $CASES; do
    IFS=: read -r problem mesh particles _ <<< "$c"
    for path in $PATHS; do
      kernel=optixLaunch; unset QS_PTX
      case $path in
        cuda) kernel=CycleTrackingKernel ;;
        raygen_plain) export QS_PTX=$PWD/qs_plain.ptx ;;
        raygen_ser) export QS_PTX=$PWD/qs_ser.ptx ;;
        rt_hm_ser) export QS_PTX=$PWD/qs_hm_ser.ptx ;;
      esac
      ncu --metrics gpu__time_duration.sum --print-units base --kernel-name $kernel -c 48 --kill 1 \
          ./qs -i ../Examples/CORAL2_Benchmark/Problem$problem/Coral2_P$problem.inp \
          -X $mesh -Y $mesh -Z $mesh -x $mesh -y $mesh -z $mesh -n $particles -b 1 2>&1 \
        | awk -v label="$problem,$mesh,$particles,$path" '$1 == "gpu__time_duration.sum" { gsub(",", "", $NF); s += $NF; n++ }
                                                          END { printf "%s,%d,%.1f\n", label, n, s / 1e6 }' >> "$out/quicksilver-gpu-time.csv"
    done
  done
  column -s, -t "$out/quicksilver-gpu-time.csv"
fi
echo "results in $out"
