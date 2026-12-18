#!/bin/bash
# Build and run the tree-walk experiment on the machine this script starts on: exact nearest
# neighbours in a k-d tree over real point sets (nn_bench), through a CUDA kernel in input
# order, a CUDA kernel after a sort into spatial order, a ray generation program, the same with
# a reorder call every INTERVAL node visits, and the program that turns the test of the loop
# into a ray (rt_hm_ser); then the hardware counters with Nsight Compute.
#   ./run.sh
# Environment:
#   NN_CASES  list of "file:points:interval"; points 0 takes the whole file, a file name
#             without a slash is looked up in DATA, a missing file is skipped
#   TRIALS    timing samples per path (default 9); 0 skips the timing runs
#   NCU       1 (default) collects the counters, 0 skips them
#   BLOCK     threads per block of the CUDA walk kernels (default 256); which of 256 and
#             1024 is faster depends on the input
#   LOCK      if set, every command that uses the GPU runs under ../common/gpu_lock.sh "$LOCK"
#   OUT       results directory to add to (default: a new ../../results/<host>-<timestamp>-<TAG>)
#   DATA      directory with the point sets (default data/)
#   LEAF (8), TAG, OPTIX, ARCH, CUDA_HOME.
# Output: treewalk.csv (one line per input), ncu.csv (one line per profiled launch), run.err
# (tree statistics and the checks of every run), build.log.
set -euo pipefail
cd "$(dirname "$0")"
NN_CASES=${NN_CASES-"bigcross.bin:2000000:32 wave.bin:200000:256 susy.bin:500000:256"}
TRIALS=${TRIALS:-9}
NCU=${NCU:-1}
BLOCK=${BLOCK:-256}
LEAF=${LEAF:-8}
TAG=${TAG:-treewalk}
DATA=${DATA:-$PWD/data}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h}
ARCH=${ARCH:-120}
export PATH=$CUDA_HOME/bin:$PATH CUDA_HOME

out=${OUT:-../../results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$TAG}
mkdir -p "$out"
make OPTIX="$OPTIX" ARCH="$ARCH" > "$out/build.log" 2>&1 || { cat "$out/build.log"; exit 1; }

gpu() { if [ -n "${LOCK:-}" ]; then ../common/gpu_lock.sh "$LOCK" "$@"; else "$@"; fi; }
data_file() { case $1 in */*) echo "$1" ;; *) echo "$DATA/$1" ;; esac; }

if [ "$TRIALS" != 0 ]; then
  for c in $NN_CASES; do
    IFS=: read -r file n interval <<< "$c"
    file=$(data_file "$file")
    [ -f "$file" ] || { echo "skipping $file: not found" >> "$out/run.err"; continue; }
    gpu ./nn_bench nn_raygen.ptx "$file" "$n" "$interval" "$TRIALS" "$LEAF" "$BLOCK" nn_hitmiss.ptx 2>> "$out/run.err"
  done | awk -v have="$([ -s "$out/treewalk.csv" ] && echo 1 || echo 0)" '/^input,/ { if (have) next; have = 1 } { print }' >> "$out/treewalk.csv"
  cat "$out/treewalk.csv"
fi

if [ "$NCU" = 1 ]; then
  # The program launches every path once for the check: the two CUDA paths (the search kernel,
  # then the key kernel and the search kernel of the sorted path), then the OptiX launches in
  # the order plain, ser, hm_ser.
  header=1; [ -s "$out/ncu.csv" ] && header=0
  for c in $NN_CASES; do
    IFS=: read -r file n interval <<< "$c"
    file=$(data_file "$file")
    [ -f "$file" ] || continue
    name=${file##*/}; label="${name%%.*} $n"
    gpu env KERNEL='regex:^nn_' HEADER=$header ../common/ncu.sh "$out/ncu/${label// /-}-cuda" "$label" 3 \
      ./nn_bench nn_raygen.ptx "$file" "$n" "$interval" 0 "$LEAF" "$BLOCK" nn_hitmiss.ptx >> "$out/ncu.csv"
    header=0
    gpu env KERNEL=optixLaunch HEADER=0 ../common/ncu.sh "$out/ncu/${label// /-}-optix" "$label" 3 \
      ./nn_bench nn_raygen.ptx "$file" "$n" "$interval" 0 "$LEAF" "$BLOCK" nn_hitmiss.ptx >> "$out/ncu.csv"
  done
  cat "$out/ncu.csv"
fi
echo "results in $out"
