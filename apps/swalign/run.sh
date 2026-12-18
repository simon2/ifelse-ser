#!/bin/bash
# Build and run the sequence alignment experiment on the machine this script starts on:
# Smith-Waterman scores (affine gaps, BLOSUM62) of database sequences against one query, one
# GPU thread per database sequence, through the CUDA kernels and the OptiX programs, among them
# the one that turns the length class into a ray (rt_hm_ser).
#
#   ./fetch.sh     once, where the internet is reachable: downloads Swiss-Prot into data/
#   ./run.sh       on the machine with the GPU: builds, converts the database once, runs, collects
#
# The defaults keep a launch below about one second. Longer queries need smaller subsets, for
# example
#   QUERIES=P07756 SUBSETS="16384:0 16384:3072" NCU= ./run.sh
#   QUERIES="Q06JG5 P02232" SUBSETS=0:0 NCU= ./run.sh
#
# Results go to ../../results/<host>-<timestamp>-<TAG>/ (or to OUT):
#   swalign.csv    one line per query, subset and layout; time per launch of every path in ms
#   ncu.csv        Nsight Compute counters of every kernel of one launch per path
#   database.txt   what the database file holds;  run.err  verification lines of every run
#
# Environment:
#   QUERIES        accessions of the queries                    (default: Q06JG5 P02232 P01008,
#                  43, 144 and 464 residues)
#   SUBSETS        list of N:LIMIT; the first N sequences of at most LIMIT residues; N 0 for
#                  all, LIMIT 0 for no limit                     (default: 65536:0 262144:3072)
#   LAYOUTS        row layouts: interleaved, contiguous          (default: interleaved)
#   FRACTION_BITS  the reorder hint has 4 + FRACTION_BITS bits   (default: 2)
#   TRIALS         timing trials, odd                            (default: 9)
#   NCU            list of QUERY:N:LIMIT:LAYOUT:FRACTION_BITS to profile, or empty
#   GPU_LOCK       lock directory; every command that uses the GPU then runs under
#                  ../common/gpu_lock.sh with it, followed by a pause of GPU_YIELD seconds
#                  (default 12)
#   TAG, OUT, OPTIX, ARCH, CUDA_HOME
set -euo pipefail
cd "$(dirname "$0")"
QUERIES=${QUERIES-"Q06JG5 P02232 P01008"}
SUBSETS=${SUBSETS:-"65536:0 262144:3072"}
LAYOUTS=${LAYOUTS:-interleaved}
FRACTION_BITS=${FRACTION_BITS:-2}
TRIALS=${TRIALS:-9}
NCU=${NCU-"P01008:262144:3072:interleaved:2"}
GPU_LOCK=${GPU_LOCK:-}
GPU_YIELD=${GPU_YIELD:-12}
TAG=${TAG:-swalign}
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h}
ARCH=${ARCH:-120}
export PATH=$CUDA_HOME/bin:$PATH

out=${OUT:-../../results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$TAG}
mkdir -p "$out"
make OPTIX="$OPTIX" ARCH="$ARCH" > "$out/build.log" 2>&1 || { cat "$out/build.log"; exit 1; }

db=data/uniprot_sprot.swdb
if [ ! -s "$db" ]; then
  [ -s data/uniprot_sprot.fasta.gz ] || { echo "data/uniprot_sprot.fasta.gz is missing; run ./fetch.sh first" >&2; exit 1; }
  gzip -dc data/uniprot_sprot.fasta.gz | ./fasta2bin "$db" > "$db.txt"
fi
{ cat data/reldate.txt 2>/dev/null || true; sha256sum data/uniprot_sprot.fasta.gz 2>/dev/null || true; cat "$db.txt"; } > "$out/database.txt"

# Runs a command that uses the GPU, under the lock if there is one. The pause afterwards
# gives other holders of the lock, who poll for it, their turn.
on_gpu() {
  [ -n "$GPU_LOCK" ] || { "$@"; return; }
  local status=0
  ../common/gpu_lock.sh "$GPU_LOCK" "$@" || status=$?
  sleep "$GPU_YIELD"
  return $status
}

for query in $QUERIES; do
  for subset in $SUBSETS; do
    IFS=: read -r n limit <<< "$subset"
    for layout in $LAYOUTS; do
      echo "== $query, first $n sequences (0: all), length limit $limit (0: none), $layout" >> "$out/run.err"
      on_gpu ./sw_bench raygen.ptx "$db" "$n" "$limit" "$query" "$layout" "$FRACTION_BITS" "$TRIALS" hitmiss.ptx \
        2>> "$out/run.err" >> "$out/swalign.tmp" || { tail -n 3 "$out/run.err"; exit 1; }
    done
  done
done
if [ -s "$out/swalign.tmp" ]; then
  { [ -s "$out/swalign.csv" ] && cat "$out/swalign.csv"; cat "$out/swalign.tmp"; } \
    | awk 'NR == 1 || $0 !~ /^query,/' > "$out/swalign.new"
  mv "$out/swalign.new" "$out/swalign.csv" && rm "$out/swalign.tmp"
  cut -d, -f1,3,4,10,13- "$out/swalign.csv" | column -s, -t
fi

# Counters: the verification pass launches every path once, in a fixed order. The kernels of
# one profiled run are labelled with the path they belong to.
for config in $NCU; do
  IFS=: read -r query n limit layout bits <<< "$config"
  label=$query-$n-$limit-$layout-b$bits
  echo "== ncu $label" >> "$out/run.err"
  HEADER=1 on_gpu ../common/ncu.sh "$out/ncu/$label" "$label" 12 \
    ./sw_bench raygen.ptx "$db" "$n" "$limit" "$query" "$layout" "$bits" 0 2048 hitmiss.ptx \
    | awk -F, -v OFS=, '
        NR == 1 { print "path", $0; next }
        $3 == "database_order_kernel" { path = "cuda" }
        $3 ~ /^DeviceRadixSort/ || $3 == "ordered_kernel" { path = "cuda_sort" }
        $3 == "optixLaunch" { ++optix; path = optix == 1 ? "raygen_plain" : optix == 2 ? "raygen_ser" : "rt_hm_ser" }
        { print path, $0 }' >> "$out/ncu.tmp"
done
if [ -s "$out/ncu.tmp" ]; then
  { [ -s "$out/ncu.csv" ] && cat "$out/ncu.csv"; cat "$out/ncu.tmp"; } | awk 'NR == 1 || $0 !~ /^path,/' > "$out/ncu.new"
  mv "$out/ncu.new" "$out/ncu.csv" && rm "$out/ncu.tmp"
  column -s, -t "$out/ncu.csv"
fi
echo "results in $out"
