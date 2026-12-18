#!/bin/bash
# Builds every application from scratch and runs each one briefly, to see that all of them still
# work. The programs compare the results of all their paths with each other, and most of them
# also with an independent reference; a difference makes them fail. The sizes are those of the
# measurements, with few timing trials, so the times are only a rough guide.
#   ./check.sh [APP ...]     default: all applications; on a machine with the GPU, after
#                            fetch.sh
# Environment: TRIALS (default 3), OPTIX, ARCH, CUDA_HOME as in twoway/sweep.sh; DATA, the
#   directory with the point sets bigcross.bin, wave.bin and susy.bin of treewalk/ (default
#   treewalk/data), which are left out if it does not have them.
# Output: one line per application, "ok" or "FAILED"; the exit status is the number of failures.
# Everything the programs print goes to ../results/<host>-<timestamp>-check/<app>.log.
set -uo pipefail
cd "$(dirname "$0")"
root=$PWD
SHARED="poisson polygon geodesic igamma steam impvol cascade gasoptics transit kepler setjoin lattice flow delaunay"
APPS=${*:-twoway skew xsbench rsbench mcml quicksilver mcgpu swalign treewalk pilots $SHARED}
export TRIALS=${TRIALS:-3}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
export OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h} ARCH=${ARCH:-120}
export DATA=${DATA:-$root/treewalk/data}
export PATH=$CUDA_HOME/bin:$PATH
out=$root/../results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-check
mkdir -p "$out"

build() { make clean > /dev/null && make > build.log 2>&1 || { tail -n 20 build.log; return 1; }; }

check() (
  set -e
  case $1 in
    twoway)  cd twoway; build; ./twoway_bench raygen.ptx hitmiss.ptx 1048576 2048 alternating $TRIALS ;;
    skew)    cd skew; build
             ./skew_bench raygen.ptx hitmiss.ptx 1048576 2 0.015625 4096 0 shuffled $TRIALS
             ./skew_bench raygen.ptx hitmiss.ptx 1048576 8 eq 1024 1024 shuffled $TRIALS
             ./skew_bench raygen.ptx hitmiss.ptx 1048576 32 eq 1024 1024 shuffled $TRIALS ;;
    xsbench) cd xsbench; build; for m in small large; do ./xs_bench raygen.ptx $m 17000000 unionized 256 $TRIALS hitmiss.ptx; done ;;
    rsbench) cd rsbench; build; for m in small large; do ./rs_bench raygen.ptx $m 10200000 256 $TRIALS hitmiss.ptx; done ;;
    mcml)    cd mcml; build; ./mc_bench raygen.ptx cube 1048576 16 $TRIALS hitmiss.ptx ;;
    pilots)  cd pilots; build
             ./pilot_bench raygen.ptx lorenz 512 128 $TRIALS lorenz_hitmiss.ptx ;;
    swalign) cd swalign; build
             # The database is converted once from the downloaded FASTA file.
             db=data/uniprot_sprot.swdb
             [ -s $db ] || gzip -dc data/uniprot_sprot.fasta.gz | ./fasta2bin $db > $db.txt
             ./sw_bench raygen.ptx $db 262144 3072 P01008 interleaved 2 $TRIALS hitmiss.ptx ;;
    treewalk)
      cd treewalk; build
      for c in bigcross:2000000:32 wave:200000:256 susy:500000:256; do
        IFS=: read -r name n interval <<< "$c"
        [ ! -f "$DATA/$name.bin" ] || ./nn_bench nn_raygen.ptx "$DATA/$name.bin" $n $interval $TRIALS nn_hitmiss.ptx
      done ;;
    quicksilver)
      quicksilver/build.sh
      LIMIT=300 CASES=1:32:1310720:10 GPU_TIME=0 TAG=check-quicksilver quicksilver/run.sh | tee "$out/quicksilver.txt"
      # All paths must give the same checksum of the tallies.
      [ "$(awk '$1 == 1 { print $NF }' "$out/quicksilver.txt" | sort -u | wc -l)" = 1 ] ;;
    mcgpu)
      mcgpu/build.sh
      HISTORIES=1.7e9 REPEATS=1 NCU=0 EVENTS=0 TAG=check-mcgpu mcgpu/run.sh ;;
    *)
      [[ " $SHARED " == *" $1 "* ]] || { echo "unknown application $1"; exit 1; }
      rm -f "$1/bench" "$1/raygen.ptx" "$1/hitmiss.ptx"
      make APP="$1" > "$1/build.log" 2>&1 || { tail -n 20 "$1/build.log"; exit 1; }
      "./$1/bench" "$1" 0 file 256 $TRIALS ;;
  esac
)

failed=0
for app in $APPS; do
  start=$SECONDS
  # As a separate command: set -e has no effect inside a condition.
  check "$app" > "$out/$app.log" 2>&1
  if [ $? = 0 ]; then status=ok; else status=FAILED; failed=$((failed + 1)); fi
  printf '%-12s %-6s %4d s\n' "$app" $status $((SECONDS - start)) | tee -a "$out/summary.txt"
done
echo "$failed of $(wc -w <<< "$APPS") failed; output in $out"
exit $failed
