#!/bin/bash
# Run one of the example simulations shipped with MC-GPU v1.5b (https://github.com/DIDSR/VICTRE_MCGPU,
# revision 30b5e66cf5471101c6d584b5d1dbb11b9c242703) through each tracking path, check that the
# integer tallies agree and record the times and the Nsight Compute counters of the tracking launch.
#   ./run.sh                 after ./build.sh
# Paths:
#   cuda           the kernel track_particles of the original program
#   raygen_plain   an OptiX ray generation program that does the same work
#   raygen_ser     the same with optixReorder before the branch on the interaction and when an
#                  x ray has left the voxels
#   rt_hm_ser      the branch after the Woodcock loop as a ray: optixTraverse onto the strip of
#                  the kind of interaction or, for an x ray outside the voxels, past the strips,
#                  optixReorder() by the program the ray reached, optixInvoke; the closest-hit
#                  program of the strip or the miss program does the work of the branch
# Environment:
#   INPUT          input file of upstream/example_simulations (default: the fast mammogram of the
#                  heterogeneously dense phantom). Two lines are replaced in the copy that is run:
#                  the number of histories and the name of the output image file.
#   HISTORIES      number of histories of the timed runs (default 3.4e10)
#   REPEATS        timed runs per path (default 3)
#   NCU_HISTORIES  number of histories of the runs profiled with ../common/ncu.sh and of the
#                  run that counts events (default 1.7e9, the value of the input file);
#                  NCU=0 skips the profiled runs, EVENTS=0 the counting run
#   PATHS, TAG     paths to run, suffix of the results directory
#   LOCK           if set, a lock directory that every run of the program holds through
#                  ../common/gpu_lock.sh
# Output in ../../results/<host>-<timestamp>-<TAG>/:
#   mcgpu.csv   one line per timed run: the transport time reported by the program (processor
#               time of the host from before the launch until the image is copied back), the
#               wall-clock time of the tracking launch, the FNV-1a hashes of the integer image
#               tally (4 images of unsigned 64-bit pixel sums) and of the material dose tally as
#               printed by the program, the md5 sums of the same two arrays written to disk
#               and of the image file that the program writes
#   ncu.csv     the counters of the tracking kernel or launch of one profiled run per path
#   events.csv  interactions of each kind, x rays that were not absorbed (left the voxels or
#               never entered them), delta events of the Woodcock loop and x rays that entered
#               the voxels, counted by MC-GPU_v1.5b_count.x
#   *.out       the output of every run; *.in the input files that were run; *.image the text
#               header of the image file of every run
set -euo pipefail
cd "$(dirname "$0")"
INPUT=${INPUT:-MC-GPU_v1.5b_hetero_phantom_mammo_fast.in}
HISTORIES=${HISTORIES:-3.4e10}
REPEATS=${REPEATS:-3}
NCU=${NCU:-1}
EVENTS=${EVENTS:-1}
NCU_HISTORIES=${NCU_HISTORIES:-1.7e9}
PATHS=${PATHS:-"cuda raygen_plain raygen_ser rt_hm_ser"}
TAG=${TAG:-mcgpu}
LOCK=${LOCK:-}
common=$PWD/../common
out=$(cd ../.. && pwd)/results/$(hostname -s)-$(date +%Y%m%d-%H%M%S)-$TAG
mkdir -p "$out"
upstream=$PWD/upstream
cd "$upstream/example_simulations"
locked=()
[ -n "$LOCK" ] && locked=("$common/gpu_lock.sh" "$LOCK")

# select PATH: sets exe, kernel and the environment of the program for one path
select_path() {
  exe=$upstream/MC-GPU_v1.5b.x; kernel=optixLaunch
  unset MCGPU_PTX MCGPU_CUDA_PARAMS
  case $1 in
    cuda) kernel=track_particles ;;
    raygen_plain) export MCGPU_PTX=$upstream/mcgpu_plain.ptx ;;
    raygen_ser) export MCGPU_PTX=$upstream/mcgpu_ser.ptx ;;
    rt_hm_ser) export MCGPU_PTX=$upstream/mcgpu_hm_ser.ptx ;;
    *) echo "unknown path $1" >&2; exit 1 ;;
  esac
  if [ -n "${MCGPU_PTX:-}" ] && [ ! -f "$MCGPU_PTX" ]; then echo "missing module $MCGPU_PTX" >&2; exit 1; fi
}

# make_input NAME HISTORIES: the input file with another number of histories and output file name
make_input() {
  awk -v histories="$2" -v image="$out/$1.image" '
    /TOTAL NUMBER OF HISTORIES/ && !h { sub(/^[^#]*/, histories "   "); h = 1 }
    /OUTPUT IMAGE FILE NAME/ && !o { sub(/^[^#]*/, image "   "); o = 1 }
    { print }
    END { if (!h || !o) exit 1 }' "$INPUT" > "$out/$1.in"
}

echo "input,histories,threads,histories_per_thread,path,repeat,transport_cpu_s,launch_wall_s,image_fnv1a,dose_fnv1a,image_tally_md5,dose_tally_md5,image_file_md5" > "$out/mcgpu.csv"
for path in $PATHS; do
  select_path "$path"
  for repeat in $(seq 1 "$REPEATS"); do
    run=$path-$repeat
    make_input "$run" "$HISTORIES"
    MCGPU_DUMP=$out/$run.tally "${locked[@]}" "$exe" "$out/$run.in" > "$out/$run.out" 2>&1 || { tail -n 5 "$out/$run.out"; exit 1; }
    image_md5=$(md5sum < "$out/$run.tally.image.0" | cut -c1-32)
    dose_md5=$(md5sum < "$out/$run.tally.materials_dose.-1" | cut -c1-32)
    file_md5=$(md5sum < "$out/$run.image.raw" | cut -c1-32)
    rm -f "$out/$run.tally.image.0" "$out/$run.tally.materials_dose.-1" "$out/$run.image.raw"
    awk -v input="$INPUT" -v path="$path" -v repeat="$repeat" -v md5="$image_md5,$dose_md5,$file_md5" '
      /==> CUDA: Executing/ { blocks = $4; per_block = $7; per_thread = $10; histories = $15 }
      /Time spent in the Monte Carlo transport only/ { cpu = $(NF-1) }
      /wall-clock time of the launch/ { wall = $NF }
      /Integer tally image/ { image = $NF }
      /Integer tally materials_dose/ { dose = $NF }
      END { printf "%s,%s,%d,%s,%s,%s,%s,%s,%s,%s,%s\n", input, histories, blocks * per_block, per_thread, path, repeat, cpu, wall, image, dose, md5 }' \
      "$out/$run.out" >> "$out/mcgpu.csv"
  done
done
column -s, -t "$out/mcgpu.csv"
# all paths must agree on the tallies of every run
awk -F, 'NR > 1 { n++; key = $9 "," $10 "," $11 "," $12 "," $13; if (n == 1) first = key; if (key != first) bad = 1 }
         END { if (n) print (bad ? "TALLIES DIFFER between paths" : "tallies identical in " n " runs"); exit bad }' "$out/mcgpu.csv" | tee "$out/verification.txt"

if [ "$NCU" != 0 ]; then
  header=1
  for path in $PATHS; do
    select_path "$path"
    make_input "ncu-$path" "$NCU_HISTORIES"
    HEADER=$header KERNEL=$kernel "${locked[@]}" "$common/ncu.sh" "$out/ncu-$path" "$path" 1 "$exe" "$out/ncu-$path.in" >> "$out/ncu.csv"
    header=0
    rm -f "$out/ncu-$path.image.raw"
  done
  column -s, -t "$out/ncu.csv"
fi

if [ "$EVENTS" != 0 ]; then
  unset MCGPU_PTX
  make_input events "$NCU_HISTORIES"
  MCGPU_CUDA_PARAMS=1 "${locked[@]}" "$upstream/MC-GPU_v1.5b_count.x" "$out/events.in" > "$out/events.out" 2>&1 || { tail -n 5 "$out/events.out"; exit 1; }
  rm -f "$out/events.image.raw"
  awk -v input="$INPUT" '
    /==> CUDA: Executing/ { histories = $15 }
    /Integer tally image/ { image = $NF }
    /==> Event counts/ { gsub(/,/, ""); compton = $6; rayleigh = $9; photo = $12; escaped = $15; delta = $18; entered = $21 }
    END { n = compton + rayleigh + photo
          print "input,histories,compton,rayleigh,photoelectric,not_absorbed,delta,entered,compton_share,rayleigh_share,photoelectric_share,interactions_per_history,delta_per_history,not_absorbed_per_history,entered_per_history,image_fnv1a"
          printf "%s,%s,%s,%s,%s,%s,%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%s\n", input, histories, compton, rayleigh, photo, escaped, delta, entered,
                 compton / n, rayleigh / n, photo / n, n / histories, delta / histories, escaped / histories, entered / histories, image }' "$out/events.out" > "$out/events.csv"
  column -s, -t "$out/events.csv"
fi
echo "results in $out"
