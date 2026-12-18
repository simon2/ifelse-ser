#!/bin/bash
# Profile the first COUNT kernel launches of a command with Nsight Compute and print one CSV
# line per launch: active threads per warp instruction, instruction counts, divergent branch
# targets, global load/store sectors, active warps per SM, and warp instructions an SM executes
# per active cycle.
#   common/ncu.sh REPORT LABEL COUNT command [args...]
# REPORT is the path of the .ncu-repz file to write (without the extension). The header line
# is printed when HEADER=1. KERNEL restricts the profiled launches to kernels of that name
# (for example KERNEL=optixLaunch); COUNT then counts only those.
set -euo pipefail
report=$1; label=$2; count=$3; shift 3
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
export PATH=$CUDA_HOME/bin:$PATH
metrics=smsp__thread_inst_executed_per_inst_executed.ratio,smsp__inst_executed.sum,smsp__thread_inst_executed.sum,smsp__branch_targets_threads_divergent,l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,gpu__time_duration.sum,sm__warps_active.avg.per_cycle_active,sm__inst_executed.avg.per_cycle_active
mkdir -p "$(dirname "$report")"
filter=()
[ -n "${KERNEL:-}" ] && filter=(--kernel-name "$KERNEL")
ncu --metrics "$metrics" "${filter[@]}" -c "$count" --kill 1 -o "$report" -f "$@" > "$report.log" 2>&1 \
  || { tail -n 5 "$report.log" >&2; exit 1; }
[ "${HEADER:-0}" = 1 ] && echo "label,launch,kernel,gpu_time_ns,threads_per_warp_inst,warp_inst,thread_inst,divergent_branches,ld_sectors,st_sectors,active_warps_per_sm,warp_inst_per_active_cycle"
ncu --import "$report.ncu-repz" --page raw --print-units base 2>/dev/null | awk -v L="$label" '
  function flush() { if (name != "") printf "%s,%d,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n", L, k, name, t, ra, wi, ti, bd, ls, ss, aw, ipc
                     t = ra = wi = ti = bd = ls = ss = aw = ipc = "" }
  /, Context [0-9]+, .*Device [0-9]+, CC / {
      flush(); k++
      name = $0; sub(/^ +/, "", name)
      if (name ~ /^void /) sub(/^void /, "", name)
      sub(/[<( ].*$/, "", name); sub(/^cub::/, "", name) }
  $1 == "gpu__time_duration.sum" { t = $NF }
  $1 == "smsp__thread_inst_executed_per_inst_executed.ratio" { ra = $NF }
  $1 == "smsp__inst_executed.sum" { wi = $NF }
  $1 == "smsp__thread_inst_executed.sum" { ti = $NF }
  $1 == "smsp__branch_targets_threads_divergent" { bd = $NF }
  $1 == "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum" { ls = $NF }
  $1 == "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum" { ss = $NF }
  $1 == "sm__warps_active.avg.per_cycle_active" { aw = $NF }
  $1 == "sm__inst_executed.avg.per_cycle_active" { ipc = $NF }
  END { flush() }'
