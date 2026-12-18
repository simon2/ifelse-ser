#!/bin/bash
# Run a command while holding a lock directory, so that several people or scripts sharing one
# GPU do not time their runs at the same moment.
#   common/gpu_lock.sh LOCKDIR command [args...]
# Waits until LOCKDIR can be created, runs the command, removes LOCKDIR again. A lock older
# than 40 minutes is taken to be left over from a killed run and is removed.
set -uo pipefail
lock=$1; shift
until mkdir "$lock" 2>/dev/null; do
  if [ -d "$lock" ] && [ -n "$(find "$lock" -maxdepth 0 -mmin +40 2>/dev/null)" ]; then rmdir "$lock" 2>/dev/null; continue; fi
  sleep 5
done
trap 'rmdir "$lock" 2>/dev/null' EXIT
"$@"
