#!/bin/bash
# Fetch Quicksilver (LLNL, BSD licence) at the revision this experiment was written against,
# add the OptiX path to it and build everything.
#   ./build.sh fetch     clone upstream/ and apply quicksilver.patch; needs network access,
#                        does not compile. Skipped when upstream/ exists.
#   ./build.sh           fetch if upstream/ is missing, then compile
#   upstream/src/qs              Quicksilver's CUDA build plus the OptiX launch path
#   upstream/src/qs_plain.ptx    OptiX device module without a reorder call
#   upstream/src/qs_ser.ptx      reorder by segment outcome before the three-way branch
#   upstream/src/qs_hm_ser.ptx   the branch on the segment outcome as a ray: optixTraverse,
#                                optixReorder, optixInvoke; the closest-hit or miss program does
#                                the work of the case
# Environment: OPTIX, ARCH, CUDA_HOME as in ../twoway/sweep.sh.
set -euo pipefail
cd "$(dirname "$0")"
REVISION=eb68bb8d6fc53de1f65011d4e79ff2ed0dd60f3b
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
ARCH=${ARCH:-120}
export PATH=$CUDA_HOME/bin:$PATH

if [ ! -d upstream ]; then
  git clone https://github.com/LLNL/Quicksilver.git upstream
  git -C upstream checkout -q "$REVISION"
  git -C upstream apply ../quicksilver.patch
fi
cp add/qs_optix.hh add/qs_optix.cc add/qs_optix_device.cu upstream/src/
[ "${1:-}" = fetch ] && exit 0
OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h}

cd upstream/src
# -fmad=false: no fused multiply-add, so that the CUDA kernel and the OptiX programs round
# identically and all paths produce the same tallies.
common="-DHAVE_CUDA -std=c++17 -O2 -arch=sm_$ARCH -fmad=false"
includes="-x cu -dc -include cstdint -I$OPTIX/include -I$PWD/../../../common"
make clean > /dev/null
make -j16 CXX=nvcc CXXFLAGS="$common" CPPFLAGS="$includes" LDFLAGS="-ldl" > build.log 2>&1 || { tail -n 20 build.log; exit 1; }
for v in plain ser hm_ser; do
  case $v in plain) def= ;; ser) def=-DQS_REORDER ;; hm_ser) def=-DQS_HITMISS ;; esac
  rm -f qs_$v.ptx
  # nvcc's ptxas check fails on the OptiX intrinsics after the file is written, see ../common/rules.mk
  nvcc -std=c++17 -O2 -DHAVE_CUDA -fmad=false --ptx -arch=compute_$ARCH -I"$OPTIX/include" -I. -I../../../common -include cstdint \
       $def qs_optix_device.cu -o qs_$v.ptx > ptx_$v.log 2>&1 || grep -q 'entry __raygen__' qs_$v.ptx
done
echo "build ok"
