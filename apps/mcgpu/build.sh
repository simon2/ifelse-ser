#!/bin/bash
# Fetch MC-GPU v1.5b (FDA, public domain; https://github.com/DIDSR/VICTRE_MCGPU) at the revision
# this experiment was written against, add the alternative tracking paths and build everything.
#   ./build.sh fetch     clone upstream/ (with its example data) and apply mcgpu.patch; needs
#                        network access, does not compile. Skipped when upstream/ exists.
#   ./build.sh           fetch if upstream/ is missing, then compile
# mcgpu.patch replaces the CUDA samples helper headers, adds the hooks for the other paths to
# the host program and creates MC-GPU_track_v1.5b.cu, a copy of the kernel file whose tracking
# function takes its thread number and a parameter structure. The original kernel file is not
# changed. Products in upstream/:
#   MC-GPU_v1.5b.x         the program: original kernel, or with MCGPU_PTX=<module> an OptiX
#                          ray generation program
#   mcgpu_plain.ptx        OptiX device module without reorder calls
#   mcgpu_ser.ptx          reorder before the branch on the kind of interaction and when an
#                          x ray has left the voxels
#   mcgpu_hm_ser.ptx       OptiX device module with the branch as a ray (add/
#                          mcgpu_hitmiss_device.cu): after the Woodcock loop the ray generation
#                          program sends a ray onto one of three strips, whose closest-hit
#                          programs do the Compton, the Rayleigh and the photoelectric
#                          interaction, or past the strips, where the miss program tallies the
#                          image for an x ray outside the voxels; optixTraverse, optixReorder()
#                          by the program the ray reached, optixInvoke
#   MC-GPU_v1.5b_count.x   the program with event counters (kinds of interaction, x rays that
#                          enter the voxels, x rays that are not absorbed, delta events) in the
#                          kernel that MCGPU_CUDA_PARAMS=1 selects, which calls the same
#                          tracking function as the ray generation programs
# Environment: OPTIX (directory with include/optix.h), ARCH (number of the sm_ target),
# CUDA_HOME.
set -euo pipefail
cd "$(dirname "$0")"
REVISION=30b5e66cf5471101c6d584b5d1dbb11b9c242703
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4}
ARCH=${ARCH:-120}
export PATH=$CUDA_HOME/bin:$PATH

if [ ! -d upstream ]; then
  git clone https://github.com/DIDSR/VICTRE_MCGPU upstream
  git -C upstream checkout -q "$REVISION"
  git -C upstream apply --whitespace=nowarn ../mcgpu.patch
fi
cp add/mcgpu_params.h add/mcgpu_paths.h add/mcgpu_paths.cu add/mcgpu_optix_device.cu add/mcgpu_hitmiss.h add/mcgpu_hitmiss_device.cu upstream/
[ "${1:-}" = fetch ] && exit 0
OPTIX=${OPTIX:?set OPTIX to the directory that contains include/optix.h}

cd upstream
# -fmad=false: no fused multiply-add, so that the CUDA kernels and the OptiX programs round
# identically and all paths produce the same tallies. -Dregister=: the keyword is not part of
# the C++17 that nvcc compiles by default. --signed_chars and -fsigned-char: the program
# stores negative values in plain char (the binary trees of the voxels), and plain char is
# unsigned on aarch64 in device code as in host code unless both compilers are told otherwise.
common="-O3 -Dregister= -Xcudafe --signed_chars -Xcompiler -fsigned-char -arch=sm_$ARCH -I. -I$OPTIX/include -I$PWD/../../common"
rm -f mcgpu_paths.o mcgpu_paths_count.o MC-GPU_v1.5b.x MC-GPU_v1.5b_count.x
nvcc $common -fmad=false -c mcgpu_paths.cu -o mcgpu_paths.o > build.log 2>&1 || { tail -n 30 build.log; exit 1; }
nvcc $common -fmad=false MC-GPU_v1.5b.cu mcgpu_paths.o -o MC-GPU_v1.5b.x -lz -ldl >> build.log 2>&1 || { tail -n 30 build.log; exit 1; }
nvcc $common -fmad=false -DMCGPU_COUNT_EVENTS -c mcgpu_paths.cu -o mcgpu_paths_count.o > build_count.log 2>&1 || { tail -n 30 build_count.log; exit 1; }
nvcc $common -fmad=false MC-GPU_v1.5b.cu mcgpu_paths_count.o -o MC-GPU_v1.5b_count.x -lz -ldl >> build_count.log 2>&1 || { tail -n 30 build_count.log; exit 1; }
# nvcc's ptxas check fails on the OptiX intrinsics after the file is written, see ../common/rules.mk
ptx="nvcc -O3 -Dregister= -Xcudafe --signed_chars -fmad=false --ptx -arch=compute_$ARCH -I. -I$OPTIX/include -I$PWD/../../common"
rm -f mcgpu_plain.ptx mcgpu_ser.ptx mcgpu_hm_ser.ptx
$ptx mcgpu_optix_device.cu -o mcgpu_plain.ptx > ptx_plain.log 2>&1 || grep -q 'entry __raygen__' mcgpu_plain.ptx || { tail -n 30 ptx_plain.log; exit 1; }
$ptx -DMCGPU_REORDER mcgpu_optix_device.cu -o mcgpu_ser.ptx > ptx_ser.log 2>&1 || grep -q 'entry __raygen__' mcgpu_ser.ptx || { tail -n 30 ptx_ser.log; exit 1; }
$ptx mcgpu_hitmiss_device.cu -o mcgpu_hm_ser.ptx > ptx_hm_ser.log 2>&1 || grep -q 'entry __raygen__' mcgpu_hm_ser.ptx || { tail -n 30 ptx_hm_ser.log; exit 1; }
echo "build ok"
