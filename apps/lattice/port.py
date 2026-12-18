#!/usr/bin/env python3
"""Extracts the lattice Boltzmann kernel stream_collide of FluidX3D and the functions it calls
from the OpenCL source and writes them as one header for host and device. The settings are the
defaults of FluidX3D (velocity set D3Q19, collision operator SRT, distribution functions stored
as 16-bit numbers) with a volume force. The arithmetic, the branches and the in-place streaming
stay as they are. FluidX3D may be used for research, education and personal use but not
commercially; the source and the header this script writes are not part of this repository.

    python3 -I lattice/port.py kernel.cpp OUT.h
"""
import re
import sys

text = open(sys.argv[1]).read()
# The kernels are string literals made by the macro R(...), with preprocessor lines in between.
text = re.sub(r'\)\+"(#[^"\n]*)"\+R\(', r"\n\1\n", text)
text = re.sub(r"\)\+R\(", "\n", text)
text = re.sub(r'kernel void stream_collide\n?\)\+"\("\+R\(', "kernel void stream_collide(", text)
text = re.sub(r'\)\s*\{ // main LBM kernel', ") { // main LBM kernel", text)


def function(start):
    i = text.index(start)
    return text[i:re.compile(r"^\}", re.M).search(text, i).end()] + "\n"


def once(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)


parts = [function(start) for start in (
    "uint3 coordinates(const uxx n)", "bool is_halo(const uxx n)", "ulong index_f(const uxx n, const uint i)",
    "char c(const uint i)", "float w(const uint i)", "void calculate_indices(const uxx n", "void neighbors(const uxx n, uxx* j)",
    "void calculate_f_eq(", "void calculate_rho_u(", "void calculate_forcing_terms(", "void load_f(const uxx n, float* fhn",
    "void store_f(const uxx n, const float* fhn")]
tables = []
for name in ("constant char c_data[", "constant float w_data["):
    i = text.index(name)
    tables.append(text[i:text.index("};", i) + 2].replace("constant char", "static constexpr signed char").replace("constant ", "static constexpr "))
# Plain char is unsigned on some machines.
parts[3] = "signed " + once(parts[3], "{\n", "{\n" + tables[0] + "\n")
parts[4] = once(parts[4], "{\n", "{\n" + tables[1] + "\n")
parts = [re.sub(r"^", "HD ", p, count=1) for p in parts]

i = text.index("const uxx n = get_global_id(0);", text.index("kernel void stream_collide"))
body = text[i:text.index("} // stream_collide()", i)]
body = once(body, "const uxx n = get_global_id(0); // n = x+(y+z*Ny)*Nx\n", "")
assert "flagsn_bo==TYPE_S" in body and body.count("return;") == 3
parts.append("HD void stream_collide(const uxx n, global fpxx* fi, global float* rho, global float* u, const global uchar* flags, "
             "const ulong t, const float fx, const float fy, const float fz) {\n" + body + "}\n")
code = "\n".join(parts)
code = re.sub(r"\(uint3\)\(", "make_uint3_(", code)
code = re.sub(r"\(float3\)\(", "make_float3_(", code)
code = re.sub(r"\buint3\b", "uint3_", code)
code = re.sub(r"\bglobal ", "", code)
code = re.sub(r"\bulong\b", "ulong_", code)   # some systems define ulong as another type
code = re.sub(r"(\d)ul\b", r"\1ull", code)
with open(sys.argv[2], "w") as out:
    out.write("""// Written by lattice/port.py from FluidX3D (https://github.com/ProjectPhysX/FluidX3D), Copyright
// (c) 2022-2026 Dr. Moritz Lehmann. This is an altered version and not the original software.
// Its licence allows research, education and personal use, and forbids commercial and military
// use; see LICENSE.md of FluidX3D.
#pragma once
#include <cuda_fp16.h>
#include "hd.h"

#define D3Q19
#define SRT
#define VOLUME_FORCE
#define def_velocity_set 19u
#define def_c 0.57735027f
#define def_w0 (1.0f/3.0f)
#define def_ws (1.0f/18.0f)
#define def_we (1.0f/36.0f)
#define def_w (1.0f/(3.0f*kViscosity+0.5f))
#define def_Dx 1u
#define def_Dy 1u
#define def_Dz 1u
#define def_N ((ulong_)def_Nx*(ulong_)def_Ny*(ulong_)def_Nz)
#define TYPE_S 0x01
#define TYPE_G 0x20
#define TYPE_BO 0x03
#define TYPE_SU 0x38
#define load(p,o) (__half2float((p)[o])*3.0517578E-5f)
#define store(p,o,x) ((p)[o] = __float2half_rn((x)*32768.0f))

typedef unsigned int uint;
typedef unsigned long long ulong_;
typedef unsigned char uchar;
typedef uint uxx;
typedef __half fpxx;
struct uint3_ { uint x, y, z; };
HD uint3_ make_uint3_(uint x, uint y, uint z) { return {x, y, z}; }
HD float sq(const float x) { return x*x; }
HD float fma_(float a, float b, float c) { return ::fmaf(a, b, c); }
HD float clamp(float x, float lo, float hi) { return ::fminf(::fmaxf(x, lo), hi); }
#define fma fma_
#ifdef __CUDACC__
#define HDS __host__ __device__ static inline
#else
#define HDS static inline
#endif

""")
    # The size of the grid is a compile-time constant, as in the original.
    out.write("template<uint def_Nx, uint def_Ny, uint def_Nz> struct Lattice {\n" + re.sub(r"^HD ", "HDS ", code, flags=re.M) + "};\n\n")
    out.write("#undef fma\n#undef load\n#undef store\n")
