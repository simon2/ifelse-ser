// Device side of strips.h: the rays that select a program. Include after <optix.h>.
#pragma once

// A ray from this point straight down hits strip k, whatever `spread` in [0, 1) is; `spread`
// only moves the ray within the strip.
static __forceinline__ __device__ float3 strip_origin(unsigned k, float spread = 0.5f) {
    return make_float3(static_cast<float>(k) + 0.25f + 0.5f * spread, 0.5f, 1.0f);
}

// A ray from this point straight down falls past the row of strips.
static __forceinline__ __device__ float3 strip_miss_origin() { return make_float3(-1.5f, 0.5f, 1.0f); }

// The arguments of optixTraverse between the handle and the payload, for a ray
// from `origin` straight down that runs miss program `miss_index` when it hits no strip.
#define STRIP_RAY(origin, miss_index) \
    (origin), make_float3(0.0f, 0.0f, -1.0f), 0.0f, 2.0f, 0.0f, \
    OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, (miss_index)
