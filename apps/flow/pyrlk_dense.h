// One pixel of one level of the dense Lucas-Kanade optical flow of OpenCV
// (https://github.com/opencv/opencv_contrib, release 4.12.0,
// modules/cudaoptflow/src/cuda/pyrlk.cu, denseKernel without the error output), Apache License
// 2.0, see LICENSE.OpenCV. The original lets a block of 16 x 16 threads fill three patches in
// shared memory, the image and its two derivatives, and every thread then reads its window from
// them. Changes: the three patches are arrays for the whole level that flow_patch_at fills
// beforehand, with the same formulas, the result is returned, 0 where the original writes
// nothing, what comes before the loop and one iteration of it are functions of their own, and
// `regroup` is called before every iteration.
#pragma once
#include <texture_types.h>
#include <cuda_runtime.h>
#include "hd.h"

constexpr int c_winSize_x = 13, c_winSize_y = 13;   // the defaults of OpenCV
constexpr int c_halfWin_x = (c_winSize_x - 1) / 2, c_halfWin_y = (c_winSize_y - 1) / 2;
constexpr int c_iters = 30;

struct FlowLevel {
    int rows, cols;
    cudaTextureObject_t imageI, imageJ;             // linear interpolation, clamped at the border
    const int* I_patch;                             // (cols + 2 c_halfWin_x) values per row
    const int* dIdx_patch;
    const int* dIdy_patch;
    const float* prevU;                             // flow of the next coarser level
    const float* prevV;
    int prevCols;
};

struct Patch { int I, dIdx, dIdy; };

__device__ inline Patch flow_patch_at(cudaTextureObject_t image, int i, int j) {
    const auto texI = [&](float y, float x) { return tex2D<float>(image, x, y); };
    float x = - c_halfWin_x + j + 0.5f;
    float y = - c_halfWin_y + i + 0.5f;
    Patch p;
    p.I = texI(y, x);

    // Scharr Deriv

    p.dIdx = 3 * texI(y - 1, x + 1) + 10 * texI(y, x + 1) + 3 * texI(y + 1, x + 1) -
        (3 * texI(y - 1, x - 1) + 10 * texI(y, x - 1) + 3 * texI(y + 1, x - 1));

    p.dIdy = 3 * texI(y + 1, x - 1) + 10 * texI(y + 1,x) + 3 * texI(y+ 1, x + 1) -
        (3 * texI(y - 1, x - 1) + 10 * texI(y - 1,x) + 3 * texI(y - 1, x + 1));
    return p;
}

struct FlowState { float2 nextPt; float A11, A12, A22; };

// Before the loop; false where the movement cannot be determined.
__device__ inline bool flow_begin(const FlowLevel& level, const int x, const int y, FlowState& s) {
    const int patchWidth = level.cols + 2 * c_halfWin_x;

    int A11i = 0;
    int A12i = 0;
    int A22i = 0;

    for (int i = 0; i < c_winSize_y; ++i)
    {
        for (int j = 0; j < c_winSize_x; ++j)
        {
            int dIdx = level.dIdx_patch[(y + i) * patchWidth + (x + j)];
            int dIdy = level.dIdy_patch[(y + i) * patchWidth + (x + j)];

            A11i += dIdx * dIdx;
            A12i += dIdx * dIdy;
            A22i += dIdy * dIdy;
        }
    }

    float A11 = A11i;
    float A12 = A12i;
    float A22 = A22i;

    float D = A11 * A22 - A12 * A12;

    if (D < 1.192092896e-07f)
        return false;

    D = 1.f / D;

    A11 *= D;
    A12 *= D;
    A22 *= D;

    s.A11 = A11;
    s.A12 = A12;
    s.A22 = A22;
    s.nextPt.x = x + level.prevU[y/2 * level.prevCols + x/2] * 2.0f;
    s.nextPt.y = y + level.prevV[y/2 * level.prevCols + x/2] * 2.0f;
    return true;
}

enum FlowStep { kFlowGoesOn, kFlowConverged, kFlowOutside };

__device__ inline FlowStep flow_iteration(const FlowLevel& level, const int x, const int y, FlowState& s) {
    const int rows = level.rows, cols = level.cols, patchWidth = cols + 2 * c_halfWin_x;
    const auto texJ = [&](float y, float x) { return tex2D<float>(level.imageJ, x, y); };

    if (s.nextPt.x < 0 || s.nextPt.x >= cols || s.nextPt.y < 0 || s.nextPt.y >= rows)
        return kFlowOutside;

    int b1 = 0;
    int b2 = 0;

    for (int i = 0; i < c_winSize_y; ++i)
    {
        for (int j = 0; j < c_winSize_x; ++j)
        {
            int I = level.I_patch[(y + i) * patchWidth + x + j];
            int J = texJ(s.nextPt.y - c_halfWin_y + i + 0.5f, s.nextPt.x - c_halfWin_x + j + 0.5f);

            int diff = (J - I) * 32;

            int dIdx = level.dIdx_patch[(y + i) * patchWidth + (x + j)];
            int dIdy = level.dIdy_patch[(y + i) * patchWidth + (x + j)];

            b1 += diff * dIdx;
            b2 += diff * dIdy;
        }
    }

    float2 delta;
    delta.x = s.A12 * b2 - s.A22 * b1;
    delta.y = s.A12 * b1 - s.A11 * b2;

    s.nextPt.x += delta.x;
    s.nextPt.y += delta.y;

    return ::fabs(delta.x) < 0.01f && ::fabs(delta.y) < 0.01f ? kFlowConverged : kFlowGoesOn;
}

template<class Regroup>
__device__ inline float2 flow_at(const FlowLevel& level, const int x, const int y, Regroup regroup) {
    const float2 unknown = {0.0f, 0.0f};
    FlowState s;
    if (!flow_begin(level, x, y, s))
        return unknown;
    for (int k = 0; k < c_iters; ++k)
    {
        regroup(0u);
        const FlowStep step = flow_iteration(level, x, y, s);
        if (step == kFlowOutside)
            return unknown;
        if (step == kFlowConverged)
            break;
    }
    return {s.nextPt.x - x, s.nextPt.y - y};
}
