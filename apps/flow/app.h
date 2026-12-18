// The movement between two photos: every pixel corrects its estimate until it changes by less
// than a hundredth of a pixel, at most 30 times. How often is only known at the end.
#pragma once
#include "pyrlk_dense.h"

#define APP_NAME "flow"
#define APP_KEYED 0
#define APP_INNER_REGROUP 1
#define APP_LOOP 1
constexpr unsigned kKeyBits = 1;

constexpr int kTile = 16;        // the original works in blocks of 16 x 16 pixels

struct Inputs { const unsigned* pixel; FlowLevel level; };   // pixel = x + cols * y, block after block
struct Result { float2 uv; };

template<class Regroup> __device__ inline Result run_task(const Inputs& in, unsigned i, Regroup regroup) {
    const int p = static_cast<int>(in.pixel[i]);
    return Result{flow_at(in.level, p % in.level.cols, p / in.level.cols, regroup)};
}

// The same loop in stretches of one iteration. `left` is the number of iterations that may
// follow; a pixel without a result ends at its own place, which is a movement of 0.
struct LoopState { float x, y, A11, A12, A22; int left; };
__device__ inline LoopState loop_begin(const Inputs& in, unsigned i) {
    const int p = static_cast<int>(in.pixel[i]), x = p % in.level.cols, y = p / in.level.cols;
    FlowState f;
    if (!flow_begin(in.level, x, y, f)) return {static_cast<float>(x), static_cast<float>(y), 0.0f, 0.0f, 0.0f, 0};
    return {f.nextPt.x, f.nextPt.y, f.A11, f.A12, f.A22, c_iters};
}
__device__ inline bool loop_has_work(const LoopState& s) { return s.left != 0; }
__device__ inline void loop_stretch(const Inputs& in, unsigned i, LoopState& s) {
    const int p = static_cast<int>(in.pixel[i]), x = p % in.level.cols, y = p / in.level.cols;
    FlowState f{{s.x, s.y}, s.A11, s.A12, s.A22};
    const FlowStep step = flow_iteration(in.level, x, y, f);
    s.left = step == kFlowGoesOn ? s.left - 1 : 0;
    s.x = step == kFlowOutside ? static_cast<float>(x) : f.nextPt.x;
    s.y = step == kFlowOutside ? static_cast<float>(y) : f.nextPt.y;
}
__device__ inline Result loop_result(const Inputs& in, unsigned i, const LoopState& s) {
    const int p = static_cast<int>(in.pixel[i]);
    return Result{{s.x - p % in.level.cols, s.y - p / in.level.cols}};
}
