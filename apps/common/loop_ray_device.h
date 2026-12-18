// A loop whose test is a ray. Before every stretch of the loop the state of the task decides
// where its ray goes: a task that has work left sends it onto strip 0, whose closest-hit
// program runs the stretch; a task that has ended sends it past the strips, and the miss
// program records the result, after which the thread is done. The state travels in the payload,
// so it is a plain struct of at most 32 words, and the pipeline needs that many payload values.
// Include after <optix.h>.
//   closest-hit program   State s = payload_state<State>(); ...; set_payload_state(s);
//   miss program          const State s = payload_state<State>(); ...
//   ray generation        loop_as_rays(handle, state, [](const State& s) { return ...; });
#pragma once
#include <utility>
#include "strips_device.h"

template<class State> constexpr unsigned kStateWords = sizeof(State) / sizeof(unsigned);

#define LOOP_RAY_WORDS(F) \
    F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15) \
    F(16) F(17) F(18) F(19) F(20) F(21) F(22) F(23) F(24) F(25) F(26) F(27) F(28) F(29) F(30) F(31)

template<class State> static __forceinline__ __device__ State payload_state() {
    static_assert(sizeof(State) % sizeof(unsigned) == 0 && kStateWords<State> <= 32, "the payload holds 32 words");
    unsigned w[kStateWords<State>];
#define LOOP_RAY_GET(k) if constexpr (k < kStateWords<State>) w[k] = optixGetPayload_##k();
    LOOP_RAY_WORDS(LOOP_RAY_GET)
#undef LOOP_RAY_GET
    State s;
    __builtin_memcpy(&s, w, sizeof s);
    return s;
}

template<class State> static __forceinline__ __device__ void set_payload_state(const State& s) {
    unsigned w[kStateWords<State>];
    __builtin_memcpy(w, &s, sizeof s);
#define LOOP_RAY_SET(k) if constexpr (k < kStateWords<State>) optixSetPayload_##k(w[k]);
    LOOP_RAY_WORDS(LOOP_RAY_SET)
#undef LOOP_RAY_SET
}

// Traverses to a hit object, reorders the threads by their hit objects and invokes the hit or
// miss program the ray reached.
template<class State, std::size_t... K>
static __forceinline__ __device__ void trace_state(OptixTraversableHandle handle, float3 origin, State& s, std::index_sequence<K...>) {
    unsigned w[sizeof...(K)];
    __builtin_memcpy(w, &s, sizeof s);
    optixTraverse(handle, STRIP_RAY(origin, 0), w[K]...);
    optixReorder();
    optixInvoke(w[K]...);
    __builtin_memcpy(&s, w, sizeof s);
}

template<class State, class Alive>
static __forceinline__ __device__ void loop_as_rays(OptixTraversableHandle handle, State s, Alive has_work) {
    for (;;) {
        const bool more = has_work(s);
        trace_state(handle, more ? strip_origin(0) : strip_miss_origin(), s, std::make_index_sequence<kStateWords<State>>{});
        if (!more) return;
    }
}
