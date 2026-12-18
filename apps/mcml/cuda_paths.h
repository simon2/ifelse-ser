#pragma once
#include <cuda_runtime.h>
#include "photon.h"

// History based: one thread per packet, each runs its packet to the end.
void launch_history(const Medium& m, unsigned n, Outcome* out, cudaStream_t stream);

// Refill: `threads` threads share the counter `next` of packet numbers; a thread whose packet
// ended starts the next one at once. This is how GPU photon transport codes keep warps full.
void launch_refill(const Medium& m, unsigned n, unsigned threads, Outcome* out, unsigned* next, cudaStream_t stream);
