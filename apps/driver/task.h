// The launch parameters of every application. The application's app.h, found through the
// include path, provides
//   Inputs                           plain struct with the pointers to the input arrays
//   Result                           plain struct, the result of one task
//   kKeyBits, kBranches              the kinds of task: key values 0 .. kBranches-1
//   APP_INNER_REGROUP                1 if run_task calls regroup at a point inside its work;
//                                    the reorder path then reorders there, otherwise before the
//                                    task, with task_key as hint
//   task_key(in, i)                  the kind of task i, which decides the branch it takes or
//                                    roughly how much work it is
//   run_task(in, i, regroup)         the whole task, with its own if/else and loops
//   run_branch<K>(in, i)             the work of a task whose kind is K
// An application whose tasks cannot be told apart before they run defines APP_KEYED as 0 and
// leaves out task_key and run_branch; the paths that depend on the kind are then missing.
// An application whose loop can stop between two passes and go on later defines APP_LOOP as 1;
// hitmiss.cu then turns the test of the loop into a ray. It provides
//   LoopState                        plain struct of at most 32 words, all that a task carries
//                                    from one stretch of its loop to the next
//   loop_begin(in, i)                the state before the loop
//   loop_has_work(state)             whether the loop goes on
//   loop_stretch(in, i, state)       the passes between two calls of regroup in run_task
//   loop_result(in, i, state)        the result of a task whose loop has ended
// An application that updates an array in place instead of returning results defines APP_STATE
// as 1 and Result as an empty struct; see driver/main.cu.
#pragma once
#include "hd.h"
#include "app.h"

#ifndef APP_KEYED
#define APP_KEYED 1
#endif
#if !APP_KEYED
#define APP_BRANCHES 1
#endif
#ifndef APP_LOOP
#define APP_LOOP 0
#endif
#ifndef APP_INNER_REGROUP
#define APP_INNER_REGROUP 0
#endif
#if APP_KEYED && APP_LOOP
#error "hitmiss.cu turns either the kind of a task or its loop into a ray"
#endif

// Number of closest-hit programs hitmiss.cu compiles for APP_BRANCHES kinds.
#if APP_BRANCHES > 16
#define APP_PROGRAMS 32
#elif APP_BRANCHES > 8
#define APP_PROGRAMS 16
#elif APP_BRANCHES > 4
#define APP_PROGRAMS 8
#else
#define APP_PROGRAMS APP_BRANCHES
#endif

struct Params {
    Inputs in;
    Result* out;
    const unsigned* order;       // sorted CUDA path only: task handled by each thread
    unsigned long long handle;   // rt_hm_ser only: acceleration structure with the strips
};
