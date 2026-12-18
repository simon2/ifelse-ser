// The cascade of local binary patterns of OpenCV's CUDA object detector
// (https://github.com/opencv/opencv_contrib, release 4.12.0,
// modules/cudaobjdetect/src/cuda/lbp.cu, struct LBP and struct Cascade), Apache License 2.0.
// Changes: usable on host and device, the position in the integral image is one index instead
// of x and y, uchar4 is written as a struct, and before stage kRegroupStage the cascade calls
// `regroup`. The first stage is an argument, 0 for the whole cascade.
#pragma once
#include "hd.h"

struct Stage { int first; int ntrees; float threshold; };
struct ClNode { int left; int right; int featureIdx; };
struct Feature { unsigned char x, y, z, w; };

constexpr int kRegroupStage = 3;

HD int lbp_evaluate(const int* integral, int ty, int fh, int fw, int& shift) {
    int anchors[9];

    anchors[0]  = integral[ty];
    anchors[1]  = integral[ty + fw];
    anchors[0] -= anchors[1];
    anchors[2]  = integral[ty + fw * 2];
    anchors[1] -= anchors[2];
    anchors[2] -= integral[ty + fw * 3];

    ty += fh;
    anchors[3]  = integral[ty];
    anchors[4]  = integral[ty + fw];
    anchors[3] -= anchors[4];
    anchors[5]  = integral[ty + fw * 2];
    anchors[4] -= anchors[5];
    anchors[5] -= integral[ty + fw * 3];

    anchors[0] -= anchors[3];
    anchors[1] -= anchors[4];
    anchors[2] -= anchors[5];
    // 0 - 2 contains s0 - s2

    ty += fh;
    anchors[6]  = integral[ty];
    anchors[7]  = integral[ty + fw];
    anchors[6] -= anchors[7];
    anchors[8]  = integral[ty + fw * 2];
    anchors[7] -= anchors[8];
    anchors[8] -= integral[ty + fw * 3];

    anchors[3] -= anchors[6];
    anchors[4] -= anchors[7];
    anchors[5] -= anchors[8];
    // 3 - 5 contains s3 - s5

    anchors[0] -= anchors[4];
    anchors[1] -= anchors[4];
    anchors[2] -= anchors[4];
    anchors[3] -= anchors[4];
    anchors[5] -= anchors[4];

    int response = (~(anchors[0] >> 31)) & 4;
    response |= (~(anchors[1] >> 31)) & 2;
    response |= (~(anchors[2] >> 31)) & 1;

    shift = (~(anchors[5] >> 31)) & 16;
    shift |= (~(anchors[3] >> 31)) & 1;

    ty += fh;
    anchors[0]  = integral[ty];
    anchors[1]  = integral[ty + fw];
    anchors[0] -= anchors[1];
    anchors[2]  = integral[ty + fw * 2];
    anchors[1] -= anchors[2];
    anchors[2] -= integral[ty + fw * 3];

    anchors[6] -= anchors[0];
    anchors[7] -= anchors[1];
    anchors[8] -= anchors[2];
    // 0 - 2 contains s6 - s8

    anchors[6] -= anchors[4];
    anchors[7] -= anchors[4];
    anchors[8] -= anchors[4];

    shift |= (~(anchors[6] >> 31)) & 2;
    shift |= (~(anchors[7] >> 31)) & 4;
    shift |= (~(anchors[8] >> 31)) & 8;
    return response;
}

struct Cascade {
    const Stage* stages;
    const ClNode* nodes;
    const float* leaves;
    const int* subsets;
    const Feature* features;
    int nstages;
    int subsetSize;

    // Stages first .. last-1; true if the window passes all of them.
    template<class Regroup>
    HD bool operator()(const int* integral, int position, int pitch, int first, int last, Regroup regroup) const {
        for (int s = first; s < last; ++s) {
            if (s == kRegroupStage) regroup(1u);
            float sum = 0;
            const Stage stage = stages[s];
            int current_node = stage.first;
            int current_leave = 2 * stage.first;
            for (int t = 0; t < stage.ntrees; t++) {
                const ClNode node = nodes[current_node];
                const Feature feature = features[node.featureIdx];

                int shift;
                const int c = lbp_evaluate(integral, position + feature.y * pitch + feature.x, feature.w * pitch, feature.z, shift);
                const int idx = (subsets[current_node * subsetSize + c] & (1 << shift)) ? current_leave : current_leave + 1;
                sum += leaves[idx];

                current_node += 1;
                current_leave += 2;
            }

            if (sum < stage.threshold) return false;
        }
        return true;
    }
};
