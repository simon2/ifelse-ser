// The optical depth that the minor gases of an atmosphere add in one layer at one g-point
// (a sample of the spectrum), from the CUDA kernel gas_optical_depths_minor_kernel of
// rte-rrtmgp-cpp (https://github.com/microhh/rte-rrtmgp-cpp, revision b602dc2,
// src_kernels_cuda_rt/gas_optics_rrtmgp_kernels_rt.cu), BSD 3-Clause, see LICENSE.RTE-RRTMGP.
// Changes: usable on host and device, the column, layer and g-point are arguments, the
// arguments that were not used are left out, and the sum is returned instead of added to the
// output array.
#pragma once
#include "hd.h"

using Float = double;   // the defaults of the original
using Bool = int;

// The minor gases of the lower or the upper atmosphere.
struct MinorTables {
    const Float* kminor;
    const int* minor_limits_gpt;
    const int* first_last_minor;
    const Bool* minor_scales_with_density;
    const Bool* scale_by_complement;
    const int* idx_minor;
    const int* idx_minor_scaling;
    const int* kminor_start;
};

HD Float gas_optical_depths_minor(
        const int icol, const int ilay,
        const int ncol, const int nlay, const int igpt,
        const int ntemp, const int neta,
        const int idx_h2o, const int idx_tropo,
        const MinorTables& m,
        const Float* __restrict__ play,
        const Float* __restrict__ tlay,
        const Float* __restrict__ col_gas,
        const Float* __restrict__ fminor,
        const int* __restrict__ jeta,
        const int* __restrict__ jtemp,
        const Bool* __restrict__ tropo)
{
    Float tau = Float(0.);
    const int ncollay = ncol * nlay;
    const int idx_collay = icol + ilay*ncol;

    const int minor_start = m.first_last_minor[2*igpt];
    const int minor_end   = m.first_last_minor[2*igpt+1];

    if ((tropo[idx_collay] == idx_tropo) && (minor_start >= 0) )
    {
        const int idx_fcl2 = 2 * 2 * idx_collay;
        const int idx_fcl1 = 2 *     idx_collay;

        const Float* kfminor = &fminor[idx_fcl2];
        const Float* kin = &m.kminor[0];

        const int j0 = jeta[idx_fcl1];
        const int j1 = jeta[idx_fcl1+1];
        const int kjtemp = jtemp[idx_collay];

        for (int imnr=minor_start; imnr<=minor_end; ++imnr)
        {
            Float scaling = col_gas[idx_collay + m.idx_minor[imnr] * ncollay];

            if (m.minor_scales_with_density[imnr])
            {
                const Float PaTohPa = Float(0.01);
                scaling *= PaTohPa * play[idx_collay] / tlay[idx_collay];

                if (m.idx_minor_scaling[imnr] > 0)
                {
                    const int idx_collaywv = idx_collay + idx_h2o*ncollay;
                    const Float vmr_fact = Float(1.) / col_gas[idx_collay];
                    const Float dry_fact = Float(1.) / (Float(1.) + col_gas[idx_collaywv] * vmr_fact);

                    if (m.scale_by_complement[imnr])
                        scaling *= (Float(1.) - col_gas[idx_collay + m.idx_minor_scaling[imnr] * ncollay] * vmr_fact * dry_fact);
                    else
                        scaling *= col_gas[idx_collay + m.idx_minor_scaling[imnr] * ncollay] * vmr_fact * dry_fact;
                }
            }

            const int start_of_band = m.minor_limits_gpt[2*imnr]-1;
            const int gpt_offset = m.kminor_start[imnr]-1;

            Float ltau_minor = kfminor[0] * kin[(kjtemp-1) + (j0-1)*ntemp + (igpt-start_of_band+gpt_offset)*ntemp*neta] +
                               kfminor[1] * kin[(kjtemp-1) +  j0   *ntemp + (igpt-start_of_band+gpt_offset)*ntemp*neta] +
                               kfminor[2] * kin[kjtemp     + (j1-1)*ntemp + (igpt-start_of_band+gpt_offset)*ntemp*neta] +
                               kfminor[3] * kin[kjtemp     +  j1   *ntemp + (igpt-start_of_band+gpt_offset)*ntemp*neta];

            tau += ltau_minor * scaling;
        }
    }
    return tau;
}
