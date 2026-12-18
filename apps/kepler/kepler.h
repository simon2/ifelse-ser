// Kepler's equation as solved by orbitize! (https://github.com/sblunt/orbitize, revision
// a228683, orbitize/kepler.c: newton_solver, mikkola_solver, calc_ecc_anom), BSD 3-Clause,
// see LICENSE.orbitize. Changes: the functions are usable on host and device, and the long
// descriptions of the arguments are left out.
#pragma once
#include <cmath>
#include "hd.h"

#ifndef M_PI
#define M_PI           3.14159265358979323846  /* pi */
#endif
#define MIKKOLA_THRESHOLD 0.4

HD double newton_solver(
    const double manom, 
    const double ecc, 
    const double tol, 
    const int max_iter) {
    double diff;
    int niter = 0;
    double eanom = manom;
    
    // Let's do one iteration to start with
    eanom -= (eanom - (ecc * sin(eanom)) - manom) / (1.0 - (ecc * cos(eanom)));
    diff = (eanom - (ecc * sin(eanom)) - manom) / (1.0 - (ecc * cos(eanom)));

    while ((fabs(diff) > tol) && (niter <= max_iter)){
        eanom -= diff;
        diff = (eanom - (ecc * sin(eanom)) - manom) / (1.0 - (ecc * cos(eanom)));
        niter += 1;
    }

    // If it has not converged, set eccentricity to -1 to signal that it needs to be
    // solved using the analytical version. Note this behavior is a bit different from the 
    // numpy implementation
    if (niter >= max_iter){
        // printf("%f %f %f %f >= %d iter\n", manom, eanom, diff, ecc, max_iter);
        eanom = -1.0;
    }
    return eanom;
}

HD double mikkola_solver(const double manom, const double ecc) {
    double eanom;
    double alpha, beta, aux, z, s0, s1, se0, ce0;
    double f, f1, f2, f3, f4, u1, u2, u3;

    alpha = (1.0 - ecc) / ((4.0 * ecc) + 0.5);
    beta = (0.5 * manom) / ((4.0 * ecc) + 0.5);

    aux = sqrt(beta*beta + alpha*alpha*alpha);
    z = cbrt(fabs(beta + aux));

    s0 = z - (alpha/z);
    s1 = s0 - (0.078*(pow(s0, 5))) / (1.0 + ecc);
    eanom = manom + (ecc * (3.0*s1 - 4.0*(s1*s1*s1)));

    se0=sin(eanom);
    ce0=cos(eanom);

    f  = eanom-ecc*se0-manom;
    f1 = 1.0-ecc*ce0;
    f2 = ecc*se0;
    f3 = ecc*ce0;
    f4 = -f2;
    u1 = -f/f1;
    u2 = -f/(f1+0.5*f2*u1);
    u3 = -f/(f1+0.5*f2*u2+(1.0/6.0)*f3*u2*u2);
    eanom += -f/(f1+0.5*f2*u3+(1.0/6.0)*f3*u3*u3+(1.0/24.0)*f4*(u3*u3*u3));
    
    return eanom;
}

HD double calc_ecc_anom(
    const double manom,
    const double ecc,
    const double tol,
    const int max_iter) {
    double eanom = 0.0;
    if (ecc == 0.0) {
        return manom;
    }
    if (ecc < MIKKOLA_THRESHOLD) {
        eanom = newton_solver(manom, ecc, tol, max_iter);
    }
    if (ecc >= MIKKOLA_THRESHOLD || eanom == -1.0) {
        if (manom > M_PI) {
            eanom = 2. * M_PI - mikkola_solver(2. * M_PI - manom, ecc);
        } else {
            eanom = mikkola_solver(manom, ecc);
        }
    }
    return eanom;
}

