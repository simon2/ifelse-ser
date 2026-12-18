// Is a point inside the sphere through four others? The adaptive test of gDel3D
// (https://github.com/ashwin/gDel3D, GDelFlipping/src/gDel3D/GPU/KerShewchuk.h and GPUDecl.h),
// Cao Thanh Tung and Ashwin Nanjappa, National University of Singapore, BSD 3-Clause, see
// LICENSE.gDel3D; after the robust predicates of J. R. Shewchuk. insphereFastAdaptExact first
// evaluates the determinant in plain arithmetic. If that is smaller than its error bound, it
// repeats the evaluation with more and more exact sums. Changes: usable on host and device,
// only the functions this test needs, and `regroup` is called before the exact part.
#pragma once
#include <cmath>
#include "hd.h"

typedef double RealType;
#define Absolute(a) fabs(a)
#define MUL(a,b)    ((a)*(b))

enum DPredicateBounds
{
    Splitter,       /* = 2^ceiling(p / 2) + 1.  Used to split floats in half. */
    Epsilon,        /* = 2^(-p).  Used to estimate roundoff errors. */

    /* A set of coefficients used to calculate maximum roundoff errors.          */
    Resulterrbound,
    CcwerrboundA,
    CcwerrboundB,
    CcwerrboundC,
    O3derrboundA,
    O3derrboundB,
    O3derrboundC,
    IccerrboundA,
    IccerrboundB,
    IccerrboundC,
    IsperrboundA,
    IsperrboundB,
    IsperrboundC,
    O3derrboundAlifted,
    O2derrboundAlifted,
    O1derrboundAlifted,

    DPredicateBoundNum  // Number of bounds in this enum
};

enum DPredicateSizes
{
    // Size of each array
    //AbcdSize    = 96,
    //BcdeSize    = 96,
    //CdeaSize    = 96,
    //DeabSize    = 96,
    //EabcSize    = 96,
    Temp96Size  = 96,
    //Temp192Size = 192,
    Det384xSize = 384,
    Det384ySize = 384,
    //Det384zSize = 384,
    DetxySize   = 768,
    AdetSize    = 1152,
    BdetSize    = 1152,
    //CdetSize    = 1152,
    //DdetSize    = 1152,
    //EdetSize    = 1152,
    AbdetSize   = 2304,
    //CddetSize   = 2304,
    CdedetSize  = 3456,
    //DeterSize   = 5760,

    // Total size
    PredicateTotalSize = 0
    //+ AbcdSize
    //+ BcdeSize
    //+ CdeaSize
    //+ DeabSize
    //+ EabcSize
    + Temp96Size
    //+ Temp192Size
    + Det384xSize
    + Det384ySize
    //+ Det384zSize
    + DetxySize
    + AdetSize
    + BdetSize
    //+ CdetSize
    //+ DdetSize
    //+ EdetSize
    + AbdetSize
    //+ CddetSize
    + CdedetSize
    // + DeterSize
};

#define Fast_Two_Sum_Tail(a, b, x, y) \
    bvirt = x - a; \
    y = b - bvirt

#define Fast_Two_Sum(a, b, x, y) \
    x = (RealType) (a + b); \
    Fast_Two_Sum_Tail(a, b, x, y)

#define Two_Sum_Tail(a, b, x, y) \
    bvirt = (RealType) (x - a); \
    avirt = x - bvirt; \
    bround = b - bvirt; \
    around = a - avirt; \
    y = around + bround

#define Two_Sum(a, b, x, y) \
    x = (RealType) (a + b); \
    Two_Sum_Tail(a, b, x, y)

#define Two_Diff_Tail(a, b, x, y) \
    bvirt = (RealType) (a - x); \
    avirt = x + bvirt; \
    bround = bvirt - b; \
    around = a - avirt; \
    y = around + bround

#define Two_Diff(a, b, x, y) \
    x = (RealType) (a - b); \
    Two_Diff_Tail(a, b, x, y)

#define Split(a, ahi, alo) \
    c = MUL(predConsts[ Splitter ], a); \
    abig = (RealType) (c - a); \
    ahi = c - abig; \
    alo = a - ahi

#define Two_Product_Tail(a, b, x, y) \
    Split(a, ahi, alo); \
    Split(b, bhi, blo); \
    err1 = x - MUL(ahi, bhi); \
    err2 = err1 - MUL(alo, bhi); \
    err3 = err2 - MUL(ahi, blo); \
    y = MUL(alo, blo) - err3

#define Two_Product(a, b, x, y) \
    x = MUL(a, b); \
    Two_Product_Tail(a, b, x, y)

/* Two_Product_Presplit() is Two_Product() where one of the inputs has       */
/*   already been split.  Avoids redundant splitting.                        */

#define Two_Product_Presplit(a, b, bhi, blo, x, y) \
    x = MUL(a, b); \
    Split(a, ahi, alo); \
    err1 = x - MUL(ahi, bhi); \
    err2 = err1 - MUL(alo, bhi); \
    err3 = err2 - MUL(ahi, blo); \
    y = MUL(alo, blo) - err3

/* Macros for summing expansions of various fixed lengths.  These are all    */
/*   unrolled versions of Expansion_Sum().                                   */

#define Two_One_Diff(a1, a0, b, x2, x1, x0) \
    Two_Diff(a0, b , _i, x0); \
    Two_Sum( a1, _i, x2, x1)

#define Two_Two_Diff(a1, a0, b1, b0, x3, x2, x1, x0) \
    Two_One_Diff(a1, a0, b0, _j, _0, x0); \
    Two_One_Diff(_j, _0, b1, x3, x2, x1)

/* Macros for multiplying expansions of various fixed lengths.               */

#define Two_One_Product(a1, a0, b, x3, x2, x1, x0) \
    Split(b, bhi, blo); \
    Two_Product_Presplit(a0, b, bhi, blo, _i, x0); \
    Two_Product_Presplit(a1, b, bhi, blo, _j, _0); \
    Two_Sum(_i, _0, _k, x1); \
    Fast_Two_Sum(_j, _k, x3, x2)

HD int d_scale_expansion_zeroelim
(
const RealType* predConsts,
int             elen,
RealType*       e,
RealType        b,
RealType*       h
)
{
    RealType Q, sum;
    RealType hh;
    RealType product1;
    RealType product0;
    int eindex, hindex;
    RealType enow;
    RealType bvirt;
    RealType avirt, bround, around;
    RealType c;
    RealType abig;
    RealType ahi, alo, bhi, blo;
    RealType err1, err2, err3;

    Split(b, bhi, blo);
    Two_Product_Presplit(e[0], b, bhi, blo, Q, hh);
    hindex = 0;
    if (hh != 0) {
        h[hindex++] = hh;
    }
    for (eindex = 1; eindex < elen; eindex++) {
        enow = e[eindex];
        Two_Product_Presplit(enow, b, bhi, blo, product1, product0);
        Two_Sum(Q, product0, sum, hh);
        if (hh != 0) {
            h[hindex++] = hh;
        }
        Fast_Two_Sum(product1, sum, Q, hh);
        if (hh != 0) {
            h[hindex++] = hh;
        }
    }
    if ((Q != 0.0) || (hindex == 0)) {
        h[hindex++] = Q;
    }
    return hindex;
}

HD int d_fast_expansion_sum_zeroelim
(
int      elen,
RealType *e,
int      flen,
RealType *f,
RealType *h
)
{
    RealType Q;
    RealType Qnew;
    RealType hh;
    RealType bvirt;
    RealType avirt, bround, around;
    int eindex, findex, hindex;
    RealType enow, fnow;

    enow = e[0];
    fnow = f[0];
    eindex = findex = 0;
    if ((fnow > enow) == (fnow > -enow)) {
        Q = enow;
        enow = e[++eindex];
    } else {
        Q = fnow;
        fnow = f[++findex];
    }
    hindex = 0;
    if ((eindex < elen) && (findex < flen)) {
        if ((fnow > enow) == (fnow > -enow)) {
            Fast_Two_Sum(enow, Q, Qnew, hh);
            enow = e[++eindex];
        } else {
            Fast_Two_Sum(fnow, Q, Qnew, hh);
            fnow = f[++findex];
        }
        Q = Qnew;
        if (hh != 0.0) {
            h[hindex++] = hh;
        }
        while ((eindex < elen) && (findex < flen)) {
            if ((fnow > enow) == (fnow > -enow)) {
                Two_Sum(Q, enow, Qnew, hh);
                enow = e[++eindex];
            } else {
                Two_Sum(Q, fnow, Qnew, hh);
                fnow = f[++findex];
            }
            Q = Qnew;
            if (hh != 0.0) {
                h[hindex++] = hh;
            }
        }
    }
    while (eindex < elen) {
        Two_Sum(Q, enow, Qnew, hh);
        enow = e[++eindex];
        Q = Qnew;
        if (hh != 0.0) {
            h[hindex++] = hh;
        }
    }
    while (findex < flen) {
        Two_Sum(Q, fnow, Qnew, hh);
        fnow = f[++findex];
        Q = Qnew;
        if (hh != 0.0) {
            h[hindex++] = hh;
        }
    }
    if ((Q != 0.0) || (hindex == 0)) {
        h[hindex++] = Q;
    }
    return hindex;
}

HD RealType d_fast_expansion_sum_sign
(
int      elen,
RealType *e,
int      flen,
RealType *f
)
{
    RealType Q;
    RealType lastTerm; 
    RealType Qnew;
    RealType hh;
    RealType bvirt;
    RealType avirt, bround, around;
    int eindex, findex;
    RealType enow, fnow;

    enow = e[0];
    fnow = f[0];
    eindex = findex = 0;
    if ((fnow > enow) == (fnow > -enow)) {
        Q = enow;
        enow = e[++eindex];
    } else {
        Q = fnow;
        fnow = f[++findex];
    }
    lastTerm = 0.0; 
    if ((eindex < elen) && (findex < flen)) {
        if ((fnow > enow) == (fnow > -enow)) {
            Fast_Two_Sum(enow, Q, Qnew, hh);
            enow = e[++eindex];
        } else {
            Fast_Two_Sum(fnow, Q, Qnew, hh);
            fnow = f[++findex];
        }
        Q = Qnew;
        if (hh != 0.0) {
            lastTerm = hh;
        }
        while ((eindex < elen) && (findex < flen)) {
            if ((fnow > enow) == (fnow > -enow)) {
                Two_Sum(Q, enow, Qnew, hh);
                enow = e[++eindex];
            } else {
                Two_Sum(Q, fnow, Qnew, hh);
                fnow = f[++findex];
            }
            Q = Qnew;
            if (hh != 0.0) {
                lastTerm = hh;
            }
        }
    }
    while (eindex < elen) {
        Two_Sum(Q, enow, Qnew, hh);
        enow = e[++eindex];
        Q = Qnew;
        if (hh != 0.0) {
            lastTerm = hh;
        }
    }
    while (findex < flen) {
        Two_Sum(Q, fnow, Qnew, hh);
        fnow = f[++findex];
        Q = Qnew;
        if (hh != 0.0) {
            lastTerm = hh;
        }
    }
    if ((Q != 0.0) || (lastTerm == 0.0)) {
        lastTerm = Q;
    }
    return lastTerm;
}

HD RealType d_fast_expansion_sum_estimate
(
int      elen,
RealType *e,
int      flen,
RealType *f
)
{
    RealType Q;
    RealType est; 
    RealType Qnew;
    RealType hh;
    RealType bvirt;
    RealType avirt, bround, around;
    int eindex, findex;
    RealType enow, fnow;

    enow = e[0];
    fnow = f[0];
    eindex = findex = 0;
    if ((fnow > enow) == (fnow > -enow)) {
        Q = enow;
        enow = e[++eindex];
    } else {
        Q = fnow;
        fnow = f[++findex];
    }
    est = 0.0; 
    if ((eindex < elen) && (findex < flen)) {
        if ((fnow > enow) == (fnow > -enow)) {
            Fast_Two_Sum(enow, Q, Qnew, hh);
            enow = e[++eindex];
        } else {
            Fast_Two_Sum(fnow, Q, Qnew, hh);
            fnow = f[++findex];
        }
        Q = Qnew;
        est += hh; 
        while ((eindex < elen) && (findex < flen)) {
            if ((fnow > enow) == (fnow > -enow)) {
                Two_Sum(Q, enow, Qnew, hh);
                enow = e[++eindex];
            } else {
                Two_Sum(Q, fnow, Qnew, hh);
                fnow = f[++findex];
            }
            Q = Qnew;
            est += hh; 
        }
    }
    while (eindex < elen) {
        Two_Sum(Q, enow, Qnew, hh);
        enow = e[++eindex];
        Q = Qnew;
        est += hh; 
    }
    while (findex < flen) {
        Two_Sum(Q, fnow, Qnew, hh);
        fnow = f[++findex];
        Q = Qnew;
        est += hh; 
    }

    est += Q; 
    
    return est;
}

HD int d_squared_scale_expansion_zeroelim
(
const RealType* predConsts,
int             elen,
RealType        *e,
RealType        b,
RealType        *h
)
{
    RealType Q, sum, Q2, sum2;
    RealType hh;
    RealType product1, product2;
    RealType product0;
    int eindex, hindex;
    RealType enow;
    RealType bvirt;
    RealType avirt, bround, around;
    RealType c;
    RealType abig;
    RealType ahi, alo, bhi, blo;
    RealType err1, err2, err3;

    hindex = 0;

    Split(b, bhi, blo);
    Two_Product_Presplit(e[0], b, bhi, blo, Q, hh);
    Two_Product_Presplit(hh, b, bhi, blo, Q2, hh); 

    if (hh != 0) {
        h[hindex++] = hh; 
    }

    for (eindex = 1; eindex < elen; eindex++) {
        enow = e[eindex];
        Two_Product_Presplit(enow, b, bhi, blo, product1, product0);
        Two_Sum(Q, product0, sum, hh);

        Two_Product_Presplit(hh, b, bhi, blo, product2, product0); 
        Two_Sum(Q2, product0, sum2, hh); 
        if (hh != 0) {
            h[hindex++] = hh; 
        }

        Fast_Two_Sum(product2, sum2, Q2, hh); 
        if (hh != 0) {
            h[hindex++] = hh; 
        }

        Fast_Two_Sum(product1, sum, Q, hh);

        Two_Product_Presplit(hh, b, bhi, blo, product2, product0); 
        Two_Sum(Q2, product0, sum2, hh);
        if (hh != 0) {
            h[hindex++] = hh; 
        }

        Fast_Two_Sum(product2, sum2, Q2, hh); 
        if (hh != 0) {
            h[hindex++] = hh; 
        }
    }

    if (Q != 0) {
        Two_Product_Presplit(Q, b, bhi, blo, product2, product0); 
        Two_Sum(Q2, product0, sum2, hh);

        if (hh != 0) {
            h[hindex++] = hh; 
        }

        Fast_Two_Sum(product2, sum2, Q2, hh); 
        if (hh != 0) {
            h[hindex++] = hh; 
        }
    }

    if ((Q2 != 0) || (hindex == 0)) {
        h[hindex++] = Q2; 
    }

    return hindex;
}

HD void two_mult_sub
(
const RealType *predConsts, 
const RealType *pa, 
const RealType *pb, 
RealType       *ab
)
{
    RealType axby1, axby0, bxay1, bxay0; 

    RealType bvirt;
    RealType avirt, bround, around;
    RealType c;
    RealType abig;
    RealType ahi, alo, bhi, blo;
    RealType err1, err2, err3;
    RealType _i, _j;
    RealType _0;

    Two_Product(pa[0], pb[1], axby1, axby0);
    Two_Product(pb[0], pa[1], bxay1, bxay0);
    Two_Two_Diff(axby1, axby0, bxay1, bxay0, ab[3], ab[2], ab[1], ab[0]);
}

HD int mult_add
(
const RealType     *predConsts, 
RealType           *a,  
int                lena, 
RealType           fa,
RealType           *b, 
int                lenb, 
RealType           fb,
RealType           *c, 
int                lenc, 
RealType           fc, 
RealType           *tempa, 
RealType           *tempb, 
RealType           *tempab, 
RealType           *ret
) 
{
    int tempalen = d_scale_expansion_zeroelim(predConsts, lena, a, fa, tempa);
    int tempblen = d_scale_expansion_zeroelim(predConsts, lenb, b, fb, tempb);
    int tempablen = d_fast_expansion_sum_zeroelim(tempalen, tempa, tempblen, tempb, tempab); 
    tempalen = d_scale_expansion_zeroelim(predConsts, lenc, c, fc, tempa);
    return d_fast_expansion_sum_zeroelim(tempalen, tempa, tempablen, tempab, ret);
}

HD int calc_det
(
const RealType     *predConsts, 
RealType           *a,
int                alen,
RealType           *b,
int                blen, 
RealType           *c,
int                clen,
RealType           *d,
int                dlen, 
const RealType     *f,
RealType           *temp1a, 
RealType           *temp1b,
RealType           *temp2,
RealType           *temp8x,
RealType           *temp8y,
RealType           *temp8z,
RealType           *temp16, 
RealType           *ret24
)
{
    int temp1alen = d_fast_expansion_sum_zeroelim(alen, a, blen, b, temp1a);
    int temp1blen = d_fast_expansion_sum_zeroelim(clen, c, dlen, d, temp1b);
    for (int i = 0; i < temp1blen; i++) {
        temp1b[i] = -temp1b[i];
    }
    int temp2len = d_fast_expansion_sum_zeroelim(temp1alen, temp1a, temp1blen, temp1b, temp2);
    int xlen = d_squared_scale_expansion_zeroelim(predConsts, temp2len, temp2, f[0], temp8x);
    int ylen = d_squared_scale_expansion_zeroelim(predConsts, temp2len, temp2, f[1], temp8y);
    int len = d_fast_expansion_sum_zeroelim(xlen, temp8x, ylen, temp8y, temp16);
    int zlen = d_squared_scale_expansion_zeroelim(predConsts, temp2len, temp2, f[2], temp8z);

    return d_fast_expansion_sum_zeroelim(len, temp16, zlen, temp8z, ret24);
}

HD int calc_det_adapt
(
const RealType     *predConsts, 
RealType           *a,
int                alen,
const RealType     x,
const RealType     y,
const RealType     z,
RealType           *tempx,
RealType           *tempy,
RealType           *tempz,
RealType           *temp2, 
RealType           *ret3
)
{
    int xlen = d_squared_scale_expansion_zeroelim(predConsts, alen, a, x, tempx);
    int ylen = d_squared_scale_expansion_zeroelim(predConsts, alen, a, y, tempy);
    int zlen = d_squared_scale_expansion_zeroelim(predConsts, alen, a, z, tempz);
    int len = d_fast_expansion_sum_zeroelim(xlen, tempx, ylen, tempy, temp2);

    return d_fast_expansion_sum_zeroelim(len, temp2, zlen, tempz, ret3);
}

HD RealType insphereExact
(
const RealType* predConsts, 
RealType*       predData,
const RealType* pa,
const RealType* pb,
const RealType* pc,
const RealType* pd,
const RealType* pe
)
{
    // Index into global memory
    RealType* temp96    = predData; predData += Temp96Size;     //  abcd, bcde, cdea, deab, eabc;
    RealType* det384x   = predData; predData += Det384xSize;
    RealType* det384y   = predData; predData += Det384ySize;
    RealType* detxy     = predData; predData += DetxySize;  
    RealType* adet      = predData; predData += AdetSize;
    RealType* bdet      = predData; predData += BdetSize;
    RealType* abdet     = predData; predData += AbdetSize;
    RealType* cdedet    = predData; 
    RealType* det384z   = det384x; 
    RealType* cdet      = adet;
    RealType* ddet      = bdet;
    RealType* edet      = adet;
    RealType* cddet     = abdet; 
    RealType* temp48a   = det384x; 
    RealType* temp48b   = det384y; 

    RealType ab[4], bc[4], cd[4], de[4], ea[4];
    RealType ac[4], bd[4], ce[4], da[4], eb[4];
    RealType temp8a[8], temp8b[8], temp16[16];
    RealType abc[24], bcd[24], cde[24], dea[24], eab[24];
    RealType abd[24], bce[24], cda[24], deb[24], eac[24];
    int abclen, bcdlen, cdelen, dealen, eablen;
    int abdlen, bcelen, cdalen, deblen, eaclen;
    int alen, blen, clen, dlen, elen;
    int ablen, cdlen, cd_elen;

    // (pa[0] * pb[1]) # (pb[0] * pa[1]) => ab[0..3]
    two_mult_sub( predConsts, pa, pb, ab ); 
    two_mult_sub( predConsts, pb, pc, bc ); 
    two_mult_sub( predConsts, pc, pd, cd ); 
    two_mult_sub( predConsts, pd, pe, de ); 
    two_mult_sub( predConsts, pe, pa, ea ); 
    two_mult_sub( predConsts, pa, pc, ac ); 
    two_mult_sub( predConsts, pb, pd, bd ); 
    two_mult_sub( predConsts, pc, pe, ce ); 
    two_mult_sub( predConsts, pd, pa, da ); 
    two_mult_sub( predConsts, pe, pb, eb ); 

    // pa[2] # pb[2] # pc[2] => abc[24]
    abclen = mult_add( predConsts, bc, 4, pa[2], ac, 4, -pb[2], ab, 4, pc[2], temp8a, temp8b, temp16, abc ); 
    bcdlen = mult_add( predConsts, cd, 4, pb[2], bd, 4, -pc[2], bc, 4, pd[2], temp8a, temp8b, temp16, bcd ); 
    cdelen = mult_add( predConsts, de, 4, pc[2], ce, 4, -pd[2], cd, 4, pe[2], temp8a, temp8b, temp16, cde ); 
    dealen = mult_add( predConsts, ea, 4, pd[2], da, 4, -pe[2], de, 4, pa[2], temp8a, temp8b, temp16, dea ); 
    eablen = mult_add( predConsts, ab, 4, pe[2], eb, 4, -pa[2], ea, 4, pb[2], temp8a, temp8b, temp16, eab ); 
    abdlen = mult_add( predConsts, bd, 4, pa[2], da, 4, pb[2], ab, 4, pd[2], temp8a, temp8b, temp16, abd ); 
    bcelen = mult_add( predConsts, ce, 4, pb[2], eb, 4, pc[2], bc, 4, pe[2], temp8a, temp8b, temp16, bce ); 
    cdalen = mult_add( predConsts, da, 4, pc[2], ac, 4, pd[2], cd, 4, pa[2], temp8a, temp8b, temp16, cda ); 
    deblen = mult_add( predConsts, eb, 4, pd[2], bd, 4, pe[2], de, 4, pb[2], temp8a, temp8b, temp16, deb ); 
    eaclen = mult_add( predConsts, ac, 4, pe[2], ce, 4, pa[2], ea, 4, pc[2], temp8a, temp8b, temp16, eac ); 

    ///////////////////////////

    // => deab
    clen = calc_det( predConsts, eab, eablen, deb, deblen, abd, abdlen, dea, dealen, pc, 
        temp48a, temp48b, temp96, det384x, det384y, det384z, detxy, cdet ); 

    // => eabc
    dlen = calc_det( predConsts, abc, abclen, eac, eaclen, bce, bcelen, eab, eablen, pd, 
        temp48a, temp48b, temp96, det384x, det384y, det384z, detxy, ddet ); 

    cdlen     = d_fast_expansion_sum_zeroelim(clen, cdet, dlen, ddet, cddet);

    // => abcd
    elen = calc_det( predConsts, bcd, bcdlen, abd, abdlen, cda, cdalen, abc, abclen, pe, 
        temp48a, temp48b, temp96, det384x, det384y, det384z, detxy, edet ); 

    cd_elen    = d_fast_expansion_sum_zeroelim(cdlen, cddet, elen, edet, cdedet);

    // => bcde
    alen = calc_det( predConsts, cde, cdelen, bce, bcelen, deb, deblen, bcd, bcdlen, pa, 
        temp48a, temp48b, temp96, det384x, det384y, det384z, detxy, adet ); 

    // => cdea
    blen = calc_det( predConsts, dea, dealen, cda, cdalen, eac, eaclen, cde, cdelen, pb, 
        temp48a, temp48b, temp96, det384x, det384y, det384z, detxy, bdet ); 

    ablen     = d_fast_expansion_sum_zeroelim(alen, adet, blen, bdet, abdet);

    RealType ret = d_fast_expansion_sum_sign(ablen, abdet, cd_elen, cdedet);

    return ret; 
}

HD RealType insphereAdaptExact
(
const RealType*     predConsts, 
RealType*           predData,
const RealType*     pa,
const RealType*     pb,
const RealType*     pc,
const RealType*     pd,
const RealType*     pe,
const RealType      permanent
)
{
    RealType* tempData = predData; 

    // Index into global memory
    RealType* xdet      = tempData; tempData += 96;
    RealType* ydet      = tempData; tempData += 96;
    RealType* zdet      = tempData; tempData += 96;
    RealType* xydet     = tempData; tempData += 192;
    RealType* adet      = tempData; tempData += 288;
    RealType* bdet      = tempData; tempData += 288;
    RealType* abdet     = tempData; tempData += 576;
    RealType* cddet     = tempData; 
    RealType* cdet      = adet; 
    RealType* ddet      = bdet; 

    RealType aex, bex, cex, dex, aey, bey, cey, dey, aez, bez, cez, dez;
    RealType det, errbound;

    RealType aexbey1, bexaey1, bexcey1, cexbey1;
    RealType cexdey1, dexcey1, dexaey1, aexdey1;
    RealType aexcey1, cexaey1, bexdey1, dexbey1;
    RealType aexbey0, bexaey0, bexcey0, cexbey0;
    RealType cexdey0, dexcey0, dexaey0, aexdey0;
    RealType aexcey0, cexaey0, bexdey0, dexbey0;
    RealType ab[4], bc[4], cd[4], da[4], ac[4], bd[4];
    RealType ab3, bc3, cd3, da3, ac3, bd3;
    RealType abeps, bceps, cdeps, daeps, aceps, bdeps;
    RealType temp8a[8], temp8b[8], temp16[16], temp24[24];
    int temp24len;

    int alen, blen, clen, dlen;
    int ablen, cdlen;

    RealType aextail, bextail, cextail, dextail;
    RealType aeytail, beytail, ceytail, deytail;
    RealType aeztail, beztail, ceztail, deztail;

    RealType bvirt;
    RealType avirt, bround, around;
    RealType c;
    RealType abig;
    RealType ahi, alo, bhi, blo;
    RealType err1, err2, err3;
    RealType _i, _j;
    RealType _0;

    aex = pa[0] - pe[0];
    bex = pb[0] - pe[0];
    cex = pc[0] - pe[0];
    dex = pd[0] - pe[0];
    aey = pa[1] - pe[1];
    bey = pb[1] - pe[1];
    cey = pc[1] - pe[1];
    dey = pd[1] - pe[1];
    aez = pa[2] - pe[2];
    bez = pb[2] - pe[2];
    cez = pc[2] - pe[2];
    dez = pd[2] - pe[2];

    Two_Product(aex, bey, aexbey1, aexbey0);
    Two_Product(bex, aey, bexaey1, bexaey0);
    Two_Two_Diff(aexbey1, aexbey0, bexaey1, bexaey0, ab3, ab[2], ab[1], ab[0]);
    ab[3] = ab3;

    Two_Product(bex, cey, bexcey1, bexcey0);
    Two_Product(cex, bey, cexbey1, cexbey0);
    Two_Two_Diff(bexcey1, bexcey0, cexbey1, cexbey0, bc3, bc[2], bc[1], bc[0]);
    bc[3] = bc3;

    Two_Product(cex, dey, cexdey1, cexdey0);
    Two_Product(dex, cey, dexcey1, dexcey0);
    Two_Two_Diff(cexdey1, cexdey0, dexcey1, dexcey0, cd3, cd[2], cd[1], cd[0]);
    cd[3] = cd3;

    Two_Product(dex, aey, dexaey1, dexaey0);
    Two_Product(aex, dey, aexdey1, aexdey0);
    Two_Two_Diff(dexaey1, dexaey0, aexdey1, aexdey0, da3, da[2], da[1], da[0]);
    da[3] = da3;

    Two_Product(aex, cey, aexcey1, aexcey0);
    Two_Product(cex, aey, cexaey1, cexaey0);
    Two_Two_Diff(aexcey1, aexcey0, cexaey1, cexaey0, ac3, ac[2], ac[1], ac[0]);
    ac[3] = ac3;

    Two_Product(bex, dey, bexdey1, bexdey0);
    Two_Product(dex, bey, dexbey1, dexbey0);
    Two_Two_Diff(bexdey1, bexdey0, dexbey1, dexbey0, bd3, bd[2], bd[1], bd[0]);
    bd[3] = bd3;

    temp24len = mult_add( predConsts, cd, 4, -bez, bd, 4, cez, bc, 4, -dez, temp8a, temp8b, temp16, temp24 ); 
    alen      = calc_det_adapt( predConsts, temp24, temp24len, aex, aey, aez, xdet, ydet, zdet, xydet, adet ); 

    temp24len = mult_add( predConsts, da, 4, cez, ac, 4, dez, cd, 4, aez, temp8a, temp8b, temp16, temp24 ); 
    blen      = calc_det_adapt( predConsts, temp24, temp24len, bex, bey, bez, xdet, ydet, zdet, xydet, bdet ); 

    ablen = d_fast_expansion_sum_zeroelim(alen, adet, blen, bdet, abdet);

    temp24len = mult_add( predConsts, ab, 4, -dez, bd, 4, -aez, da, 4, -bez, temp8a, temp8b, temp16, temp24 ); 
    clen      = calc_det_adapt( predConsts, temp24, temp24len, cex, cey, cez, xdet, ydet, zdet, xydet, cdet ); 

    temp24len = mult_add( predConsts, bc, 4, aez, ac, 4, -bez, ab, 4, cez, temp8a, temp8b, temp16, temp24 ); 
    dlen      = calc_det_adapt( predConsts, temp24, temp24len, dex, dey, dez, xdet, ydet, zdet, xydet, ddet ); 

    cdlen = d_fast_expansion_sum_zeroelim(clen, cdet, dlen, ddet, cddet);
    det = d_fast_expansion_sum_estimate(ablen, abdet, cdlen, cddet);

    errbound = predConsts[ IsperrboundB ] * permanent;
    if ((det >= errbound) || (-det >= errbound)) {
        return det;
    }

    Two_Diff_Tail(pa[0], pe[0], aex, aextail);
    Two_Diff_Tail(pa[1], pe[1], aey, aeytail);
    Two_Diff_Tail(pa[2], pe[2], aez, aeztail);
    Two_Diff_Tail(pb[0], pe[0], bex, bextail);
    Two_Diff_Tail(pb[1], pe[1], bey, beytail);
    Two_Diff_Tail(pb[2], pe[2], bez, beztail);
    Two_Diff_Tail(pc[0], pe[0], cex, cextail);
    Two_Diff_Tail(pc[1], pe[1], cey, ceytail);
    Two_Diff_Tail(pc[2], pe[2], cez, ceztail);
    Two_Diff_Tail(pd[0], pe[0], dex, dextail);
    Two_Diff_Tail(pd[1], pe[1], dey, deytail);
    Two_Diff_Tail(pd[2], pe[2], dez, deztail);
    if ((aextail == 0.0) && (aeytail == 0.0) && (aeztail == 0.0)
        && (bextail == 0.0) && (beytail == 0.0) && (beztail == 0.0)
        && (cextail == 0.0) && (ceytail == 0.0) && (ceztail == 0.0)
        && (dextail == 0.0) && (deytail == 0.0) && (deztail == 0.0)) {
            return det;
    }

    errbound = predConsts[ IsperrboundC ] * permanent + predConsts[ Resulterrbound ] * Absolute(det);
    abeps = (aex * beytail + bey * aextail)
        - (aey * bextail + bex * aeytail);
    bceps = (bex * ceytail + cey * bextail)
        - (bey * cextail + cex * beytail);
    cdeps = (cex * deytail + dey * cextail)
        - (cey * dextail + dex * ceytail);
    daeps = (dex * aeytail + aey * dextail)
        - (dey * aextail + aex * deytail);
    aceps = (aex * ceytail + cey * aextail)
        - (aey * cextail + cex * aeytail);
    bdeps = (bex * deytail + dey * bextail)
        - (bey * dextail + dex * beytail);
    det += (((bex * bex + bey * bey + bez * bez)
        * ((cez * daeps + dez * aceps + aez * cdeps)
        + (ceztail * da3 + deztail * ac3 + aeztail * cd3))
        + (dex * dex + dey * dey + dez * dez)
        * ((aez * bceps - bez * aceps + cez * abeps)
        + (aeztail * bc3 - beztail * ac3 + ceztail * ab3)))
        - ((aex * aex + aey * aey + aez * aez)
        * ((bez * cdeps - cez * bdeps + dez * bceps)
        + (beztail * cd3 - ceztail * bd3 + deztail * bc3))
        + (cex * cex + cey * cey + cez * cez)
        * ((dez * abeps + aez * bdeps + bez * daeps)
        + (deztail * ab3 + aeztail * bd3 + beztail * da3))))
        + 2.0 * (((bex * bextail + bey * beytail + bez * beztail)
        * (cez * da3 + dez * ac3 + aez * cd3)
        + (dex * dextail + dey * deytail + dez * deztail)
        * (aez * bc3 - bez * ac3 + cez * ab3))
        - ((aex * aextail + aey * aeytail + aez * aeztail)
        * (bez * cd3 - cez * bd3 + dez * bc3)
        + (cex * cextail + cey * ceytail + cez * ceztail)
        * (dez * ab3 + aez * bd3 + bez * da3)));

    if ((det >= errbound) || (-det >= errbound)) {
        return det;
    }

    return insphereExact( predConsts, predData, pa, pb, pc, pd, pe ); 
}

template<class Regroup>
HD RealType insphereFastAdaptExact
(
const RealType* predConsts, 
RealType*       predData,
const RealType* pa,
const RealType* pb,
const RealType* pc,
const RealType* pd,
const RealType* pe,
Regroup         regroup
)
{
    RealType aex, bex, cex, dex;
    RealType aey, bey, cey, dey;
    RealType aez, bez, cez, dez;
    RealType aexbey, bexaey, bexcey, cexbey, cexdey, dexcey, dexaey, aexdey;
    RealType aexcey, cexaey, bexdey, dexbey;
    RealType alift, blift, clift, dlift;
    RealType ab, bc, cd, da, ac, bd;
    RealType abc, bcd, cda, dab;
    RealType aezplus, bezplus, cezplus, dezplus;
    RealType aexbeyplus, bexaeyplus, bexceyplus, cexbeyplus;
    RealType cexdeyplus, dexceyplus, dexaeyplus, aexdeyplus;
    RealType aexceyplus, cexaeyplus, bexdeyplus, dexbeyplus;
    RealType det;
    RealType permanent, errbound;

    aex = pa[0] - pe[0];
    bex = pb[0] - pe[0];
    cex = pc[0] - pe[0];
    dex = pd[0] - pe[0];
    aey = pa[1] - pe[1];
    bey = pb[1] - pe[1];
    cey = pc[1] - pe[1];
    dey = pd[1] - pe[1];
    aez = pa[2] - pe[2];
    bez = pb[2] - pe[2];
    cez = pc[2] - pe[2];
    dez = pd[2] - pe[2];

    aexbey  = aex * bey;
    bexaey  = bex * aey;
    ab      = aexbey - bexaey;
    bexcey  = bex * cey;
    cexbey  = cex * bey;
    bc      = bexcey - cexbey;
    cexdey  = cex * dey;
    dexcey  = dex * cey;
    cd      = cexdey - dexcey;
    dexaey  = dex * aey;
    aexdey  = aex * dey;
    da      = dexaey - aexdey;

    aexcey  = aex * cey;
    cexaey  = cex * aey;
    ac      = aexcey - cexaey;
    bexdey  = bex * dey;
    dexbey  = dex * bey;
    bd      = bexdey - dexbey;

    abc = aez * bc - bez * ac + cez * ab;
    bcd = bez * cd - cez * bd + dez * bc;
    cda = cez * da + dez * ac + aez * cd;
    dab = dez * ab + aez * bd + bez * da;

    alift = aex * aex + aey * aey + aez * aez;
    blift = bex * bex + bey * bey + bez * bez;
    clift = cex * cex + cey * cey + cez * cez;
    dlift = dex * dex + dey * dey + dez * dez;

    det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd);

    aezplus = Absolute(aez);
    bezplus = Absolute(bez);
    cezplus = Absolute(cez);
    dezplus = Absolute(dez);
    aexbeyplus = Absolute(aexbey);
    bexaeyplus = Absolute(bexaey);
    bexceyplus = Absolute(bexcey);
    cexbeyplus = Absolute(cexbey);
    cexdeyplus = Absolute(cexdey);
    dexceyplus = Absolute(dexcey);
    dexaeyplus = Absolute(dexaey);
    aexdeyplus = Absolute(aexdey);
    aexceyplus = Absolute(aexcey);
    cexaeyplus = Absolute(cexaey);
    bexdeyplus = Absolute(bexdey);
    dexbeyplus = Absolute(dexbey);
    permanent = ((cexdeyplus + dexceyplus) * bezplus
        + (dexbeyplus + bexdeyplus) * cezplus
        + (bexceyplus + cexbeyplus) * dezplus)
        * alift
        + ((dexaeyplus + aexdeyplus) * cezplus
        + (aexceyplus + cexaeyplus) * dezplus
        + (cexdeyplus + dexceyplus) * aezplus)
        * blift
        + ((aexbeyplus + bexaeyplus) * dezplus
        + (bexdeyplus + dexbeyplus) * aezplus
        + (dexaeyplus + aexdeyplus) * bezplus)
        * clift
        + ((bexceyplus + cexbeyplus) * aezplus
        + (cexaeyplus + aexceyplus) * bezplus
        + (aexbeyplus + bexaeyplus) * cezplus)
        * dlift;

    errbound = predConsts[ IsperrboundA ] * permanent;

    if ((det > errbound) || (-det > errbound))
        return det;

    regroup( 1u );

    return insphereAdaptExact( predConsts, predData, pa, pb, pc, pd, pe, permanent );   // Needs exact predicate
}

inline void initPredicate( RealType* predConsts )
{
    RealType half;
    RealType epsilon, splitter; 
    RealType check, lastcheck;
    int every_other;

    every_other = 1;
    half        = 0.5;
    epsilon     = 1.0;
    splitter    = 1.0;
    check       = 1.0;

    /* Repeatedly divide `epsilon' by two until it is too small to add to    */
    /*   one without causing roundoff.  (Also check if the sum is equal to   */
    /*   the previous sum, for machines that round up instead of using exact */
    /*   rounding.  Not that this library will work on such machines anyway. */
    do
    {
        lastcheck   = check;
        epsilon     *= half;

        if (every_other)
        {
            splitter *= 2.0;
        }

        every_other = !every_other;
        check       = 1.0 + epsilon;
    } while ((check != 1.0) && (check != lastcheck));

    /* Error bounds for orientation and incircle tests. */
    predConsts[ Epsilon ]           = epsilon; 
    predConsts[ Splitter ]          = splitter + 1.0;
    predConsts[ Resulterrbound ]    = (3.0 + 8.0 * epsilon) * epsilon;
    predConsts[ CcwerrboundA ]      = (3.0 + 16.0 * epsilon) * epsilon;
    predConsts[ CcwerrboundB ]      = (2.0 + 12.0 * epsilon) * epsilon;
    predConsts[ CcwerrboundC ]      = (9.0 + 64.0 * epsilon) * epsilon * epsilon;
    predConsts[ O3derrboundA ]      = (7.0 + 56.0 * epsilon) * epsilon;
    predConsts[ O3derrboundB ]      = (3.0 + 28.0 * epsilon) * epsilon;
    predConsts[ O3derrboundC ]      = (26.0 + 288.0 * epsilon) * epsilon * epsilon;
    predConsts[ IccerrboundA ]      = (10.0 + 96.0 * epsilon) * epsilon;
    predConsts[ IccerrboundB ]      = (4.0 + 48.0 * epsilon) * epsilon;
    predConsts[ IccerrboundC ]      = (44.0 + 576.0 * epsilon) * epsilon * epsilon;
    predConsts[ IsperrboundA ]      = (16.0 + 224.0 * epsilon) * epsilon;
    predConsts[ IsperrboundB ]      = (5.0 + 72.0 * epsilon) * epsilon;
    predConsts[ IsperrboundC ]      = (71.0 + 1408.0 * epsilon) * epsilon * epsilon;
    predConsts[ O3derrboundAlifted ]= (11.0 + 112.0 * epsilon) * epsilon;
        //(10.0 + 112.0 * epsilon) * epsilon;
    predConsts[ O2derrboundAlifted ]= (6.0 + 48.0 * epsilon) * epsilon;
    predConsts[ O1derrboundAlifted ]= (3.0 + 16.0 * epsilon) * epsilon;

    return;
}

#undef Absolute
#undef MUL
#undef Fast_Two_Sum_Tail
#undef Fast_Two_Sum
#undef Two_Sum_Tail
#undef Two_Sum
#undef Two_Diff_Tail
#undef Two_Diff
#undef Split
#undef Two_Product_Tail
#undef Two_Product
#undef Two_Product_Presplit
#undef Two_One_Diff
#undef Two_Two_Diff
#undef Two_One_Product
