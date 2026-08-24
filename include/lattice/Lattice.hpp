#ifndef MRLBM_LATTICE_HPP_
#define MRLBM_LATTICE_HPP_

#include "core/Precision.hpp"

// ---------------------------------------------------------------------------
//  D3Q19
// ---------------------------------------------------------------------------
//   i:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18
//  cx:   0  1 -1  0  0  0  0  1 -1  1 -1  0  0  1 -1  1 -1  0  0
//  cy:   0  0  0  1 -1  0  0  1 -1  0  0  1 -1 -1  1  0  0  1 -1
//  cz:   0  0  0  0  0  1 -1  0  0  1 -1  1 -1  0  0 -1  1 -1  1

constexpr int Q  = 19;

constexpr int QF = 5; // Number of populations that crosses a face

constexpr dfloat W0 = 1.0 / 3.0;

constexpr dfloat W1 = 1.0 / 18.0;

constexpr dfloat W2 = 1.0 / 36.0;

constexpr dfloat as2 = 3.0;

constexpr dfloat cs2 = 1.0 / 3.0;

constexpr int M_RHO_INDEX = 0;

constexpr int M_UX_INDEX  = 1;

constexpr int M_UY_INDEX  = 2;

constexpr int M_UZ_INDEX  = 3;

constexpr int M_MXX_INDEX = 4;

constexpr int M_MXY_INDEX = 5;

constexpr int M_MXZ_INDEX = 6;

constexpr int M_MYZ_INDEX = 8;

constexpr int M_MYY_INDEX = 7;

constexpr int M_MZZ_INDEX = 9;

constexpr int NUM_MOMENTS = 10;

constexpr dfloat RHO_0     = 1.0;

constexpr dfloat SCALE_U   = as2;

constexpr dfloat SCALE_MAA = as2 * as2 / 2.0;

constexpr dfloat SCALE_MAB = as2 * as2;

/**
   * @brief The six global face buffers, indexed by idxPopX/Y/Z
   *
   * Suffix _m is the negative direction, _p the positive.
   */
__host__ __device__ __forceinline__
int velocity(int i, int d)
{
    constexpr int C[Q][3] = {
        { 0,  0,  0},
        { 1,  0,  0}, {-1,  0,  0}, { 0,  1,  0}, { 0, -1,  0}, { 0,  0,  1}, { 0,  0, -1},
        { 1,  1,  0}, {-1, -1,  0}, { 1,  0,  1}, {-1,  0, -1}, { 0,  1,  1}, { 0, -1, -1},
        { 1, -1,  0}, {-1,  1,  0}, { 1,  0, -1}, {-1,  0,  1}, { 0,  1, -1}, { 0, -1,  1}
    };

    return C[i][d];
}

/**
   * @brief Reconstructs the 19 populations from the moments, Eq. (10)
   *
   * Produces shifted populations, i.e. f_i - w_i.
   *
   * The RECON macro mirrors the equilibrium formula, where br is the
   * bracketed term:
   *
   *     f_i^eq  =  w_i · rho · [ 1 + 3(c_i u) + 4.5(c_i u)² − 1.5u² ]
   *                           |-------------- br----------------|
   *
   * @param pop output, Q populations
   * @param drho density fluctuation, rho - RHO_0
   * @param ux_t30,uy_t30,uz_t30 velocity, pre-scaled by SCALE_U
   * @param m_xx_t45,m_yy_t45,m_zz_t45 diagonal moments, pre-scaled by SCALE_MAA
   * @param m_xy_t90,m_xz_t90,m_yz_t90 off-diagonal moments, pre-scaled by SCALE_MAB
 */
__host__ __device__ __forceinline__
int facePop(int axis, int sign, int slot)
{
    constexpr int T[3][2][QF] = {
        {{ 2,  8, 10, 14, 16}, { 1,  7,  9, 13, 15}},
        {{ 4,  8, 12, 13, 18}, { 3,  7, 11, 14, 17}},
        {{ 6, 10, 12, 15, 17}, { 5,  9, 11, 16, 18}}
    };

    return T[axis][sign > 0 ? 1 : 0][slot];
}

#endif
