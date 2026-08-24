#ifndef MRLBM_GHOST_HPP_
#define MRLBM_GHOST_HPP_

#include "core/Domain.hpp"

struct GhostBuffers
{
    dfloat *X_m = nullptr, *X_p = nullptr;   // west  (cx=-1) / east  (cx=+1)
    dfloat *Y_m = nullptr, *Y_p = nullptr;   // south (cy=-1) / north (cy=+1)
    dfloat *Z_m = nullptr, *Z_p = nullptr;   // back  (cz=-1) / front (cz=+1)
};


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

#endif
