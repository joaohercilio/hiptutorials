#ifndef MRLBM_MOMENTS_HPP_
#define MRLBM_MOMENTS_HPP_

#include "core/Domain.hpp"

__device__ __forceinline__
void reconstructPops(dfloat *pop, dfloat drho,
                     dfloat ux_t30, dfloat uy_t30, dfloat uz_t30,
                     dfloat m_xx_t45, dfloat m_xy_t90, dfloat m_xz_t90,
                     dfloat m_yy_t45, dfloat m_yz_t90, dfloat m_zz_t45)
{
    const dfloat rho   = RHO_0 + drho;
    const dfloat pics2 = -cs2 * (m_xx_t45 + m_yy_t45 + m_zz_t45);

    #define RECON(w, br) ((w) * drho + rho * (w) * (br))

    pop[ 0] = RECON(W0, pics2);
    pop[ 1] = RECON(W1, pics2 + ux_t30 + m_xx_t45);
    pop[ 2] = RECON(W1, pics2 - ux_t30 + m_xx_t45);
    pop[ 3] = RECON(W1, pics2 + uy_t30 + m_yy_t45);
    pop[ 4] = RECON(W1, pics2 - uy_t30 + m_yy_t45);
    pop[ 5] = RECON(W1, pics2 + uz_t30 + m_zz_t45);
    pop[ 6] = RECON(W1, pics2 - uz_t30 + m_zz_t45);
    pop[ 7] = RECON(W2, pics2 + ux_t30 + uy_t30 + m_xx_t45 + m_yy_t45 + m_xy_t90);
    pop[ 8] = RECON(W2, pics2 - ux_t30 - uy_t30 + m_xx_t45 + m_yy_t45 + m_xy_t90);
    pop[ 9] = RECON(W2, pics2 + ux_t30 + uz_t30 + m_xx_t45 + m_zz_t45 + m_xz_t90);
    pop[10] = RECON(W2, pics2 - ux_t30 - uz_t30 + m_xx_t45 + m_zz_t45 + m_xz_t90);
    pop[11] = RECON(W2, pics2 + uy_t30 + uz_t30 + m_yy_t45 + m_zz_t45 + m_yz_t90);
    pop[12] = RECON(W2, pics2 - uy_t30 - uz_t30 + m_yy_t45 + m_zz_t45 + m_yz_t90);
    pop[13] = RECON(W2, pics2 + ux_t30 - uy_t30 + m_xx_t45 + m_yy_t45 - m_xy_t90);
    pop[14] = RECON(W2, pics2 - ux_t30 + uy_t30 + m_xx_t45 + m_yy_t45 - m_xy_t90);
    pop[15] = RECON(W2, pics2 + ux_t30 - uz_t30 + m_xx_t45 + m_zz_t45 - m_xz_t90);
    pop[16] = RECON(W2, pics2 - ux_t30 + uz_t30 + m_xx_t45 + m_zz_t45 - m_xz_t90);
    pop[17] = RECON(W2, pics2 + uy_t30 - uz_t30 + m_yy_t45 + m_zz_t45 - m_yz_t90);
    pop[18] = RECON(W2, pics2 - uy_t30 + uz_t30 + m_yy_t45 + m_zz_t45 - m_yz_t90);
}


/**
   * @brief Pushes the populations that leave the block into the face buffers
   *
   * @param ghost the face buffers to write into
   * @param pop the Q post-collision populations of this node
   * @param tx,ty,tz thread number in x, y, z direction
   * @param bx,by,bz block number in x, y, z direction
   */

__device__ __forceinline__
void computeMoments(const dfloat *pop, dfloat &drho,
                    dfloat &ux_t30, dfloat &uy_t30, dfloat &uz_t30,
                    dfloat &m_xx_t45, dfloat &m_xy_t90, dfloat &m_xz_t90,
                    dfloat &m_yy_t45, dfloat &m_yz_t90, dfloat &m_zz_t45)
{
    drho = pop[0] + pop[1] + pop[2] + pop[3] + pop[4] + pop[5] + pop[6]
         + pop[7] + pop[8] + pop[9] + pop[10] + pop[11] + pop[12]
         + pop[13] + pop[14] + pop[15] + pop[16] + pop[17] + pop[18];

    const dfloat invRho = dfloat(1) / (RHO_0 + drho);

    ux_t30 = as2 * invRho * (pop[1] - pop[2] + pop[7] - pop[8]
                           + pop[9] - pop[10] + pop[13] - pop[14]
                           + pop[15] - pop[16]);
    uy_t30 = as2 * invRho * (pop[3] - pop[4] + pop[7] - pop[8]
                           + pop[11] - pop[12] - pop[13] + pop[14]
                           + pop[17] - pop[18]);
    uz_t30 = as2 * invRho * (pop[5] - pop[6] + pop[9] - pop[10]
                           + pop[11] - pop[12] - pop[15] + pop[16]
                           - pop[17] + pop[18]);

    const dfloat Sxx = pop[1] + pop[2] + pop[7] + pop[8] + pop[9] + pop[10]
                     + pop[13] + pop[14] + pop[15] + pop[16];
    const dfloat Syy = pop[3] + pop[4] + pop[7] + pop[8] + pop[11] + pop[12]
                     + pop[13] + pop[14] + pop[17] + pop[18];
    const dfloat Szz = pop[5] + pop[6] + pop[9] + pop[10] + pop[11] + pop[12]
                     + pop[15] + pop[16] + pop[17] + pop[18];

    m_xx_t45 = SCALE_MAA * invRho * (Sxx - cs2 * drho);
    m_yy_t45 = SCALE_MAA * invRho * (Syy - cs2 * drho);
    m_zz_t45 = SCALE_MAA * invRho * (Szz - cs2 * drho);

    m_xy_t90 = SCALE_MAB * invRho * (pop[7] + pop[8] - pop[13] - pop[14]);
    m_xz_t90 = SCALE_MAB * invRho * (pop[9] + pop[10] - pop[15] - pop[16]);
    m_yz_t90 = SCALE_MAB * invRho * (pop[11] + pop[12] - pop[17] - pop[18]);
}

#endif
