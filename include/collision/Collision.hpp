#ifndef MRLBM_COLLISION_HPP_
#define MRLBM_COLLISION_HPP_

#include "memory/Fields.hpp"

__device__ __forceinline__
void collide(dfloat drho, dfloat &ux_t30, dfloat &uy_t30, dfloat &uz_t30,
             dfloat &m_xx_t45, dfloat &m_xy_t90, dfloat &m_xz_t90,
             dfloat &m_yy_t45, dfloat &m_yz_t90, dfloat &m_zz_t45,
             const Force &force)
{
    const dfloat t_omega     = dfloat(1) - OMEGA;
    const dfloat omega_d2    = OMEGA * dfloat(0.5);
    const dfloat tt_omega    = dfloat(1) - OMEGA * dfloat(0.5);

    const dfloat invRho = dfloat(1) / (RHO_0 + drho);

    const dfloat ubx_t30 = ux_t30 + dfloat(0.5) * invRho * force.x_t30;
    const dfloat uby_t30 = uy_t30 + dfloat(0.5) * invRho * force.y_t30;
    const dfloat ubz_t30 = uz_t30 + dfloat(0.5) * invRho * force.z_t30;

    ux_t30 += invRho * force.x_t30;
    uy_t30 += invRho * force.y_t30;
    uz_t30 += invRho * force.z_t30;

    m_xx_t45 = t_omega * m_xx_t45 + omega_d2 * ubx_t30 * ubx_t30
             + tt_omega * invRho * force.x_t30 * ubx_t30;
    m_yy_t45 = t_omega * m_yy_t45 + omega_d2 * uby_t30 * uby_t30
             + tt_omega * invRho * force.y_t30 * uby_t30;
    m_zz_t45 = t_omega * m_zz_t45 + omega_d2 * ubz_t30 * ubz_t30
             + tt_omega * invRho * force.z_t30 * ubz_t30;
    m_xy_t90 = t_omega * m_xy_t90 + OMEGA * ubx_t30 * uby_t30
             + tt_omega * invRho * (force.x_t30 * uby_t30 + force.y_t30 * ubx_t30);
    m_xz_t90 = t_omega * m_xz_t90 + OMEGA * ubx_t30 * ubz_t30
             + tt_omega * invRho * (force.x_t30 * ubz_t30 + force.z_t30 * ubx_t30);
    m_yz_t90 = t_omega * m_yz_t90 + OMEGA * uby_t30 * ubz_t30
             + tt_omega * invRho * (force.y_t30 * ubz_t30 + force.z_t30 * uby_t30);
}

#endif
