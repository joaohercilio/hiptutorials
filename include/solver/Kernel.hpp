#ifndef MRLBM_KERNEL_HPP_
#define MRLBM_KERNEL_HPP_

#include "boundary/Boundary.hpp"
#include "collision/Collision.hpp"
#include "moments/Moments.hpp"
#include "streaming/Streaming.hpp"

__device__ __forceinline__
void writeEquilibriumMoments(Fields f, int tx, int ty, int tz, int bx, int by, int bz,
                             dfloat drho, dfloat ux, dfloat uy, dfloat uz)
{
    f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)] = drho;
    f.mom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)] = SCALE_U * ux;
    f.mom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)] = SCALE_U * uy;
    f.mom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)] = SCALE_U * uz;
    f.mom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)] = SCALE_MAA * ux * ux;
    f.mom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)] = SCALE_MAB * ux * uy;
    f.mom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)] = SCALE_MAB * ux * uz;
    f.mom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)] = SCALE_MAA * uy * uy;
    f.mom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)] = SCALE_MAB * uy * uz;
    f.mom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)] = SCALE_MAA * uz * uz;
}

__global__ __launch_bounds__(BLOCK_NODES)
void initField(Fields f, const float *field)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    const int x = bx * BLOCK_SIZE_X + tx;
    const int y = by * BLOCK_SIZE_Y + ty;
    const int z = bz * BLOCK_SIZE_Z + tz;

    const size_t node = 4 * ((static_cast<size_t>(z) * NY + y) * NX + x);

    writeEquilibriumMoments(f, tx, ty, tz, bx, by, bz,
                            field[node + 0] - RHO_0, field[node + 1],
                            field[node + 2], field[node + 3]);
}

__global__ __launch_bounds__(BLOCK_NODES)
void initMoments(Fields f, dfloat ux, dfloat uy, dfloat uz)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    writeEquilibriumMoments(f, tx, ty, tz, bx, by, bz, 0.0, ux, uy, uz);
}

__global__ __launch_bounds__(BLOCK_NODES)
void initGhost(Fields f, GhostBuffers ghost)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    if (f.blockIsSolid[idxBlock(bx, by, bz)]) return;
    if (f.region[idxScalarBlock(tx, ty, tz, bx, by, bz)] != REGION_FLUID) return;

    dfloat pop[Q];
    reconstructPops(pop,
        f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)],
        f.mom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)]);

    ghostSave(ghost, pop, tx, ty, tz, bx, by, bz);
}

__global__ __launch_bounds__(BLOCK_NODES, 2)
void lbmStep(Fields f, GhostBuffers gRead, GhostBuffers gWrite, Force force)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x, by = blockIdx.y, bz = blockIdx.z;

    if (f.blockIsSolid[idxBlock(bx, by, bz)]) return;

    __shared__ dfloat s_pop[SHARED_POP_COUNT];

    dfloat drho     = f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)];
    dfloat ux_t30   = f.mom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)];
    dfloat uy_t30   = f.mom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)];
    dfloat uz_t30   = f.mom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)];
    dfloat m_xx_t45 = f.mom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)];
    dfloat m_xy_t90 = f.mom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)];
    dfloat m_xz_t90 = f.mom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)];
    dfloat m_yy_t45 = f.mom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)];
    dfloat m_yz_t90 = f.mom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)];
    dfloat m_zz_t45 = f.mom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)];

    dfloat pop[Q];
    reconstructPops(pop, drho, ux_t30, uy_t30, uz_t30,
                    m_xx_t45, m_xy_t90, m_xz_t90, m_yy_t45, m_yz_t90, m_zz_t45);

    #pragma unroll
        for (int i = 1; i < Q; ++i)
            s_pop[idxPopBlock(tx, ty, tz, i - 1)] = pop[i];

    __syncthreads();

    streaming(pop, s_pop, tx, ty, tz);
    ghostLoad(gRead, pop, tx, ty, tz, bx, by, bz);

    // A block flagged all-bulk has every node fluid with fluid neighbours, so
    // neither per-node byte load nor the boundary path can change anything.
    if (!f.blockIsBulk[idxBlock(bx, by, bz)]) {
        const size_t node = idxScalarBlock(tx, ty, tz, bx, by, bz);

        if (f.region[node] != REGION_FLUID) return;

        if (!f.bulk[node])
            applyBoundary(pop, s_pop, f, drho, tx, ty, tz, bx, by, bz);
    }

    computeMoments(pop, drho,
        ux_t30, uy_t30, uz_t30,
        m_xx_t45, m_xy_t90, m_xz_t90,
        m_yy_t45, m_yz_t90, m_zz_t45);

    collide(drho, ux_t30, uy_t30, uz_t30,
        m_xx_t45, m_xy_t90, m_xz_t90,
        m_yy_t45, m_yz_t90, m_zz_t45,
        force);

    f.mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)] = drho;
    f.mom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)] = ux_t30;
    f.mom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)] = uy_t30;
    f.mom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)] = uz_t30;
    f.mom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)] = m_xx_t45;
    f.mom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)] = m_xy_t90;
    f.mom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)] = m_xz_t90;
    f.mom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)] = m_yy_t45;
    f.mom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)] = m_yz_t90;
    f.mom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)] = m_zz_t45;

    if (tx == 0 || tx == BLOCK_SIZE_X - 1 ||
        ty == 0 || ty == BLOCK_SIZE_Y - 1 ||
        tz == 0 || tz == BLOCK_SIZE_Z - 1) {
        reconstructPops(pop, drho,
            ux_t30, uy_t30, uz_t30,
            m_xx_t45, m_xy_t90, m_xz_t90,
            m_yy_t45, m_yz_t90, m_zz_t45);

        ghostSave(gWrite, pop, tx, ty, tz, bx, by, bz);
    }

}

#endif
