#ifndef MRLBM_BOUNDARY_HPP_
#define MRLBM_BOUNDARY_HPP_

#include "memory/Fields.hpp"
#include "memory/Index.hpp"

__device__ __forceinline__
void applyBoundary(dfloat *pop, const dfloat *s_pop, const Fields &f, dfloat drho,
                   int tx, int ty, int tz, int bx, int by, int bz)
{
    constexpr dfloat W[Q] = {
        W0,
        W1, W1, W1, W1, W1, W1,
        W2, W2, W2, W2, W2, W2, W2, W2, W2, W2, W2, W2
    };

    const int gx = bx * BLOCK_SIZE_X + tx;
    const int gy = by * BLOCK_SIZE_Y + ty;
    const int gz = bz * BLOCK_SIZE_Z + tz;

    const dfloat rho = RHO_0 + drho;

    #pragma unroll
    for (int i = 1; i < Q; ++i) {
        const int sx = (gx - velocity(i, 0) + NX) % NX;
        const int sy = (gy - velocity(i, 1) + NY) % NY;
        const int sz = (gz - velocity(i, 2) + NZ) % NZ;

        const size_t src = idxScalarGlobal(sx, sy, sz);

        const int wall = f.region[src];
        if (wall == REGION_FLUID) continue;

        const int opposite = (i & 1) ? i + 1 : i - 1;

        const dfloat cu_t30 = velocity(i, 0) * REGION_VELOCITY[3 * wall + 0]
                            + velocity(i, 1) * REGION_VELOCITY[3 * wall + 1]
                            + velocity(i, 2) * REGION_VELOCITY[3 * wall + 2];

        pop[i] = s_pop[idxPopBlock(tx, ty, tz, opposite - 1)] + dfloat(2) * W[i] * rho * cu_t30;
    }
}

#endif
