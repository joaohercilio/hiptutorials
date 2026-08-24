#ifndef MRLBM_DIAGNOSTICS_HPP_
#define MRLBM_DIAGNOSTICS_HPP_

#include "memory/Index.hpp"

#include <vector>

struct Totals
{
    double mass = 0.0;
    double px = 0.0, py = 0.0, pz = 0.0;
};

Totals totals(const std::vector<dfloat> &mom)
{
    Totals t;

    for (int bz = 0; bz < NUM_BLOCK_Z; ++bz)
        for (int by = 0; by < NUM_BLOCK_Y; ++by)
            for (int bx = 0; bx < NUM_BLOCK_X; ++bx)
                for (int tz = 0; tz < BLOCK_SIZE_Z; ++tz)
                    for (int ty = 0; ty < BLOCK_SIZE_Y; ++ty)
                        for (int tx = 0; tx < BLOCK_SIZE_X; ++tx) {
                            const double drho = mom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)];
                            const double rho = RHO_0 + drho;

                            t.mass += drho;
                            t.px += rho * mom[idxMom(tx, ty, tz, M_UX_INDEX, bx, by, bz)] / SCALE_U;
                            t.py += rho * mom[idxMom(tx, ty, tz, M_UY_INDEX, bx, by, bz)] / SCALE_U;
                            t.pz += rho * mom[idxMom(tx, ty, tz, M_UZ_INDEX, bx, by, bz)] / SCALE_U;
                        }

    return t;
}

#endif
