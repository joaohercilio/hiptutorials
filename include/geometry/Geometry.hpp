#ifndef MRLBM_GEOMETRY_HPP_
#define MRLBM_GEOMETRY_HPP_

#include "memory/Index.hpp"
#include <cstdint>

void initBlockIsSolid(const uint8_t *region, uint8_t *blockIsSolid)
{
    for (int bz = 0; bz < NUM_BLOCK_Z; ++bz) {
        for (int by = 0; by < NUM_BLOCK_Y; ++by) {
            for (int bx = 0; bx < NUM_BLOCK_X; ++bx) {
                bool solid = true;

                for (int tz = 0; tz < BLOCK_SIZE_Z && solid; ++tz)
                    for (int ty = 0; ty < BLOCK_SIZE_Y && solid; ++ty)
                        for (int tx = 0; tx < BLOCK_SIZE_X && solid; ++tx)
                            solid = region[idxScalarBlock(tx, ty, tz, bx, by, bz)] != REGION_FLUID;

                blockIsSolid[idxBlock(bx, by, bz)] = solid ? 1 : 0;
            }
        }
    }
}

void initBlockIsBulk(const uint8_t *bulk, uint8_t *blockIsBulk)
{
    for (int bz = 0; bz < NUM_BLOCK_Z; ++bz)
        for (int by = 0; by < NUM_BLOCK_Y; ++by)
            for (int bx = 0; bx < NUM_BLOCK_X; ++bx) {
                bool all = true;
                for (int tz = 0; tz < BLOCK_SIZE_Z && all; ++tz)
                    for (int ty = 0; ty < BLOCK_SIZE_Y && all; ++ty)
                        for (int tx = 0; tx < BLOCK_SIZE_X && all; ++tx)
                            all = bulk[idxScalarBlock(tx, ty, tz, bx, by, bz)] != 0;
                blockIsBulk[idxBlock(bx, by, bz)] = all ? 1 : 0;
            }
}

void initBulk(const uint8_t *region, uint8_t *bulk)
{
    for (int z = 0; z < NZ; ++z) {
        for (int y = 0; y < NY; ++y) {
            for (int x = 0; x < NX; ++x) {
                const size_t node = idxScalarGlobal(x, y, z);

                bool isBulk = region[node] == REGION_FLUID;

                for (int i = 1; i < Q && isBulk; ++i) {
                    const int sx = (x - velocity(i, 0) + NX) % NX;
                    const int sy = (y - velocity(i, 1) + NY) % NY;
                    const int sz = (z - velocity(i, 2) + NZ) % NZ;

                    isBulk = region[idxScalarGlobal(sx, sy, sz)] == REGION_FLUID;
                }

                bulk[node] = isBulk ? 1 : 0;
            }
        }
    }
}

#endif
