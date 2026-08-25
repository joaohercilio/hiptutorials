#ifndef MRLBM_STREAMING_HPP_
#define MRLBM_STREAMING_HPP_

#include "memory/Ghost.hpp"
#include "memory/Index.hpp"

/**
   * @brief Pushes the populations that leave the block into the face buffers
   *
   * @param ghost the face buffers to write into
   * @param pop the Q post-collision populations of this node
   * @param tx,ty,tz thread number in x, y, z direction
   * @param bx,by,bz block number in x, y, z direction
   */
__device__ __forceinline__
void ghostSave(const GhostBuffers &ghost, const dfloat *pop, int tx, int ty, int tz, int bx, int by, int bz)
{
    // The branch is hoisted out of the slot loop so the QF stores of one face
    // issue together. Each arm keeps its sign fixed, which is what lets facePop
    // fold at compile time and keeps pop[] in registers.
    if (tx == 0) {
        #pragma unroll
        for (int slot = 0; slot < QF; ++slot)
            ghost.X_m[idxPopX(ty, tz, slot, bx, by, bz)] = pop[facePop(0, -1, slot)];
    } else if (tx == BLOCK_SIZE_X - 1) {
        #pragma unroll
        for (int slot = 0; slot < QF; ++slot)
            ghost.X_p[idxPopX(ty, tz, slot, bx, by, bz)] = pop[facePop(0, +1, slot)];
    }

    if (ty == 0) {
        #pragma unroll
        for (int slot = 0; slot < QF; ++slot)
            ghost.Y_m[idxPopY(tx, tz, slot, bx, by, bz)] = pop[facePop(1, -1, slot)];
    } else if (ty == BLOCK_SIZE_Y - 1) {
        #pragma unroll
        for (int slot = 0; slot < QF; ++slot)
            ghost.Y_p[idxPopY(tx, tz, slot, bx, by, bz)] = pop[facePop(1, +1, slot)];
    }

    if (tz == 0) {
        #pragma unroll
        for (int slot = 0; slot < QF; ++slot)
            ghost.Z_m[idxPopZ(tx, ty, slot, bx, by, bz)] = pop[facePop(2, -1, slot)];
    } else if (tz == BLOCK_SIZE_Z - 1) {
        #pragma unroll
        for (int slot = 0; slot < QF; ++slot)
            ghost.Z_p[idxPopZ(tx, ty, slot, bx, by, bz)] = pop[facePop(2, +1, slot)];
    }
}

/**
 * @brief Streams the populations of the block through shared memory
 *
 * @param pop out, populations 1 .. Q-1 of this node
 * @param s_pop block-local buffer, already filled and synchronised by the caller
 * @param tx,ty,tz thread number in x, y, z direction (0 .. BLOCK_SIZE_{X,Y,Z}-1)
 */

__device__ __forceinline__ void streaming(dfloat *pop, dfloat *s_pop, int tx, int ty, int tz)
{
    const int txm = (tx - 1 + BLOCK_SIZE_X) % BLOCK_SIZE_X;
    const int txp = (tx + 1) % BLOCK_SIZE_X;
    const int tym = (ty - 1 + BLOCK_SIZE_Y) % BLOCK_SIZE_Y;
    const int typ = (ty + 1) % BLOCK_SIZE_Y;
    const int tzm = (tz - 1 + BLOCK_SIZE_Z) % BLOCK_SIZE_Z;
    const int tzp = (tz + 1) % BLOCK_SIZE_Z;

    pop[ 1] = s_pop[idxPopBlock(txm, ty,  tz,   0)];
    pop[ 2] = s_pop[idxPopBlock(txp, ty,  tz,   1)];
    pop[ 3] = s_pop[idxPopBlock(tx,  tym, tz,   2)];
    pop[ 4] = s_pop[idxPopBlock(tx,  typ, tz,   3)];
    pop[ 5] = s_pop[idxPopBlock(tx,  ty,  tzm,  4)];
    pop[ 6] = s_pop[idxPopBlock(tx,  ty,  tzp,  5)];
    pop[ 7] = s_pop[idxPopBlock(txm, tym, tz,   6)];
    pop[ 8] = s_pop[idxPopBlock(txp, typ, tz,   7)];
    pop[ 9] = s_pop[idxPopBlock(txm, ty,  tzm,  8)];
    pop[10] = s_pop[idxPopBlock(txp, ty,  tzp,  9)];
    pop[11] = s_pop[idxPopBlock(tx,  tym, tzm, 10)];
    pop[12] = s_pop[idxPopBlock(tx,  typ, tzp, 11)];
    pop[13] = s_pop[idxPopBlock(txm, typ, tz,  12)];
    pop[14] = s_pop[idxPopBlock(txp, tym, tz,  13)];
    pop[15] = s_pop[idxPopBlock(txm, ty,  tzp, 14)];
    pop[16] = s_pop[idxPopBlock(txp, ty,  tzm, 15)];
    pop[17] = s_pop[idxPopBlock(tx,  tym, tzp, 16)];
    pop[18] = s_pop[idxPopBlock(tx,  typ, tzm, 17)];
}

/**
 * @brief Pulls in the populations that enter the block from its neighbour face buffers
 *
 * @param ghost the face buffers written by the previous step
 * @param pop in/out, the Q populations of this node
 * @param tx,ty,tz thread number in x, y, z direction
 * @param bx,by,bz block number in x, y, z direction
 */

/**
 * @brief Pulls in the populations that enter the block from its neighbour face buffers
 *
 * @param ghost the face buffers written by the previous step
 * @param pop in/out, the Q populations of this node
 * @param tx,ty,tz thread number in x, y, z direction
 * @param bx,by,bz block number in x, y, z direction
 */
__device__ __forceinline__
void ghostLoad(const GhostBuffers &ghost, dfloat *pop, int tx, int ty, int tz, int bx, int by, int bz)
{
    const int txm = (tx - 1 + BLOCK_SIZE_X) % BLOCK_SIZE_X;
    const int txp = (tx + 1) % BLOCK_SIZE_X;
    const int tym = (ty - 1 + BLOCK_SIZE_Y) % BLOCK_SIZE_Y;
    const int typ = (ty + 1) % BLOCK_SIZE_Y;
    const int tzm = (tz - 1 + BLOCK_SIZE_Z) % BLOCK_SIZE_Z;
    const int tzp = (tz + 1) % BLOCK_SIZE_Z;

    const int bxm = (bx - 1 + NUM_BLOCK_X) % NUM_BLOCK_X;
    const int bxp = (bx + 1) % NUM_BLOCK_X;
    const int bym = (by - 1 + NUM_BLOCK_Y) % NUM_BLOCK_Y;
    const int byp = (by + 1) % NUM_BLOCK_Y;
    const int bzm = (bz - 1 + NUM_BLOCK_Z) % NUM_BLOCK_Z;
    const int bzp = (bz + 1) % NUM_BLOCK_Z;

    const int sbxm = (tx == 0)                ? bxm : bx;
    const int sbxp = (tx == BLOCK_SIZE_X - 1) ? bxp : bx;
    const int sbym = (ty == 0)                ? bym : by;
    const int sbyp = (ty == BLOCK_SIZE_Y - 1) ? byp : by;
    const int sbzm = (tz == 0)                ? bzm : bz;
    const int sbzp = (tz == BLOCK_SIZE_Z - 1) ? bzp : bz;

    // One branch per axis with the QF slots grouped inside it, so the five
    // loads of a face issue together instead of the condition being re-tested
    // once per slot.
    if (tx == 0 || tx == BLOCK_SIZE_X - 1) {
        const int nb = (tx == 0) ? bxm : bxp;
        const dfloat *buf = (tx == 0) ? ghost.X_p : ghost.X_m;
        #pragma unroll
        for (int slot = 0; slot < QF; ++slot) {
            const int p  = (tx == 0) ? facePop(0, 1, slot) : facePop(0, -1, slot);
            const int cy = velocity(p, 1), cz = velocity(p, 2);
            const int sty = cy == 0 ? ty : (cy > 0 ? tym : typ);
            const int stz = cz == 0 ? tz : (cz > 0 ? tzm : tzp);
            const int sby = cy == 0 ? by : (cy > 0 ? sbym : sbyp);
            const int sbz = cz == 0 ? bz : (cz > 0 ? sbzm : sbzp);
            pop[p] = buf[idxPopX(sty, stz, slot, nb, sby, sbz)];
        }
    }

    if (ty == 0 || ty == BLOCK_SIZE_Y - 1) {
        const int nb = (ty == 0) ? bym : byp;
        const dfloat *buf = (ty == 0) ? ghost.Y_p : ghost.Y_m;
        #pragma unroll
        for (int slot = 0; slot < QF; ++slot) {
            const int p  = (ty == 0) ? facePop(1, 1, slot) : facePop(1, -1, slot);
            const int cx = velocity(p, 0), cz = velocity(p, 2);
            const int stx = cx == 0 ? tx : (cx > 0 ? txm : txp);
            const int stz = cz == 0 ? tz : (cz > 0 ? tzm : tzp);
            const int sbx = cx == 0 ? bx : (cx > 0 ? sbxm : sbxp);
            const int sbz = cz == 0 ? bz : (cz > 0 ? sbzm : sbzp);
            pop[p] = buf[idxPopY(stx, stz, slot, sbx, nb, sbz)];
        }
    }

    if (tz == 0 || tz == BLOCK_SIZE_Z - 1) {
        const int nb = (tz == 0) ? bzm : bzp;
        const dfloat *buf = (tz == 0) ? ghost.Z_p : ghost.Z_m;
        #pragma unroll
        for (int slot = 0; slot < QF; ++slot) {
            const int p  = (tz == 0) ? facePop(2, 1, slot) : facePop(2, -1, slot);
            const int cx = velocity(p, 0), cy = velocity(p, 1);
            const int stx = cx == 0 ? tx : (cx > 0 ? txm : txp);
            const int sty = cy == 0 ? ty : (cy > 0 ? tym : typ);
            const int sbx = cx == 0 ? bx : (cx > 0 ? sbxm : sbxp);
            const int sby = cy == 0 ? by : (cy > 0 ? sbym : sbyp);
            pop[p] = buf[idxPopZ(stx, sty, slot, sbx, sby, nb)];
        }
    }
}

#endif
