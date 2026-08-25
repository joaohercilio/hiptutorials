#ifndef MRLBM_DOMAIN_HPP_
#define MRLBM_DOMAIN_HPP_

#include "lattice/Lattice.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

constexpr int BLOCK_SIZE_X = 8;
constexpr int BLOCK_SIZE_Y = 8;

// The block population buffer holds Q-1 values per node, so its size scales
// with the precision. At 8x8x8 that is 36 KB in fp32 but 72 KB in fp64, past
// what a block may declare, so the double-precision build uses a shallower
// block. X is left alone because it is the fastest-varying thread index and
// therefore the one that drives coalescing.
#if CFG_FP64
constexpr int BLOCK_SIZE_Z = 4;
#else
constexpr int BLOCK_SIZE_Z = 8;
#endif

constexpr int BLOCK_NODES = BLOCK_SIZE_X * BLOCK_SIZE_Y * BLOCK_SIZE_Z;

constexpr size_t SHARED_POP_COUNT = static_cast<size_t>(Q - 1) * BLOCK_NODES;

// 48 KB is the more restrictive of the two backends (CUDA's cap on statically
// declared shared memory); HIP allows 64 KB. Failing here beats failing in the
// GPU backend, which reports the overflow without saying what to change.
static_assert(SHARED_POP_COUNT * sizeof(dfloat) <= 48 * 1024,
              "block population buffer exceeds the shared-memory limit: "
              "reduce BLOCK_SIZE_Z");

constexpr uint8_t REGION_FLUID = 0;

__managed__ int NX, NY, NZ;
__managed__ int NUM_BLOCK_X, NUM_BLOCK_Y, NUM_BLOCK_Z, NUM_BLOCKS;

__managed__ size_t MOM_COUNT, NODE_COUNT;
__managed__ size_t GHOST_X_COUNT, GHOST_Y_COUNT, GHOST_Z_COUNT;

__managed__ dfloat TAU, OMEGA;

inline void setRelaxation(dfloat tau)
{
    if (tau <= 0.5)
        throw std::runtime_error("setRelaxation: tau must be greater than 0.5");

    TAU = tau;
    OMEGA = 1.0 / tau;
}

inline void setDomain(int nx, int ny, int nz)
{
    if (nx % BLOCK_SIZE_X || ny % BLOCK_SIZE_Y || nz % BLOCK_SIZE_Z)
        throw std::runtime_error("setDomain: dimensions must be multiples of the block size (" +
                                 std::to_string(BLOCK_SIZE_X) + ", " +
                                 std::to_string(BLOCK_SIZE_Y) + ", " +
                                 std::to_string(BLOCK_SIZE_Z) + ")");

    NX = nx;
    NY = ny;
    NZ = nz;

    NUM_BLOCK_X = nx / BLOCK_SIZE_X;
    NUM_BLOCK_Y = ny / BLOCK_SIZE_Y;
    NUM_BLOCK_Z = nz / BLOCK_SIZE_Z;
    NUM_BLOCKS = NUM_BLOCK_X * NUM_BLOCK_Y * NUM_BLOCK_Z;

    if (static_cast<size_t>(NUM_BLOCK_X) * NUM_BLOCK_Y * NUM_BLOCK_Z > 0x7FFFFFFFu)
        throw std::runtime_error("setDomain: block count overflows the 32-bit block-linear index");

    NODE_COUNT = static_cast<size_t>(nx) * ny * nz;
    MOM_COUNT = static_cast<size_t>(NUM_MOMENTS) * BLOCK_NODES * NUM_BLOCKS;

    GHOST_X_COUNT = static_cast<size_t>(BLOCK_SIZE_Y) * BLOCK_SIZE_Z * QF * NUM_BLOCKS;
    GHOST_Y_COUNT = static_cast<size_t>(BLOCK_SIZE_X) * BLOCK_SIZE_Z * QF * NUM_BLOCKS;
    GHOST_Z_COUNT = static_cast<size_t>(BLOCK_SIZE_X) * BLOCK_SIZE_Y * QF * NUM_BLOCKS;
}

#endif
