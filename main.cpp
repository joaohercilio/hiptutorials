#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define HIP_CHECK(cmd)                                             \
    do {                                                           \
        if (cmd != hipSuccess) {                                   \
            printf("HIP error %s:%d: %s\n", __FILE__, __LINE__,     \
                   hipGetErrorString(cmd));                          \
            exit(EXIT_FAILURE);                                    \
        }                                                          \
    } while (0)

constexpr int BLOCK_SIZE_X = 8;
constexpr int BLOCK_SIZE_Y = 8;
constexpr int BLOCK_SIZE_Z = 8;
constexpr int BLOCK_SIZE = BLOCK_SIZE_X * BLOCK_SIZE_Y * BLOCK_SIZE_Z;

constexpr int NX = 64;
constexpr int NY = 64;
constexpr int NZ = 64;

constexpr int NUM_BLOCK_X = NX / BLOCK_SIZE_X;
constexpr int NUM_BLOCK_Y = NY / BLOCK_SIZE_Y;
constexpr int NUM_BLOCK_Z = NZ / BLOCK_SIZE_Z;


#if CFG_FP64
using dfloat = double;
#define SIN sin
#define COS cos
#else
using dfloat = float;
#define SIN sinf
#define COS cosf
#endif
// ---------------------------------------------------------------------------
//  D3Q19
// ---------------------------------------------------------------------------
//   i:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18
//  cx:   0  1 -1  0  0  0  0  1 -1  1 -1  0  0  1 -1  1 -1  0  0
//  cy:   0  0  0  1 -1  0  0  1 -1  0  0  1 -1 -1  1  0  0  1 -1
//  cz:   0  0  0  0  0  1 -1  0  0  1 -1  1 -1  0  0 -1  1 -1  1

constexpr int Q  = 19;
constexpr int QF = 5;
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
constexpr int NUMBER_MOMENTS = 10;

constexpr dfloat RHO_0     = 1.0;
constexpr dfloat SCALE_U   = as2;
constexpr dfloat SCALE_MAA = as2 * as2 / 2.0;
constexpr dfloat SCALE_MAB = as2 * as2;

/*
 * @brief Calculates the index to a specific moment in global memory
 *
 * @returns The index for the moment in global memory
 *
 * @param tx = threadIdx.x - The thread number in x direction
 * @param ty = threadIdx.y - The thread number in y direction
 * @param tz = threadIdx.z - The thread number in z direction
 * @param mom
 * @param bx = blockIdx.x - The block number in x direction
 * @param by = blockIdx.y - The block number in y direction
 * @param bz = blockIdx.z - The block number in z direction
 */
__host__ __device__ __forceinline__
size_t idxMom(const int tx, const int ty, const int tz, const int mom, const int bx, const int by, const int bz)
{
    return tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * (tz + BLOCK_SIZE_Z *
           (mom + NUMBER_MOMENTS * (bx + NUM_BLOCK_X * (by + NUM_BLOCK_Y * bz)))));
}

int main() {

    return 0;
}

/*
-------> Thread hierarchy

Thread
    Created by a process
    Each has its own set of registers when mapped to a GPU core
    GPUs are designed to execute millions of threads

Warp/Wavefronts: 1 ~ 64 threads
    Groups of threads with consecutive indexes are bundled into warps
    Threads into a warp are executed in a way that all of them
     execute the same instruction at one time
    Usually, is what programmers care when tuning perfomance

Block: 1 ~ 16 wavefronts
    When the kernel is launched, blocks get mapped onto the compute units
     of the GPU (a core),
    One block is mapped to one CU, but one CU can hold more than one block
    Threads in the same block can comunicate with shared memory

Grid: collection of blocks
    The entire kernel launch is executed as one grid wich is mapped onto
     the entire GPU, i.e., a grid is an instance of a kernel execution

    Grids can be organized as 1D, 2D or 3D structures
    Similarly, threads and blocks can be organized as 1D, 2D or 3D structures

-------> Thread indexing

Built-in variables
    blockIdx.x, blockIdx.y, blockIdx.z
    Block (0,1): blockIdx.x = 0, blockIdx.y = 1

    threadIdx.x, threadIdx.y, threadIdx.z

    blockDim.x, blockDim.y, blockDim.z

    Consider 4 blocks, each with 4 threads
                4           0-3         0-3
    int i = blockDim.x * blockDim.x + threadIdx.x

*/