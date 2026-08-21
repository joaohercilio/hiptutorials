#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>

#define HIP_CHECK(cmd)                                             \
    do {                                                           \
        if (cmd != hipSuccess) {                                   \
            printf("HIP error %s:%d: %s\n", __FILE__, __LINE__,    \
                   hipGetErrorString(cmd));                        \
            exit(EXIT_FAILURE);                                    \
        }                                                          \
    } while (0)

constexpr int BLOCK_SIZE_X = 8;
constexpr int BLOCK_SIZE_Y = 8;
constexpr int BLOCK_SIZE_Z = 8;
constexpr int BLOCK_NODES = BLOCK_SIZE_X * BLOCK_SIZE_Y * BLOCK_SIZE_Z;

constexpr int NX = 64;
constexpr int NY = 64;
constexpr int NZ = 64;

constexpr int NUM_BLOCK_X = NX / BLOCK_SIZE_X;
constexpr int NUM_BLOCK_Y = NY / BLOCK_SIZE_Y;
constexpr int NUM_BLOCK_Z = NZ / BLOCK_SIZE_Z;
constexpr int NUM_BLOCKS = NUM_BLOCK_X * NUM_BLOCK_Y * NUM_BLOCK_Z;

static_assert(static_cast<size_t>(NUM_BLOCK_X) * NUM_BLOCK_Y * NUM_BLOCK_Z <= 0x7FFFFFFFu,
              "block count overflows the 32-bit block-linear index");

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
constexpr int QF = 5; // Number of populations that crosses a face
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

constexpr size_t MOM_COUNT =
    static_cast<size_t>(NUMBER_MOMENTS) * BLOCK_NODES * NUM_BLOCKS;

constexpr size_t SHARED_POP_COUNT =
    static_cast<size_t>(Q - 1) * BLOCK_NODES;

constexpr size_t GHOST_X_COUNT =
    static_cast<size_t>(BLOCK_SIZE_Y) * BLOCK_SIZE_Z * QF * NUM_BLOCKS;
constexpr size_t GHOST_Y_COUNT =
    static_cast<size_t>(BLOCK_SIZE_X) * BLOCK_SIZE_Z * QF * NUM_BLOCKS;
constexpr size_t GHOST_Z_COUNT =
    static_cast<size_t>(BLOCK_SIZE_X) * BLOCK_SIZE_Y * QF * NUM_BLOCKS;


/**
   * @brief Calculates the index to a specific moment in global memory
   *
   * The expression is the nested (Horner) form of the SoAoS
   *
   * @param tx,ty,tz thread number in x, y, z direction (0 .. BLOCK_SIZE_{X,Y,Z}-1)
   * @param momIdx index of the desired moment (0 .. NUMBER_MOMENTS-1)
   * @param bx,by,bz block number in x, y, z direction (0 .. NUM_BLOCK_{X,Y,Z}-1)
   * @returns The offset into the moments array
   */
__host__ __device__ __forceinline__
size_t idxMom(int tx, int ty, int tz, int momIdx, int bx, int by, int bz)
{
    const int inBlock = tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y *
                        (tz + BLOCK_SIZE_Z * momIdx));
    const int block = bx + NUM_BLOCK_X * (by + NUM_BLOCK_Y * bz);

    return static_cast<size_t>(block) * (BLOCK_NODES * NUMBER_MOMENTS) + inBlock;
}


/**
   * @brief Calculates the index to a specific moment in global memory
   *        from absolute domain coordinates
   *
   * Splits each coordinate into its block index (x / BLOCK_SIZE_X) and its
   * thread index inside that block (x % BLOCK_SIZE_X), then defers to idxMom().
   *
   * @param x,y,z absolute node coordinates (0 .. N{X,Y,Z}-1)
   * @param momIdx index of the desired moment (0 .. NUMBER_MOMENTS-1)
   * @returns The offset into the moments array
   */
__host__ __device__ __forceinline__
size_t idxMomGlobal(int x, int y, int z, int momIdx)
{
    return idxMom(x % BLOCK_SIZE_X, y % BLOCK_SIZE_Y, z % BLOCK_SIZE_Z, momIdx,
                  x / BLOCK_SIZE_X, y / BLOCK_SIZE_Y, z / BLOCK_SIZE_Z);
}


/**
   * @brief Calculates the index to a population inside the block-local buffer
   *
   * The last argument is a BUFFER SLOT, not a population number. The buffer
   * holds Q-1 entries, not Q: the rest population (index 0, c = 0) never
   * moves, so it is never streamed and never stored here. The convention is
   * therefore a fixed shift, set by the push loop that fills the buffer:
   *
   *     slot = population - 1        slot 0 is population 1, not population 0
   *
   * Note this is NOT the convention used by idxPopX/Y/Z, whose slots index an
   * irregular table instead. Two buffers, two rules.
   *
   * @param tx,ty,tz thread number in x, y, z direction (0 .. BLOCK_SIZE_{X,Y,Z}-1)
   * @param slot buffer slot (0 .. Q-2), equal to the population number minus 1
   * @returns The offset into the block population buffer
   */
__host__ __device__ __forceinline__
size_t idxPopBlock(int tx, int ty, int tz, int slot)
{
    return tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * (tz + BLOCK_SIZE_Z * slot));
}


/**
 * @brief Index into the x-face buffer (y-z plane, normal along x)
 *
 * The slot is a position in the face buffer, not a population number. Each
 * face carries QF populations, picked by an irregular table with no formula:
 * for the x faces slot 0..4 means populations 1, 7, 9, 13, 15 going out east
 * (X_1) and 2, 8, 10, 14, 16 going out west (X_0). ghostSave() and ghostLoad()
 * must agree on that table; nothing in the type system enforces it.
 *
 * Different rule from idxPopBlock(), where slot is simply population - 1.
 *
 * @param ty,tz thread number in y, z direction (0 .. BLOCK_SIZE_{Y,Z}-1)
 * @param slot face buffer slot (0 .. QF-1); see the table above
 * @param bx,by,bz block number in x, y, z direction
 * @returns The offset into X_0 or X_1
 */
__device__ __forceinline__
size_t idxPopX(int ty, int tz, int slot, int bx, int by, int bz)
{
    const int inFace = ty + BLOCK_SIZE_Y * (tz + BLOCK_SIZE_Z * slot);
    const int block  = bx + NUM_BLOCK_X * (by + NUM_BLOCK_Y * bz);

    return static_cast<size_t>(block) * (BLOCK_SIZE_Y * BLOCK_SIZE_Z * QF) + inFace;
}


/**
 * @brief Index into the y-face buffer (x-z plane, normal along y)
 *
 * The slot is a position in the face buffer, not a population number. Each
 * face carries QF populations, picked by an irregular table with no formula:
 * for the y faces slot 0..4 means populations 3, 7, 11, 14, 17 going out north
 * (Y_1) and 4, 8, 12, 13, 18 going out south (Y_0). ghostSave() and ghostLoad()
 * must agree on that table; nothing in the type system enforces it.
 *
 * Different rule from idxPopBlock(), where slot is simply population - 1.
 *
 * @param tx,tz thread number in x, z direction (0 .. BLOCK_SIZE_{X,Z}-1)
 * @param slot face buffer slot (0 .. QF-1); see the table above
 * @param bx,by,bz block number in x, y, z direction
 * @returns The offset into Y_0 or Y_1
 */
__device__ __forceinline__
size_t idxPopY(int tx, int tz, int slot, int bx, int by, int bz)
{
    const int inFace = tx + BLOCK_SIZE_X * (tz + BLOCK_SIZE_Z * slot);
    const int block  = bx + NUM_BLOCK_X * (by + NUM_BLOCK_Y * bz);

    return static_cast<size_t>(block) * (BLOCK_SIZE_X * BLOCK_SIZE_Z * QF) + inFace;
}


/**
 * @brief Index into the z-face buffer (x-y plane, normal along z)
 *
 * The slot is a position in the face buffer, not a population number. Each
 * face carries QF populations, picked by an irregular table with no formula:
 * for the z faces slot 0..4 means populations 5, 9, 11, 16, 18 going out front
 * (Z_1) and 6, 10, 12, 15, 17 going out back (Z_0). ghostSave() and ghostLoad()
 * must agree on that table; nothing in the type system enforces it.
 *
 * Different rule from idxPopBlock(), where slot is simply population - 1.
 *
 * @param tx,ty thread number in x, y direction (0 .. BLOCK_SIZE_{X,Y}-1)
 * @param slot face buffer slot (0 .. QF-1); see the table above
 * @param bx,by,bz block number in x, y, z direction
 * @returns The offset into Z_0 or Z_1
 */
__device__ __forceinline__
size_t idxPopZ(int tx, int ty, int slot, int bx, int by, int bz)
{
    const int inFace = tx + BLOCK_SIZE_X * (ty + BLOCK_SIZE_Y * slot);
    const int block  = bx + NUM_BLOCK_X * (by + NUM_BLOCK_Y * bz);

    return static_cast<size_t>(block) * (BLOCK_SIZE_X * BLOCK_SIZE_Y * QF) + inFace;
}


/**
   * @brief The six global face buffers, indexed by idxPopX/Y/Z
   *
   * Suffix 0 is the negative direction, 1 the positive.
   */
struct GhostBuffers
{
    dfloat *X_0 = nullptr, *X_1 = nullptr;   // west  (cx=-1) / east  (cx=+1)
    dfloat *Y_0 = nullptr, *Y_1 = nullptr;   // south (cy=-1) / north (cy=+1)
    dfloat *Z_0 = nullptr, *Z_1 = nullptr;   // back  (cz=-1) / front (cz=+1)
};


/**
   * @brief Reconstructs the 19 populations from the moments, Eq. (10)
   *
   * Produces shifted populations, i.e. f_i - w_i.
   *
   * The RECON macro mirrors the equilibrium formula, where br is the
   * bracketed term:
   *
   *     f_i^eq  =  w_i · ρ · [ 1 + 3(c_i u) + 4.5(c_i u)² − 1.5u² ]
   *                           |-------------- br----------------|
   *
   * @param pop output, Q populations
   * @param drho density fluctuation, rho - RHO_0
   * @param ux_t30,uy_t30,uz_t30 velocity, pre-scaled by SCALE_U
   * @param m_xx_t45,m_yy_t45,m_zz_t45 diagonal moments, pre-scaled by SCALE_MAA
   * @param m_xy_t90,m_xz_t90,m_yz_t90 off-diagonal moments, pre-scaled by SCALE_MAB
 */
__device__ __forceinline__
void reconstructPops(dfloat *pop, dfloat drho,
                     dfloat ux_t30, dfloat uy_t30, dfloat uz_t30,
                     dfloat m_xx_t45, dfloat m_xy_t90, dfloat m_xz_t90,
                     dfloat m_yy_t45, dfloat m_yz_t90, dfloat m_zz_t45)
{
    const dfloat rho   = RHO_0 + drho;
    const dfloat pics2 = -cs2 * (m_xx_t45 + m_yy_t45 + m_zz_t45);

    #define RECON(w, br) (w * drho + rho * w * br)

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
   * @param gb the face buffers to write into
   * @param pop the Q post-collision populations of this node
   * @param tx,ty,tz thread number in x, y, z direction
   * @param bx,by,bz block number in x, y, z direction
   */
__device__ __forceinline__
void ghostSave(const GhostBuffers &gb, const dfloat *pop, int tx, int ty, int tz, int bx, int by, int bz)
{
    if (tx == 0) {                                       // west: cx = -1
        gb.X_0[idxPopX(ty, tz, 0, bx, by, bz)] = pop[ 2];
        gb.X_0[idxPopX(ty, tz, 1, bx, by, bz)] = pop[ 8];
        gb.X_0[idxPopX(ty, tz, 2, bx, by, bz)] = pop[10];
        gb.X_0[idxPopX(ty, tz, 3, bx, by, bz)] = pop[14];
        gb.X_0[idxPopX(ty, tz, 4, bx, by, bz)] = pop[16];
    } else if (tx == BLOCK_SIZE_X - 1) {                 // east: cx = +1
        gb.X_1[idxPopX(ty, tz, 0, bx, by, bz)] = pop[ 1];
        gb.X_1[idxPopX(ty, tz, 1, bx, by, bz)] = pop[ 7];
        gb.X_1[idxPopX(ty, tz, 2, bx, by, bz)] = pop[ 9];
        gb.X_1[idxPopX(ty, tz, 3, bx, by, bz)] = pop[13];
        gb.X_1[idxPopX(ty, tz, 4, bx, by, bz)] = pop[15];
    }

    if (ty == 0) {                                       // south: cy = -1
        gb.Y_0[idxPopY(tx, tz, 0, bx, by, bz)] = pop[ 4];
        gb.Y_0[idxPopY(tx, tz, 1, bx, by, bz)] = pop[ 8];
        gb.Y_0[idxPopY(tx, tz, 2, bx, by, bz)] = pop[12];
        gb.Y_0[idxPopY(tx, tz, 3, bx, by, bz)] = pop[13];
        gb.Y_0[idxPopY(tx, tz, 4, bx, by, bz)] = pop[18];
    } else if (ty == BLOCK_SIZE_Y - 1) {                 // north: cy = +1
        gb.Y_1[idxPopY(tx, tz, 0, bx, by, bz)] = pop[ 3];
        gb.Y_1[idxPopY(tx, tz, 1, bx, by, bz)] = pop[ 7];
        gb.Y_1[idxPopY(tx, tz, 2, bx, by, bz)] = pop[11];
        gb.Y_1[idxPopY(tx, tz, 3, bx, by, bz)] = pop[14];
        gb.Y_1[idxPopY(tx, tz, 4, bx, by, bz)] = pop[17];
    }

    if (tz == 0) {                                       // back: cz = -1
        gb.Z_0[idxPopZ(tx, ty, 0, bx, by, bz)] = pop[ 6];
        gb.Z_0[idxPopZ(tx, ty, 1, bx, by, bz)] = pop[10];
        gb.Z_0[idxPopZ(tx, ty, 2, bx, by, bz)] = pop[12];
        gb.Z_0[idxPopZ(tx, ty, 3, bx, by, bz)] = pop[15];
        gb.Z_0[idxPopZ(tx, ty, 4, bx, by, bz)] = pop[17];
    } else if (tz == BLOCK_SIZE_Z - 1) {                 // front: cz = +1
        gb.Z_1[idxPopZ(tx, ty, 0, bx, by, bz)] = pop[ 5];
        gb.Z_1[idxPopZ(tx, ty, 1, bx, by, bz)] = pop[ 9];
        gb.Z_1[idxPopZ(tx, ty, 2, bx, by, bz)] = pop[11];
        gb.Z_1[idxPopZ(tx, ty, 3, bx, by, bz)] = pop[16];
        gb.Z_1[idxPopZ(tx, ty, 4, bx, by, bz)] = pop[18];
    }
}

void streaming(dfloat *pop, dfloat *s_pop, int tx, int ty, int tz)
{
    const int xm1 = (tx - 1 + BLOCK_SIZE_X) % BLOCK_SIZE_X;
    const int xp1 = (tx + 1) % BLOCK_SIZE_X;
    const int ym1 = (ty - 1 + BLOCK_SIZE_Y) % BLOCK_SIZE_Y;
    const int yp1 = (ty + 1) % BLOCK_SIZE_Y;
    const int zm1 = (tz - 1 + BLOCK_SIZE_Z) % BLOCK_SIZE_Z;
    const int zp1 = (tz + 1) % BLOCK_SIZE_Z;

    pop[ 1] = s_pop[idxPopBlock(xm1, ty,  tz,   0)];
    pop[ 2] = s_pop[idxPopBlock(xp1, ty,  tz,   1)];
    pop[ 3] = s_pop[idxPopBlock(tx,  ym1, tz,   2)];
    pop[ 4] = s_pop[idxPopBlock(tx,  yp1, tz,   3)];
    pop[ 5] = s_pop[idxPopBlock(tx,  ty,  zm1,  4)];
    pop[ 6] = s_pop[idxPopBlock(tx,  ty,  zp1,  5)];
    pop[ 7] = s_pop[idxPopBlock(xm1, ym1, tz,   6)];
    pop[ 8] = s_pop[idxPopBlock(xp1, yp1, tz,   7)];
    pop[ 9] = s_pop[idxPopBlock(xm1, ty,  zm1,  8)];
    pop[10] = s_pop[idxPopBlock(xp1, ty,  zp1,  9)];
    pop[11] = s_pop[idxPopBlock(tx,  ym1, zm1, 10)];
    pop[12] = s_pop[idxPopBlock(tx,  yp1, zp1, 11)];
    pop[13] = s_pop[idxPopBlock(xm1, yp1, tz,  12)];
    pop[14] = s_pop[idxPopBlock(xp1, ym1, tz,  13)];
    pop[15] = s_pop[idxPopBlock(xm1, ty,  zp1, 14)];
    pop[16] = s_pop[idxPopBlock(xp1, ty,  zm1, 15)];
    pop[17] = s_pop[idxPopBlock(tx,  ym1, zp1, 16)];
    pop[18] = s_pop[idxPopBlock(tx,  yp1, zm1, 17)];
}

/**
 * @brief Pulls in the populations that enter the block from its neighbours
 *
 * Not a first read but a correction. streaming() moves the whole block through
 * shared memory with modular wraparound and no branches, which is wrong for
 * shell nodes on purpose: they end up pulling from the opposite side of their
 * own block. This overwrites exactly those values with the real ones, so every
 * line here is a plain assignment, never an accumulation.
 *
 * Mirror of ghostSave(). Because the writer stored at its own tangential
 * position, the reader has to work out where the SOURCE node was and index
 * with that. Two families of local names carry that:
 *
 *   bxPrev / bxNext    the neighbouring BLOCK in -x / +x
 *   srcTx_m / srcTx_p  tangential position of the source, at tx-1 / tx+1
 *   srcBx_m / srcBx_p  the block that OWNS that source position
 *
 * bxPrev and srcBx_m are not the same thing: the first is always the
 * neighbouring block, the second is only that block when the tangential index
 * wrapped around. That is the whole job of the ternaries below.
 *
 * Hence the invariant that governs every line: the _m and _p suffixes must
 * match within one call. srcTy_m always travels with srcBy_m, srcTz_p with
 * srcBz_p, and so on. A line mixing _m with _p is a bug, and a silent one --
 * the index stays in range and returns another node's value.
 *
 * The buffer suffix looks inverted but is not: a node on the west face needs
 * the populations travelling in +x, which the western neighbour stored on its
 * own east face, i.e. X_1. The suffix names the writer's side.
 *
 * An edge or corner node enters more than one branch and assigns some
 * populations twice. The values are equal, since ghostSave() wrote the same
 * diagonal population to both faces, so the order does not matter.
 *
 * Block indices wrap modulo NUM_BLOCK_{X,Y,Z}: the domain is periodic.
 *
 * @param gb the face buffers written by the previous step
 * @param pop in/out, the Q populations of this node
 * @param tx,ty,tz thread number in x, y, z direction
 * @param bx,by,bz block number in x, y, z direction
 */
__device__ __forceinline__
void ghostLoad(const GhostBuffers &gb, dfloat *pop, int tx, int ty, int tz, int bx, int by, int bz)
{
    //  posicao tangencial do no de ORIGEM, um passo abaixo (_m) ou acima (_p)
    const int srcTx_m = (tx - 1 + BLOCK_SIZE_X) % BLOCK_SIZE_X;
    const int srcTx_p = (tx + 1) % BLOCK_SIZE_X;
    const int srcTy_m = (ty - 1 + BLOCK_SIZE_Y) % BLOCK_SIZE_Y;
    const int srcTy_p = (ty + 1) % BLOCK_SIZE_Y;
    const int srcTz_m = (tz - 1 + BLOCK_SIZE_Z) % BLOCK_SIZE_Z;
    const int srcTz_p = (tz + 1) % BLOCK_SIZE_Z;

    //  bloco vizinho em cada sentido (dominio periodico)
    const int bxPrev = (bx - 1 + NUM_BLOCK_X) % NUM_BLOCK_X;
    const int bxNext = (bx + 1) % NUM_BLOCK_X;
    const int byPrev = (by - 1 + NUM_BLOCK_Y) % NUM_BLOCK_Y;
    const int byNext = (by + 1) % NUM_BLOCK_Y;
    const int bzPrev = (bz - 1 + NUM_BLOCK_Z) % NUM_BLOCK_Z;
    const int bzNext = (bz + 1) % NUM_BLOCK_Z;

    //  bloco que contem aquela posicao de origem: o vizinho apenas quando o
    //  indice tangencial deu a volta, senao o proprio bloco
    const int srcBx_m = (tx == 0)                ? bxPrev : bx;
    const int srcBx_p = (tx == BLOCK_SIZE_X - 1) ? bxNext : bx;
    const int srcBy_m = (ty == 0)                ? byPrev : by;
    const int srcBy_p = (ty == BLOCK_SIZE_Y - 1) ? byNext : by;
    const int srcBz_m = (tz == 0)                ? bzPrev : bz;
    const int srcBz_p = (tz == BLOCK_SIZE_Z - 1) ? bzNext : bz;

    if (tx == 0) {                       // precisa das cx=+1, vindas de bxPrev
        pop[ 1] = gb.X_1[idxPopX(ty,      tz,      0, bxPrev, by,      bz     )];
        pop[ 7] = gb.X_1[idxPopX(srcTy_m, tz,      1, bxPrev, srcBy_m, bz     )];
        pop[ 9] = gb.X_1[idxPopX(ty,      srcTz_m, 2, bxPrev, by,      srcBz_m)];
        pop[13] = gb.X_1[idxPopX(srcTy_p, tz,      3, bxPrev, srcBy_p, bz     )];
        pop[15] = gb.X_1[idxPopX(ty,      srcTz_p, 4, bxPrev, by,      srcBz_p)];
    } else if (tx == BLOCK_SIZE_X - 1) { // precisa das cx=-1, vindas de bxNext
        pop[ 2] = gb.X_0[idxPopX(ty,      tz,      0, bxNext, by,      bz     )];
        pop[ 8] = gb.X_0[idxPopX(srcTy_p, tz,      1, bxNext, srcBy_p, bz     )];
        pop[10] = gb.X_0[idxPopX(ty,      srcTz_p, 2, bxNext, by,      srcBz_p)];
        pop[14] = gb.X_0[idxPopX(srcTy_m, tz,      3, bxNext, srcBy_m, bz     )];
        pop[16] = gb.X_0[idxPopX(ty,      srcTz_m, 4, bxNext, by,      srcBz_m)];
    }

    if (ty == 0) {                       // precisa das cy=+1, vindas de byPrev
        pop[ 3] = gb.Y_1[idxPopY(tx,      tz,      0, bx,      byPrev, bz     )];
        pop[ 7] = gb.Y_1[idxPopY(srcTx_m, tz,      1, srcBx_m, byPrev, bz     )];
        pop[11] = gb.Y_1[idxPopY(tx,      srcTz_m, 2, bx,      byPrev, srcBz_m)];
        pop[14] = gb.Y_1[idxPopY(srcTx_p, tz,      3, srcBx_p, byPrev, bz     )];
        pop[17] = gb.Y_1[idxPopY(tx,      srcTz_p, 4, bx,      byPrev, srcBz_p)];
    } else if (ty == BLOCK_SIZE_Y - 1) { // precisa das cy=-1, vindas de byNext
        pop[ 4] = gb.Y_0[idxPopY(tx,      tz,      0, bx,      byNext, bz     )];
        pop[ 8] = gb.Y_0[idxPopY(srcTx_p, tz,      1, srcBx_p, byNext, bz     )];
        pop[12] = gb.Y_0[idxPopY(tx,      srcTz_p, 2, bx,      byNext, srcBz_p)];
        pop[13] = gb.Y_0[idxPopY(srcTx_m, tz,      3, srcBx_m, byNext, bz     )];
        pop[18] = gb.Y_0[idxPopY(tx,      srcTz_m, 4, bx,      byNext, srcBz_m)];
    }

    if (tz == 0) {                       // precisa das cz=+1, vindas de bzPrev
        pop[ 5] = gb.Z_1[idxPopZ(tx,      ty,      0, bx,      by,      bzPrev)];
        pop[ 9] = gb.Z_1[idxPopZ(srcTx_m, ty,      1, srcBx_m, by,      bzPrev)];
        pop[11] = gb.Z_1[idxPopZ(tx,      srcTy_m, 2, bx,      srcBy_m, bzPrev)];
        pop[16] = gb.Z_1[idxPopZ(srcTx_p, ty,      3, srcBx_p, by,      bzPrev)];
        pop[18] = gb.Z_1[idxPopZ(tx,      srcTy_p, 4, bx,      srcBy_p, bzPrev)];
    } else if (tz == BLOCK_SIZE_Z - 1) { // precisa das cz=-1, vindas de bzNext
        pop[ 6] = gb.Z_0[idxPopZ(tx,      ty,      0, bx,      by,      bzNext)];
        pop[10] = gb.Z_0[idxPopZ(srcTx_p, ty,      1, srcBx_p, by,      bzNext)];
        pop[12] = gb.Z_0[idxPopZ(tx,      srcTy_p, 2, bx,      srcBy_p, bzNext)];
        pop[15] = gb.Z_0[idxPopZ(srcTx_m, ty,      3, srcBx_m, by,      bzNext)];
        pop[17] = gb.Z_0[idxPopZ(tx,      srcTy_m, 4, bx,      srcBy_m, bzNext)];
    }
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