/*
 *  MR-LBM em HIP  —  ETAPA 3: interfaces entre blocos (ghost buffers)
 *
 *  Referencia: Ferrari et al. (2023), Int J Numer Meth Fluids 95:1076-1089
 *
 *  ETAPA 1: layout SoAoS e indexacao.
 *  ETAPA 2: ciclo momento->populacao->streaming->momento->colisao, 1 bloco.
 *  ETAPA 2b: shifting  g_i = f_i - w_i*RHO_0.
 *  ETAPA 3 (esta): varios blocos, com as "interface surfaces" da Figura 1.
 *
 *  O PROBLEMA
 *  ----------
 *  A shared memory de um bloco e invisivel para os outros. As populacoes que
 *  atravessam a fronteira do bloco precisam de um caminho pela memoria global.
 *
 *  A SOLUCAO (secao 3 do artigo)
 *  -----------------------------
 *  Seis buffers por bloco, um por face: X_0 X_1 Y_0 Y_1 Z_0 Z_1.
 *  Cada um carrega QF = 5 populacoes por no de face (as que tem c_i apontando
 *  para fora naquela direcao). X_1 = as que saem por leste (cx=+1),
 *  X_0 = as que saem por oeste (cx=-1), e assim por diante.
 *
 *  ESCRITA COALESCIDA, LEITURA DESALINHADA
 *  ---------------------------------------
 *  Os buffers sao indexados pelo no de ORIGEM (quem escreve), nunca pelo
 *  destino. Assim o push sai perfeitamente alinhado, e o pull do bloco vizinho
 *  paga o desalinhamento — que o cache absorve muito melhor que uma escrita
 *  dispersa. E a escolha do artigo, citando Lehmann et al.
 *
 *  ARESTAS E QUINAS
 *  ----------------
 *  A Eq. (16) so conta faces, mas no D3Q19 um no de quina manda pop[7]=(1,1,0)
 *  para o bloco DIAGONAL. Nao ha buffer de aresta: o indice de BLOCO e que se
 *  ajusta quando o indice tangencial da a volta. Veja "byW"/"byE" em
 *  ghostLoad(). O no de quina escreve pop[7] em X_1 E em Y_1 (redundante), e
 *  cada vizinho le do buffer que lhe convem.
 *
 *  DOIS CONJUNTOS (o fator 2 da Eq. 16)
 *  ------------------------------------
 *  Nao existe barreira entre blocos dentro de um kernel: o bloco A pode
 *  terminar antes de B comecar. Se houvesse um so conjunto, A sobrescreveria a
 *  face antes de B a ler. Por isso lemos de "gA" e escrevemos em "gB",
 *  trocando os ponteiros ao fim de cada passo — um AB restrito as fronteiras.
 */

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <utility>

#define HIP_CHECK(cmd)                                                         \
    do {                                                                       \
        hipError_t e = (cmd);                                                  \
        if (e != hipSuccess) {                                                 \
            printf("HIP erro %s:%d: %s\n", __FILE__, __LINE__,                 \
                   hipGetErrorString(e));                                      \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

//  CFG_FP64=1 troca toda a aritmetica para double. Em RDNA2 a razao
//  FP32:FP64 e 1:16, entao serve para reproduzir a discussao de roofline da
//  secao 5 do artigo: quando a precisao dobra, a aplicacao deixa de ser
//  limitada por banda e passa a ser limitada por computo.
#ifndef CFG_FP64
#define CFG_FP64 0
#endif
#if CFG_FP64
  using dfloat = double;
  #define SIN sin
  #define COS cos
#else
  using dfloat = float;
  #define SIN sinf
  #define COS cosf
#endif

//  1 = kernel opera em g_i = f_i - w_i*RHO_0 ;  0 = opera em f_i.
#ifndef SHIFTED_POP
#define SHIFTED_POP 1
#endif

// ---------------------------------------------------------------------------
//  Configuracao do dominio (sobrescrevivel com -D para varrer geometrias)
// ---------------------------------------------------------------------------

#ifndef CFG_BLOCK_NX
#define CFG_BLOCK_NX 8
#endif
#ifndef CFG_BLOCK_NY
#define CFG_BLOCK_NY 8
#endif
#ifndef CFG_BLOCK_NZ
#define CFG_BLOCK_NZ 8
#endif
#ifndef CFG_NUM_BLOCK_X
#define CFG_NUM_BLOCK_X 4
#endif
#ifndef CFG_NUM_BLOCK_Y
#define CFG_NUM_BLOCK_Y 4
#endif
#ifndef CFG_NUM_BLOCK_Z
#define CFG_NUM_BLOCK_Z 4
#endif

constexpr int BLOCK_NX = CFG_BLOCK_NX;
constexpr int BLOCK_NY = CFG_BLOCK_NY;
constexpr int BLOCK_NZ = CFG_BLOCK_NZ;
constexpr int BLOCK_LBM_SIZE = BLOCK_NX * BLOCK_NY * BLOCK_NZ;

constexpr int NUM_BLOCK_X = CFG_NUM_BLOCK_X;
constexpr int NUM_BLOCK_Y = CFG_NUM_BLOCK_Y;
constexpr int NUM_BLOCK_Z = CFG_NUM_BLOCK_Z;
constexpr int NUM_BLOCK = NUM_BLOCK_X * NUM_BLOCK_Y * NUM_BLOCK_Z;

constexpr int NX = BLOCK_NX * NUM_BLOCK_X;
constexpr int NY = BLOCK_NY * NUM_BLOCK_Y;
constexpr int NZ = BLOCK_NZ * NUM_BLOCK_Z;

// ---------------------------------------------------------------------------
//  D3Q19
// ---------------------------------------------------------------------------
//   i:   0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18
//  cx:   0  1 -1  0  0  0  0  1 -1  1 -1  0  0  1 -1  1 -1  0  0
//  cy:   0  0  0  1 -1  0  0  1 -1  0  0  1 -1 -1  1  0  0  1 -1
//  cz:   0  0  0  0  0  1 -1  0  0  1 -1  1 -1  0  0 -1  1 -1  1

constexpr int Q  = 19;
constexpr int QF = 5;               // populacoes cruzando uma face, por sentido
constexpr dfloat W0 = 1.0 / 3.0;
constexpr dfloat W1 = 1.0 / 18.0;
constexpr dfloat W2 = 1.0 / 36.0;

constexpr dfloat as2 = 3.0;
constexpr dfloat cs2 = 1.0 / 3.0;

// ---------------------------------------------------------------------------
//  Momentos
// ---------------------------------------------------------------------------

constexpr int M_RHO_INDEX = 0;
constexpr int M_UX_INDEX  = 1;
constexpr int M_UY_INDEX  = 2;
constexpr int M_UZ_INDEX  = 3;
constexpr int M_MXX_INDEX = 4;
constexpr int M_MXY_INDEX = 5;
constexpr int M_MXZ_INDEX = 6;
constexpr int M_MYY_INDEX = 7;
constexpr int M_MYZ_INDEX = 8;
constexpr int M_MZZ_INDEX = 9;
constexpr int NUMBER_MOMENTS = 10;

constexpr dfloat RHO_0     = 1.0;
constexpr dfloat SCALE_U   = as2;
constexpr dfloat SCALE_MAA = as2 * as2 / 2.0;
constexpr dfloat SCALE_MAB = as2 * as2;

//  CFG_RE = 0  -> usa VISC fixo (casos de teste)
//  CFG_RE > 0  -> deriva nu de Re = U*L/nu, com L = N/(2*pi) como no artigo
#ifndef CFG_RE
#define CFG_RE 0
#endif

constexpr dfloat U_REF = 0.05;                       // como no artigo
constexpr dfloat L_REF = NX / 6.283185307179586;     // L = N/(2*pi)

constexpr dfloat VISC  = (CFG_RE > 0) ? (U_REF * L_REF / (dfloat)CFG_RE) : 0.05f;
constexpr dfloat TAU   = 0.5 + VISC * as2;
constexpr dfloat OMEGA = 1.0 / TAU;

//  Convencao da parte de nao-equilibrio na inicializacao.
//  Chapman-Enskog da, para as populacoes PRE-colisao:
//      m^neq_ab = -(2 cs2/omega) S_ab ,   S_ab = (du_a/dx_b + du_b/dx_a)/2
//  Mas nos guardamos os momentos POS-colisao, que valem (1-omega) vezes isso.
//  CFG_NEQ: 0 = sem neq (equilibrio puro), 1 = pre-colisao, 2 = pos-colisao.
//  Qual e o certo para o nosso armazenamento? Medimos, ver teste [C].
#ifndef CFG_NEQ
#define CFG_NEQ 2
#endif

constexpr dfloat NEQ_SCALE =
      (CFG_NEQ == 0) ? 0.0f
    : (CFG_NEQ == 1) ? (-2.0f * cs2 / OMEGA)
                     : (-2.0f * cs2 / OMEGA) * (1.0f - OMEGA);

// ---------------------------------------------------------------------------
//  Indices
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__
size_t idxMom(int tx, int ty, int tz, int mom, int bx, int by, int bz)
{
    return tx + BLOCK_NX * (ty + BLOCK_NY * (tz + BLOCK_NZ *
           (mom + NUMBER_MOMENTS * (bx + NUM_BLOCK_X * (by + NUM_BLOCK_Y * bz)))));
}

__host__ __device__ __forceinline__
size_t idxMomGlobal(int x, int y, int z, int mom)
{
    return idxMom(x % BLOCK_NX, y % BLOCK_NY, z % BLOCK_NZ, mom,
                  x / BLOCK_NX, y / BLOCK_NY, z / BLOCK_NZ);
}

__host__ __device__ __forceinline__
size_t idxPopBlock(int tx, int ty, int tz, int pop)
{
    return tx + BLOCK_NX * (ty + BLOCK_NY * (tz + BLOCK_NZ * pop));
}

//  Indices das faces. Mesmo padrao SoAoS: a coordenada tangencial varia mais
//  rapido (coalescencia), depois a populacao, depois o bloco.
__device__ __forceinline__
size_t idxPopX(int ty, int tz, int p, int bx, int by, int bz)
{
    return ty + BLOCK_NY * (tz + BLOCK_NZ * (p + QF *
           (bx + NUM_BLOCK_X * (by + NUM_BLOCK_Y * bz))));
}
__device__ __forceinline__
size_t idxPopY(int tx, int tz, int p, int bx, int by, int bz)
{
    return tx + BLOCK_NX * (tz + BLOCK_NZ * (p + QF *
           (bx + NUM_BLOCK_X * (by + NUM_BLOCK_Y * bz))));
}
__device__ __forceinline__
size_t idxPopZ(int tx, int ty, int p, int bx, int by, int bz)
{
    return tx + BLOCK_NX * (ty + BLOCK_NY * (p + QF *
           (bx + NUM_BLOCK_X * (by + NUM_BLOCK_Y * bz))));
}

constexpr size_t MOM_SIZE   = (size_t)NUMBER_MOMENTS * BLOCK_LBM_SIZE * NUM_BLOCK;
constexpr size_t SPOP_COUNT = (size_t)(Q - 1) * BLOCK_LBM_SIZE;

constexpr size_t GHOST_X_SIZE = (size_t)BLOCK_NY * BLOCK_NZ * QF * NUM_BLOCK;
constexpr size_t GHOST_Y_SIZE = (size_t)BLOCK_NX * BLOCK_NZ * QF * NUM_BLOCK;
constexpr size_t GHOST_Z_SIZE = (size_t)BLOCK_NX * BLOCK_NY * QF * NUM_BLOCK;

// ---------------------------------------------------------------------------
//  Buffers de interface
// ---------------------------------------------------------------------------

struct GhostBuffers {
    dfloat *X_0 = nullptr, *X_1 = nullptr;   // saem por oeste (cx=-1) / leste (cx=+1)
    dfloat *Y_0 = nullptr, *Y_1 = nullptr;   // sul (cy=-1) / norte (cy=+1)
    dfloat *Z_0 = nullptr, *Z_1 = nullptr;   // tras (cz=-1) / frente (cz=+1)
};

// ---------------------------------------------------------------------------
//  Reconstrucao, Eq. (10). Extraida porque e chamada em tres lugares:
//  na inicializacao dos ghosts, no inicio do passo, e apos a colisao.
// ---------------------------------------------------------------------------

__device__ __forceinline__
void reconstructPops(dfloat *pop, dfloat rhoVar, dfloat drho,
                     dfloat ux_t30, dfloat uy_t30, dfloat uz_t30,
                     dfloat m_xx_t45, dfloat m_xy_t90, dfloat m_xz_t90,
                     dfloat m_yy_t45, dfloat m_yz_t90, dfloat m_zz_t45)
{
#if SHIFTED_POP
    const dfloat pics2 = -cs2 * (m_xx_t45 + m_yy_t45 + m_zz_t45);
    #define RECON(w, br) ((w) * drho + (rhoVar * (w)) * (br))
#else
    (void)drho;
    const dfloat pics2 = 1.0f - cs2 * (m_xx_t45 + m_yy_t45 + m_zz_t45);
    #define RECON(w, br) ((rhoVar * (w)) * (br))
#endif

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

    #undef RECON
}

// ---------------------------------------------------------------------------
//  ghostSave: PUSH das populacoes que saem do bloco.
// ---------------------------------------------------------------------------
//  Indexado pelo no de origem (tx,ty,tz do proprio escritor, bloco proprio):
//  escrita perfeitamente coalescida.
//  Um no de quina escreve a mesma populacao diagonal em duas faces. E
//  redundante de proposito — e o que dispensa buffers de aresta.

__device__ __forceinline__
void ghostSave(const GhostBuffers &gb, const dfloat *pop,
               int tx, int ty, int tz, int bx, int by, int bz)
{
    if (tx == 0) {                                   // oeste: cx = -1
        gb.X_0[idxPopX(ty, tz, 0, bx, by, bz)] = pop[ 2];
        gb.X_0[idxPopX(ty, tz, 1, bx, by, bz)] = pop[ 8];
        gb.X_0[idxPopX(ty, tz, 2, bx, by, bz)] = pop[10];
        gb.X_0[idxPopX(ty, tz, 3, bx, by, bz)] = pop[14];
        gb.X_0[idxPopX(ty, tz, 4, bx, by, bz)] = pop[16];
    } else if (tx == BLOCK_NX - 1) {                 // leste: cx = +1
        gb.X_1[idxPopX(ty, tz, 0, bx, by, bz)] = pop[ 1];
        gb.X_1[idxPopX(ty, tz, 1, bx, by, bz)] = pop[ 7];
        gb.X_1[idxPopX(ty, tz, 2, bx, by, bz)] = pop[ 9];
        gb.X_1[idxPopX(ty, tz, 3, bx, by, bz)] = pop[13];
        gb.X_1[idxPopX(ty, tz, 4, bx, by, bz)] = pop[15];
    }

    if (ty == 0) {                                   // sul: cy = -1
        gb.Y_0[idxPopY(tx, tz, 0, bx, by, bz)] = pop[ 4];
        gb.Y_0[idxPopY(tx, tz, 1, bx, by, bz)] = pop[ 8];
        gb.Y_0[idxPopY(tx, tz, 2, bx, by, bz)] = pop[12];
        gb.Y_0[idxPopY(tx, tz, 3, bx, by, bz)] = pop[13];
        gb.Y_0[idxPopY(tx, tz, 4, bx, by, bz)] = pop[18];
    } else if (ty == BLOCK_NY - 1) {                 // norte: cy = +1
        gb.Y_1[idxPopY(tx, tz, 0, bx, by, bz)] = pop[ 3];
        gb.Y_1[idxPopY(tx, tz, 1, bx, by, bz)] = pop[ 7];
        gb.Y_1[idxPopY(tx, tz, 2, bx, by, bz)] = pop[11];
        gb.Y_1[idxPopY(tx, tz, 3, bx, by, bz)] = pop[14];
        gb.Y_1[idxPopY(tx, tz, 4, bx, by, bz)] = pop[17];
    }

    if (tz == 0) {                                   // tras: cz = -1
        gb.Z_0[idxPopZ(tx, ty, 0, bx, by, bz)] = pop[ 6];
        gb.Z_0[idxPopZ(tx, ty, 1, bx, by, bz)] = pop[10];
        gb.Z_0[idxPopZ(tx, ty, 2, bx, by, bz)] = pop[12];
        gb.Z_0[idxPopZ(tx, ty, 3, bx, by, bz)] = pop[15];
        gb.Z_0[idxPopZ(tx, ty, 4, bx, by, bz)] = pop[17];
    } else if (tz == BLOCK_NZ - 1) {                 // frente: cz = +1
        gb.Z_1[idxPopZ(tx, ty, 0, bx, by, bz)] = pop[ 5];
        gb.Z_1[idxPopZ(tx, ty, 1, bx, by, bz)] = pop[ 9];
        gb.Z_1[idxPopZ(tx, ty, 2, bx, by, bz)] = pop[11];
        gb.Z_1[idxPopZ(tx, ty, 3, bx, by, bz)] = pop[16];
        gb.Z_1[idxPopZ(tx, ty, 4, bx, by, bz)] = pop[18];
    }
}

// ---------------------------------------------------------------------------
//  ghostLoad: PULL, sobrescrevendo o que o wraparound da shared trouxe errado.
// ---------------------------------------------------------------------------
//  Le do bloco vizinho, na posicao tangencial do no de ORIGEM. Quando essa
//  posicao da a volta (ty==0 -> tym1 == BLOCK_NY-1), a origem esta no bloco
//  diagonal: por isso o indice de bloco tambem se desloca (byW/byE/...).

__device__ __forceinline__
void ghostLoad(const GhostBuffers &gb, dfloat *pop,
               int tx, int ty, int tz, int bx, int by, int bz)
{
    const int txm1 = (tx - 1 + BLOCK_NX) % BLOCK_NX;
    const int txp1 = (tx + 1) % BLOCK_NX;
    const int tym1 = (ty - 1 + BLOCK_NY) % BLOCK_NY;
    const int typ1 = (ty + 1) % BLOCK_NY;
    const int tzm1 = (tz - 1 + BLOCK_NZ) % BLOCK_NZ;
    const int tzp1 = (tz + 1) % BLOCK_NZ;

    const int bxm1 = (bx - 1 + NUM_BLOCK_X) % NUM_BLOCK_X;
    const int bxp1 = (bx + 1) % NUM_BLOCK_X;
    const int bym1 = (by - 1 + NUM_BLOCK_Y) % NUM_BLOCK_Y;
    const int byp1 = (by + 1) % NUM_BLOCK_Y;
    const int bzm1 = (bz - 1 + NUM_BLOCK_Z) % NUM_BLOCK_Z;
    const int bzp1 = (bz + 1) % NUM_BLOCK_Z;

    //  bloco de origem quando o indice tangencial da a volta
    const int bxW = (tx == 0) ? bxm1 : bx;              // origem em tx-1
    const int bxE = (tx == BLOCK_NX - 1) ? bxp1 : bx;   // origem em tx+1
    const int byW = (ty == 0) ? bym1 : by;
    const int byE = (ty == BLOCK_NY - 1) ? byp1 : by;
    const int bzW = (tz == 0) ? bzm1 : bz;
    const int bzE = (tz == BLOCK_NZ - 1) ? bzp1 : bz;

    if (tx == 0) {                       // precisa das cx=+1, vindas de bxm1
        pop[ 1] = gb.X_1[idxPopX(ty,   tz,   0, bxm1, by,  bz )];
        pop[ 7] = gb.X_1[idxPopX(tym1, tz,   1, bxm1, byW, bz )];
        pop[ 9] = gb.X_1[idxPopX(ty,   tzm1, 2, bxm1, by,  bzW)];
        pop[13] = gb.X_1[idxPopX(typ1, tz,   3, bxm1, byE, bz )];
        pop[15] = gb.X_1[idxPopX(ty,   tzp1, 4, bxm1, by,  bzE)];
    } else if (tx == BLOCK_NX - 1) {     // precisa das cx=-1, vindas de bxp1
        pop[ 2] = gb.X_0[idxPopX(ty,   tz,   0, bxp1, by,  bz )];
        pop[ 8] = gb.X_0[idxPopX(typ1, tz,   1, bxp1, byE, bz )];
        pop[10] = gb.X_0[idxPopX(ty,   tzp1, 2, bxp1, by,  bzE)];
        pop[14] = gb.X_0[idxPopX(tym1, tz,   3, bxp1, byW, bz )];
        pop[16] = gb.X_0[idxPopX(ty,   tzm1, 4, bxp1, by,  bzW)];
    }

    if (ty == 0) {                       // precisa das cy=+1, vindas de bym1
        pop[ 3] = gb.Y_1[idxPopY(tx,   tz,   0, bx,  bym1, bz )];
        pop[ 7] = gb.Y_1[idxPopY(txm1, tz,   1, bxW, bym1, bz )];
        pop[11] = gb.Y_1[idxPopY(tx,   tzm1, 2, bx,  bym1, bzW)];
        pop[14] = gb.Y_1[idxPopY(txp1, tz,   3, bxE, bym1, bz )];
        pop[17] = gb.Y_1[idxPopY(tx,   tzp1, 4, bx,  bym1, bzE)];
    } else if (ty == BLOCK_NY - 1) {     // precisa das cy=-1, vindas de byp1
        pop[ 4] = gb.Y_0[idxPopY(tx,   tz,   0, bx,  byp1, bz )];
        pop[ 8] = gb.Y_0[idxPopY(txp1, tz,   1, bxE, byp1, bz )];
        pop[12] = gb.Y_0[idxPopY(tx,   tzp1, 2, bx,  byp1, bzE)];
        pop[13] = gb.Y_0[idxPopY(txm1, tz,   3, bxW, byp1, bz )];
        pop[18] = gb.Y_0[idxPopY(tx,   tzm1, 4, bx,  byp1, bzW)];
    }

    if (tz == 0) {                       // precisa das cz=+1, vindas de bzm1
        pop[ 5] = gb.Z_1[idxPopZ(tx,   ty,   0, bx,  by,  bzm1)];
        pop[ 9] = gb.Z_1[idxPopZ(txm1, ty,   1, bxW, by,  bzm1)];
        pop[11] = gb.Z_1[idxPopZ(tx,   tym1, 2, bx,  byW, bzm1)];
        pop[16] = gb.Z_1[idxPopZ(txp1, ty,   3, bxE, by,  bzm1)];
        pop[18] = gb.Z_1[idxPopZ(tx,   typ1, 4, bx,  byE, bzm1)];
    } else if (tz == BLOCK_NZ - 1) {     // precisa das cz=-1, vindas de bzp1
        pop[ 6] = gb.Z_0[idxPopZ(tx,   ty,   0, bx,  by,  bzp1)];
        pop[10] = gb.Z_0[idxPopZ(txp1, ty,   1, bxE, by,  bzp1)];
        pop[12] = gb.Z_0[idxPopZ(tx,   typ1, 2, bx,  byE, bzp1)];
        pop[15] = gb.Z_0[idxPopZ(txm1, ty,   3, bxW, by,  bzp1)];
        pop[17] = gb.Z_0[idxPopZ(tx,   tym1, 4, bx,  byW, bzp1)];
    }
}

// ---------------------------------------------------------------------------
//  Campos iniciais
// ---------------------------------------------------------------------------

//  Alem de rho e u, o estado inicial carrega os 6 momentos de 2a ordem,
//  ja com a parte de nao-equilibrio: m_ab = u_a u_b + NEQ_SCALE * S_ab.
struct MacroState {
    dfloat rho = RHO_0, ux = 0, uy = 0, uz = 0;
    dfloat mxx = 0, mxy = 0, mxz = 0, myy = 0, myz = 0, mzz = 0;
};

enum InitCase { INIT_UNIFORM = 0, INIT_SHEAR = 1, INIT_TAYLOR_GREEN = 2 };

__host__ __device__ __forceinline__
MacroState initField(int x, int y, int z, int whichCase, dfloat amp)
{
    MacroState s;
    dfloat Sxx = 0, Sxy = 0, Sxz = 0, Syy = 0, Syz = 0, Szz = 0;

    if (whichCase == INIT_UNIFORM) {
        s.ux = amp;                       // campo uniforme -> S = 0

    } else if (whichCase == INIT_SHEAR) {
        const dfloat k = (dfloat)(2.0 * M_PI) / (dfloat)NY;
        s.ux = amp * COS(k * y);
        Sxy = -0.5f * amp * k * SIN(k * y);            // = (du_x/dy)/2

    } else {  // Taylor-Green, Eq. (17), com L = N/(2*pi) => k = 1/L
        const dfloat k = (dfloat)(2.0 * M_PI) / (dfloat)NX;
        const dfloat sx = SIN(k * x), cx = COS(k * x);
        const dfloat sy = SIN(k * y), cy = COS(k * y);
        const dfloat sz = SIN(k * z), cz = COS(k * z);

        s.ux =  amp * sx * cy * cz;
        s.uy = -amp * cx * sy * cz;
        s.uz =  0;

        //  gradientes analiticos (nada de diferencas finitas na condicao inicial)
        Sxx =  amp * k * cx * cy * cz;                  // du/dx
        Syy = -amp * k * cx * cy * cz;                  // dv/dy
        Szz =  0;
        Sxy =  0;      // (du/dy + dv/dx)/2 = (-Uk sx sy cz + Uk sx sy cz)/2 = 0
        Sxz = -0.5f * amp * k * sx * cy * sz;           // (du/dz + dw/dx)/2
        Syz =  0.5f * amp * k * cx * sy * sz;           // (dv/dz + dw/dy)/2

        const dfloat p = (RHO_0 * amp * amp / 16.0f) *
                         (COS(2 * k * x) + COS(2 * k * y)) * (2 + COS(2 * k * z));
        s.rho = RHO_0 + as2 * p;
    }

    s.mxx = s.ux * s.ux + NEQ_SCALE * Sxx;
    s.mxy = s.ux * s.uy + NEQ_SCALE * Sxy;
    s.mxz = s.ux * s.uz + NEQ_SCALE * Sxz;
    s.myy = s.uy * s.uy + NEQ_SCALE * Syy;
    s.myz = s.uy * s.uz + NEQ_SCALE * Syz;
    s.mzz = s.uz * s.uz + NEQ_SCALE * Szz;
    return s;
}

__global__ void gpuInitMoments(dfloat *fMom, int whichCase, dfloat amp)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x,  by = blockIdx.y,  bz = blockIdx.z;

    const int x = tx + BLOCK_NX * bx;
    const int y = ty + BLOCK_NY * by;
    const int z = tz + BLOCK_NZ * bz;

    const MacroState s = initField(x, y, z, whichCase, amp);

    fMom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)] = s.rho - RHO_0;
    fMom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)] = s.ux * SCALE_U;
    fMom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)] = s.uy * SCALE_U;
    fMom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)] = s.uz * SCALE_U;
    fMom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)] = s.mxx * SCALE_MAA;
    fMom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)] = s.mxy * SCALE_MAB;
    fMom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)] = s.mxz * SCALE_MAB;
    fMom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)] = s.myy * SCALE_MAA;
    fMom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)] = s.myz * SCALE_MAB;
    fMom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)] = s.mzz * SCALE_MAA;
}

//  Preenche o conjunto que sera LIDO no primeiro passo. Sem isto o passo 1
//  leria lixo nas fronteiras dos blocos.
__global__ void gpuInitGhost(const dfloat *fMom, GhostBuffers gb)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x,  by = blockIdx.y,  bz = blockIdx.z;

    const dfloat drho = fMom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)];
    dfloat pop[Q];
    reconstructPops(pop, RHO_0 + drho, drho,
        fMom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)],
        fMom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)],
        fMom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)],
        fMom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)],
        fMom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)],
        fMom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)],
        fMom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)],
        fMom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)],
        fMom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)]);

    ghostSave(gb, pop, tx, ty, tz, bx, by, bz);
}

// ===========================================================================
//  KERNEL PRINCIPAL
// ===========================================================================

__global__ __launch_bounds__(BLOCK_LBM_SIZE)
void gpuMomCollisionStream(dfloat *fMom, GhostBuffers gRead, GhostBuffers gWrite,
                           dfloat fx, dfloat fy, dfloat fz)
{
    const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
    const int bx = blockIdx.x,  by = blockIdx.y,  bz = blockIdx.z;

    __shared__ dfloat s_pop[SPOP_COUNT];

    // ---- 1. momentos de global -------------------------------------------
    dfloat drho     = fMom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)];
    dfloat rhoVar   = RHO_0 + drho;
    dfloat ux_t30   = fMom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)];
    dfloat uy_t30   = fMom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)];
    dfloat uz_t30   = fMom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)];
    dfloat m_xx_t45 = fMom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)];
    dfloat m_xy_t90 = fMom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)];
    dfloat m_xz_t90 = fMom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)];
    dfloat m_yy_t45 = fMom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)];
    dfloat m_yz_t90 = fMom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)];
    dfloat m_zz_t45 = fMom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)];

    // ---- 2. reconstrucao, Eq. (10) ---------------------------------------
    dfloat pop[Q];
    reconstructPops(pop, rhoVar, drho, ux_t30, uy_t30, uz_t30,
                    m_xx_t45, m_xy_t90, m_xz_t90, m_yy_t45, m_yz_t90, m_zz_t45);

    // ---- 3. push para a shared -------------------------------------------
    #pragma unroll
    for (int i = 1; i < Q; ++i)
        s_pop[idxPopBlock(tx, ty, tz, i - 1)] = pop[i];

    __syncthreads();

    // ---- 4. streaming DENTRO do bloco ------------------------------------
    //  Wraparound modular: sem nenhum "if". Os nos de borda pegam valores
    //  ERRADOS aqui de proposito — o ghostLoad logo abaixo os corrige.
    const int xm1 = (tx - 1 + BLOCK_NX) % BLOCK_NX;
    const int xp1 = (tx + 1) % BLOCK_NX;
    const int ym1 = (ty - 1 + BLOCK_NY) % BLOCK_NY;
    const int yp1 = (ty + 1) % BLOCK_NY;
    const int zm1 = (tz - 1 + BLOCK_NZ) % BLOCK_NZ;
    const int zp1 = (tz + 1) % BLOCK_NZ;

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

    // ---- 5. streaming ENTRE blocos ---------------------------------------
    ghostLoad(gRead, pop, tx, ty, tz, bx, by, bz);

    // ---- 6. de volta aos momentos, Eqs. (6)-(8) ---------------------------
    const dfloat popSum = pop[0] + pop[1] + pop[2] + pop[3] + pop[4] + pop[5]
           + pop[6] + pop[7] + pop[8] + pop[9] + pop[10] + pop[11] + pop[12]
           + pop[13] + pop[14] + pop[15] + pop[16] + pop[17] + pop[18];

#if SHIFTED_POP
    drho = popSum;                    // sum g_i JA E drho
#else
    drho = popSum - RHO_0;            // cancelamento catastrofico em FP32
#endif
    rhoVar = RHO_0 + drho;
    const dfloat invRho = 1.0f / rhoVar;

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

#if SHIFTED_POP
    m_xx_t45 = SCALE_MAA * invRho * (Sxx - cs2 * drho);
    m_yy_t45 = SCALE_MAA * invRho * (Syy - cs2 * drho);
    m_zz_t45 = SCALE_MAA * invRho * (Szz - cs2 * drho);
#else
    m_xx_t45 = SCALE_MAA * invRho * Sxx - SCALE_MAA * cs2;
    m_yy_t45 = SCALE_MAA * invRho * Syy - SCALE_MAA * cs2;
    m_zz_t45 = SCALE_MAA * invRho * Szz - SCALE_MAA * cs2;
#endif
    m_xy_t90 = SCALE_MAB * invRho * (pop[7] + pop[8] - pop[13] - pop[14]);
    m_xz_t90 = SCALE_MAB * invRho * (pop[9] + pop[10] - pop[15] - pop[16]);
    m_yz_t90 = SCALE_MAB * invRho * (pop[11] + pop[12] - pop[17] - pop[18]);

    // ---- 7. colisao, Eqs. (13)-(14) --------------------------------------
    constexpr dfloat t_omega     = 1.0f - OMEGA;
    constexpr dfloat omega_d2    = OMEGA * 0.5f;
    constexpr dfloat tt_omega_t3 = as2 * (1.0f - OMEGA * 0.5f);

    //  Eq. (9): a velocidade do equilibrio e ubar = u + F/(2 rho)
    const dfloat ubx_t30 = ux_t30 + 1.5f * invRho * fx;
    const dfloat uby_t30 = uy_t30 + 1.5f * invRho * fy;
    const dfloat ubz_t30 = uz_t30 + 1.5f * invRho * fz;

    //  Eq. (13): rho* u* = rho u + F. Guardamos o momento bruto pos-colisao.
    ux_t30 += as2 * invRho * fx;
    uy_t30 += as2 * invRho * fy;
    uz_t30 += as2 * invRho * fz;

    //  Eq. (14)
    m_xx_t45 = t_omega * m_xx_t45 + omega_d2 * ubx_t30 * ubx_t30
             + tt_omega_t3 * invRho * fx * ubx_t30;
    m_yy_t45 = t_omega * m_yy_t45 + omega_d2 * uby_t30 * uby_t30
             + tt_omega_t3 * invRho * fy * uby_t30;
    m_zz_t45 = t_omega * m_zz_t45 + omega_d2 * ubz_t30 * ubz_t30
             + tt_omega_t3 * invRho * fz * ubz_t30;
    m_xy_t90 = t_omega * m_xy_t90 + OMEGA * ubx_t30 * uby_t30
             + tt_omega_t3 * invRho * (fx * uby_t30 + fy * ubx_t30);
    m_xz_t90 = t_omega * m_xz_t90 + OMEGA * ubx_t30 * ubz_t30
             + tt_omega_t3 * invRho * (fx * ubz_t30 + fz * ubx_t30);
    m_yz_t90 = t_omega * m_yz_t90 + OMEGA * uby_t30 * ubz_t30
             + tt_omega_t3 * invRho * (fy * ubz_t30 + fz * uby_t30);

    // ---- 8. grava momentos ------------------------------------------------
    fMom[idxMom(tx, ty, tz, M_RHO_INDEX, bx, by, bz)] = drho;
    fMom[idxMom(tx, ty, tz, M_UX_INDEX,  bx, by, bz)] = ux_t30;
    fMom[idxMom(tx, ty, tz, M_UY_INDEX,  bx, by, bz)] = uy_t30;
    fMom[idxMom(tx, ty, tz, M_UZ_INDEX,  bx, by, bz)] = uz_t30;
    fMom[idxMom(tx, ty, tz, M_MXX_INDEX, bx, by, bz)] = m_xx_t45;
    fMom[idxMom(tx, ty, tz, M_MXY_INDEX, bx, by, bz)] = m_xy_t90;
    fMom[idxMom(tx, ty, tz, M_MXZ_INDEX, bx, by, bz)] = m_xz_t90;
    fMom[idxMom(tx, ty, tz, M_MYY_INDEX, bx, by, bz)] = m_yy_t45;
    fMom[idxMom(tx, ty, tz, M_MYZ_INDEX, bx, by, bz)] = m_yz_t90;
    fMom[idxMom(tx, ty, tz, M_MZZ_INDEX, bx, by, bz)] = m_zz_t45;

    // ---- 9. reconstroi as populacoes POS-COLISAO e empurra para as faces --
    //  Nao reaproveitamos as populacoes do passo 3: aquelas eram pre-colisao.
    //  Trocar banda por aritmetica, de novo — a filosofia do MR-LBM inteiro.
    if (tx == 0 || tx == BLOCK_NX - 1 || ty == 0 || ty == BLOCK_NY - 1 ||
        tz == 0 || tz == BLOCK_NZ - 1) {
        reconstructPops(pop, rhoVar, drho, ux_t30, uy_t30, uz_t30,
                        m_xx_t45, m_xy_t90, m_xz_t90, m_yy_t45, m_yz_t90, m_zz_t45);
        ghostSave(gWrite, pop, tx, ty, tz, bx, by, bz);
    }
}

// ===========================================================================
//  Host
// ===========================================================================

struct Sim {
    dfloat *fMom = nullptr;
    GhostBuffers gA, gB;         // conjunto de leitura / de escrita
    std::vector<dfloat> h;
    dfloat fx = 0, fy = 0, fz = 0;

    static void allocGhost(GhostBuffers &g) {
        HIP_CHECK(hipMalloc(&g.X_0, GHOST_X_SIZE * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.X_1, GHOST_X_SIZE * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Y_0, GHOST_Y_SIZE * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Y_1, GHOST_Y_SIZE * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Z_0, GHOST_Z_SIZE * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Z_1, GHOST_Z_SIZE * sizeof(dfloat)));
    }
    static void freeGhost(GhostBuffers &g) {
        (void)hipFree(g.X_0); (void)hipFree(g.X_1); (void)hipFree(g.Y_0);
        (void)hipFree(g.Y_1); (void)hipFree(g.Z_0); (void)hipFree(g.Z_1);
    }

    Sim() : h(MOM_SIZE) {
        HIP_CHECK(hipMalloc(&fMom, MOM_SIZE * sizeof(dfloat)));
        allocGhost(gA);
        allocGhost(gB);
    }
    ~Sim() { (void)hipFree(fMom); freeGhost(gA); freeGhost(gB); }

    dim3 grid()    const { return dim3(NUM_BLOCK_X, NUM_BLOCK_Y, NUM_BLOCK_Z); }
    dim3 threads() const { return dim3(BLOCK_NX, BLOCK_NY, BLOCK_NZ); }

    void init(int whichCase, dfloat amp = U_REF) {
        gpuInitMoments<<<grid(), threads()>>>(fMom, whichCase, amp);
        HIP_CHECK(hipGetLastError());
        //  gA sera o primeiro conjunto lido: preenche-lo e obrigatorio.
        gpuInitGhost<<<grid(), threads()>>>(fMom, gA);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
    }

    void run(int steps) {
        for (int t = 0; t < steps; ++t) {
            gpuMomCollisionStream<<<grid(), threads()>>>(fMom, gA, gB, fx, fy, fz);
            std::swap(gA, gB);       // troca de ponteiros: o fator 2 da Eq. (16)
        }
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
    }

    void download() {
        HIP_CHECK(hipMemcpy(h.data(), fMom, MOM_SIZE * sizeof(dfloat),
                            hipMemcpyDeviceToHost));
    }

    MacroState at(int x, int y, int z) const {
        MacroState s;
        s.rho = RHO_0 + h[idxMomGlobal(x, y, z, M_RHO_INDEX)];
        s.ux  = h[idxMomGlobal(x, y, z, M_UX_INDEX)] / SCALE_U;
        s.uy  = h[idxMomGlobal(x, y, z, M_UY_INDEX)] / SCALE_U;
        s.uz  = h[idxMomGlobal(x, y, z, M_UZ_INDEX)] / SCALE_U;
        return s;
    }
};

struct Totals { double mass, px, py, pz, pabs; };

static Totals totals(const Sim &s)
{
    Totals t = {0, 0, 0, 0, 0};
    for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
    for (int x = 0; x < NX; ++x) {
        const MacroState m = s.at(x, y, z);
        t.mass += m.rho;
        t.px += m.rho * m.ux;  t.py += m.rho * m.uy;  t.pz += m.rho * m.uz;
        t.pabs += m.rho * (fabs(m.ux) + fabs(m.uy) + fabs(m.uz));
    }
    return t;
}

// ---------------------------------------------------------------------------

static bool testUniform(Sim &sim, int steps)
{
    sim.init(INIT_UNIFORM);
    sim.run(steps);
    sim.download();

    double eRho = 0, eU = 0;
    for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
    for (int x = 0; x < NX; ++x) {
        const MacroState m = sim.at(x, y, z);
        eRho = fmax(eRho, fabs(m.rho - RHO_0));
        eU   = fmax(eU, fmax(fabs(m.ux - U_REF), fmax(fabs(m.uy), fabs(m.uz))));
    }
    printf("  apos %d passos: max|rho-1| = %.3e   max|u-u0| = %.3e\n",
           steps, eRho, eU);
    return eRho < 1e-5 && eU < 1e-5;
}

static bool testConservation(Sim &sim, int steps)
{
    sim.init(INIT_TAYLOR_GREEN);
    sim.download();
    const Totals t0 = totals(sim);

    //  |dP| sozinho nao diz nada: normalizamos pela escala do campo, senao
    //  nao ha limiar possivel. dP DEVE ser exatamente zero analiticamente.
    printf("      passos     |dmassa|/massa      |dP|/|P|_escala\n");
    int done = 0;
    double dMass = 0, dP = 0;
    for (int chk : {steps / 8, steps / 4, steps / 2, steps}) {
        sim.run(chk - done);
        done = chk;
        sim.download();
        const Totals t = totals(sim);
        dMass = fabs(t.mass - t0.mass) / fabs(t0.mass);
        dP = (fabs(t.px - t0.px) + fabs(t.py - t0.py) + fabs(t.pz - t0.pz))
             / t0.pabs;
        printf("      %6d     %.3e         %.3e\n", done, dMass, dP);
    }
    return dMass < 1e-5 && dP < 1e-8;
}

static double shearAmplitude(const Sim &s)
{
    const double k = 2.0 * M_PI / NY;
    double acc = 0.0;
    for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
    for (int x = 0; x < NX; ++x)
        acc += s.at(x, y, z).ux * cos(k * y);
    return 2.0 * acc / (NX * NY * NZ);
}

static double shearNuError(Sim &sim, int steps, dfloat amp)
{
    const double k = 2.0 * M_PI / NY;
    sim.init(INIT_SHEAR, amp);
    sim.download();
    const double a0 = shearAmplitude(sim);
    sim.run(steps);
    sim.download();
    const double a1 = shearAmplitude(sim);
    const double nuMeasured = log(a0 / a1) / (k * k * steps);
    return fabs(nuMeasured - VISC) / VISC;
}

static bool testShearWave(Sim &sim, int steps)
{
    const double k = 2.0 * M_PI / NY;
    const double err = shearNuError(sim, steps, U_REF);
    printf("  nu medido/alvo: erro %.3f%%   (omega %.4f, tau %.4f, k^2 %.4f)\n",
           100.0 * err, OMEGA, TAU, k * k);
    return err < 0.10;
}

static bool testBodyForce(Sim &sim, int steps)
{
    constexpr dfloat F = 1e-5;
    sim.init(INIT_UNIFORM, 0.0f);
    sim.fx = F; sim.fy = 0; sim.fz = 0;
    sim.run(steps);
    sim.download();
    sim.fx = 0;

    const double expected = (double)F * steps / RHO_0;
    double worst = 0.0, worstRho = 0.0;
    for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
    for (int x = 0; x < NX; ++x) {
        const MacroState m = sim.at(x, y, z);
        worst = fmax(worst, fabs(m.ux - expected));
        worstRho = fmax(worstRho, fabs(m.rho - RHO_0));
    }
    printf("  u apos %d passos: %.9f   esperado F*T/rho = %.9f\n",
           steps, sim.at(0, 0, 0).ux, expected);
    printf("  erro relativo = %.3e     max|rho-1| = %.3e\n",
           worst / expected, worstRho);
    return worst / expected < 1e-4;
}

static bool testPrecisionSweep(Sim &sim, int steps)
{
    const dfloat amps[] = { 1e-2f, 1e-3f, 1e-4f, 1e-5f, 1e-6f };
    printf("    amplitude    erro em nu\n");
    double worstSmall = 0.0;
    for (dfloat a : amps) {
        const double err = shearNuError(sim, steps, a);
        printf("    %8.0e     %8.3f%%\n", (double)a, 100.0 * err);
        if (a <= 1e-4f) worstSmall = fmax(worstSmall, err);
    }
    return worstSmall < 0.10;
}


// ===========================================================================
//  ETAPA 4: diagnosticos do Taylor-Green
// ===========================================================================
//
//  Normalizacao (a mesma do artigo, Fig. 3):
//      E* = Ek/U^2   com  Ek = (1/(rho0 N^3)) sum rho u.u/2      -> E*(0) = 1/8
//      t* = t U / L  com  L = N/(2 pi)
//      eps* = -dE*/dt*                                            (Eq. 18)
//
//  Calculamos eps de DUAS formas independentes:
//    (a) derivada temporal da energia  -> dissipacao TOTAL;
//    (b) enstrofia:  eps = nu <omega.omega>  -> dissipacao viscosa RESOLVIDA.
//
//  Em t=0 as duas tem de coincidir, e ha resposta analitica para conferir:
//  para o TGV, <omega^2>(0) = 0.75 U^2 k^2, logo eps*(0) = 0.75/Re.
//  Depois elas divergem, e a diferenca NAO e bug: e a fracao da dissipacao
//  que vem de escalas nao resolvidas (dissipacao numerica) em vez da
//  viscosidade fisica. Medido aqui: em N=128 a enstrofia captura ~65% do
//  total; em N=64, ~37%. O total quase nao muda com a malha — quem muda e o
//  mecanismo. Usamos diferencas centrais de 4a ordem porque as de 2a ordem
//  subestimam <omega^2> em mais 14-19% (medido).

struct Diag { double Estar, epsEnst; };

static Diag diagnostics(const Sim &s)
{
    auto U = [&](int x, int y, int z) {
        return s.at((x + NX) % NX, (y + NY) % NY, (z + NZ) % NZ);
    };

    double ek = 0.0, ens = 0.0;
    for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
    for (int x = 0; x < NX; ++x) {
        const MacroState m = U(x, y, z);
        ek += m.rho * (m.ux * m.ux + m.uy * m.uy + m.uz * m.uz) * 0.5;

        //  vorticidade por diferenca central (malha periodica)
        //  du_comp/dx_dir por diferenca central de 4a ordem, malha periodica
        auto d4 = [&](int dx, int dy, int dz, int comp) {
            auto g = [&](int s) {
                const MacroState q = U(x + s * dx, y + s * dy, z + s * dz);
                return comp == 0 ? q.ux : (comp == 1 ? q.uy : q.uz);
            };
            return (-g(2) + 8.0 * g(1) - 8.0 * g(-1) + g(-2)) / 12.0;
        };
        const double wx = d4(0, 1, 0, 2) - d4(0, 0, 1, 1);   // dw/dy - dv/dz
        const double wy = d4(0, 0, 1, 0) - d4(1, 0, 0, 2);   // du/dz - dw/dx
        const double wz = d4(1, 0, 0, 1) - d4(0, 1, 0, 0);   // dv/dx - du/dy
        ens += wx * wx + wy * wy + wz * wz;
    }

    const double n3 = (double)NX * NY * NZ;
    Diag d;
    d.Estar   = (ek / (RHO_0 * n3)) / (U_REF * U_REF);
    d.epsEnst = VISC * (ens / n3) * L_REF / (U_REF * U_REF * U_REF);
    return d;
}

//  Taylor-Green ate t* = tStarMax, amostrando "samples" vezes.
static void runTGV(Sim &sim, double tStarMax, int samples)
{
    const double stepsPerTStar = L_REF / U_REF;
    const int totalSteps = (int)(tStarMax * stepsPerTStar + 0.5);
    const int every = totalSteps / samples;

    printf("# Taylor-Green  N = %d   Re = %g   U = %g   L = %.4f\n",
           NX, (double)CFG_RE, (double)U_REF, (double)L_REF);
    printf("# nu = %.6e   tau = %.6f   omega = %.6f   Ma = %.4f\n",
           (double)VISC, (double)TAU, (double)OMEGA, U_REF * sqrt(as2));
    printf("# %d passos ate t* = %g, amostra a cada %d passos\n",
           totalSteps, tStarMax, every);
    printf("#\n#   t*         E*          eps*(dE/dt)   eps*(enstrofia)\n");

    sim.init(INIT_TAYLOR_GREEN, U_REF);

    std::vector<double> ts, Es, epsEns;
    for (int n = 0; n <= samples; ++n) {
        if (n) sim.run(every);
        sim.download();
        const Diag d = diagnostics(sim);
        ts.push_back(n * every / stepsPerTStar);
        Es.push_back(d.Estar);
        epsEns.push_back(d.epsEnst);
    }

    //  eps por diferenca central em t*; extremos por diferenca lateral
    double peakEps = 0, peakT = 0, peakEns = 0, peakEnsT = 0;
    for (size_t n = 0; n < ts.size(); ++n) {
        double eps;
        if (n == 0)                  eps = -(Es[1] - Es[0]) / (ts[1] - ts[0]);
        else if (n == ts.size() - 1) eps = -(Es[n] - Es[n - 1]) / (ts[n] - ts[n - 1]);
        else                         eps = -(Es[n + 1] - Es[n - 1]) / (ts[n + 1] - ts[n - 1]);

        printf("  %7.4f   %.8f   %.8f   %.8f\n", ts[n], Es[n], eps, epsEns[n]);
        if (eps > peakEps)         { peakEps = eps;         peakT = ts[n]; }
        if (epsEns[n] > peakEns)   { peakEns = epsEns[n];   peakEnsT = ts[n]; }
    }

    //  Referencia da literatura para TGV Re=1600 (Brachet et al. 1983;
    //  van Rees et al. 2011; Wang et al. 2013 — o mesmo Wang citado no artigo):
    //  pico de dissipacao ~0.0125 em t* ~9.0, obtido com metodo espectral.
    printf("#\n# pico eps*(dE/dt)     = %.5f  em t* = %.2f   "
           "(referencia espectral: ~0.0125 em t* ~9.0)\n", peakEps, peakT);
    printf("# pico eps*(enstrofia) = %.5f  em t* = %.2f\n", peakEns, peakEnsT);
    printf("# E*(0) = %.6f   (analitico 0.125)\n", Es[0]);
}


// ===========================================================================
//  ETAPA 5: desempenho
// ===========================================================================
//
//  TRAFEGO POR PASSO (a origem de tudo na secao 5 do artigo)
//  Por bloco, por passo:
//     momentos  : 10*V lidos + 10*V escritos          = 20*V
//     interfaces: 10*S lidos + 10*S escritos          = 20*S = 4*QF*S
//  com V = Bx*By*Bz e S = BxBy + BxBz + ByBz.
//  Por no:  2*NUMBER_MOMENTS + 4*QF*S/V  escalares.
//  Em 8x8x8 isso da 27.5 escalares = 110 B por no por passo.
//
//  Note a diferenca em relacao a Eq. (16): la o que se conta e memoria
//  ALOCADA (10 + 4*QF*S/V = 17.5); aqui e trafego, e os momentos entram duas
//  vezes (leitura + escrita). As interfaces coincidem por acaso: alocamos dois
//  conjuntos e por passo lemos um e escrevemos o outro.

constexpr double TRAFFIC_PER_NODE =
      2.0 * NUMBER_MOMENTS
    + 4.0 * QF * (double)(BLOCK_NX * BLOCK_NY + BLOCK_NX * BLOCK_NZ
                        + BLOCK_NY * BLOCK_NZ) / (double)BLOCK_LBM_SIZE;

static void benchmark(Sim &sim, int steps)
{
    sim.init(INIT_TAYLOR_GREEN, U_REF);
    sim.run(50);                             // aquecimento: clocks e caches

    hipEvent_t t0, t1;
    HIP_CHECK(hipEventCreate(&t0));
    HIP_CHECK(hipEventCreate(&t1));
    HIP_CHECK(hipEventRecord(t0));
    sim.run(steps);
    HIP_CHECK(hipEventRecord(t1));
    HIP_CHECK(hipEventSynchronize(t1));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, t0, t1));

    const double nodes  = (double)NX * NY * NZ;
    const double mlups  = nodes * steps / (ms * 1000.0);
    const double gbs    = mlups * TRAFFIC_PER_NODE * sizeof(dfloat) / 1000.0;

    //  Working set: o que precisa caber no cache para o trafego nao ir a VRAM
    const size_t ghost = 2 * (2 * GHOST_X_SIZE + 2 * GHOST_Y_SIZE + 2 * GHOST_Z_SIZE);
    const double wsMB  = (MOM_SIZE + ghost) * sizeof(dfloat) / 1048576.0;

    //  sanidade: o resultado ainda e um numero?
    sim.download();
    const Diag d = diagnostics(sim);

    char label[32];
    snprintf(label, sizeof label, "%dx%dx%d", BLOCK_NX, BLOCK_NY, BLOCK_NZ);
    printf("%-10s  %6d  %8.1f  %7.1f  %8.1f  %7.2f  %s\n",
           label, BLOCK_LBM_SIZE,
           mlups, (double)(TRAFFIC_PER_NODE * sizeof(dfloat)), gbs, wsMB,
           (d.Estar > 0.0 && d.Estar < 1.0) ? "ok" : "DIVERGIU");
    HIP_CHECK(hipEventDestroy(t0));
    HIP_CHECK(hipEventDestroy(t1));
}

static void benchHeader()
{
    hipDeviceProp_t p;
    HIP_CHECK(hipGetDeviceProperties(&p, 0));
    //  NAO calculamos o pico a partir de p.memoryClockRate: para GDDR6 o HIP
    //  reporta um clock que nao carrega o multiplicador de taxa de dados (aqui
    //  1124 MHz, que daria 54 GB/s — absurdo). Use o datasheet da placa:
    //  RX 6750 XT = 192 bit @ 18 Gbps = 432 GB/s, mais 96 MB de Infinity Cache.
    printf("# %s (%s)  %d CUs, bus %d bit\n",
           p.name, p.gcnArchName, p.multiProcessorCount, p.memoryBusWidth);
    printf("# dominio %dx%dx%d = %.1f M nos   |   populacoes %s\n",
           NX, NY, NZ, NX * (double)NY * NZ / 1e6,
           SHIFTED_POP ? "shiftadas" : "nao shiftadas");
    printf("#\n#     bloco    thr    MLUPS   B/no/passo   GB/s   ws(MB)  estado\n");
}

// ---------------------------------------------------------------------------
//  Dump para diffar DECOMPOSICOES diferentes do MESMO problema fisico.
//  Se a etapa 3 estiver correta, ela e invisivel: 1 bloco de 8^3 e 8 blocos
//  de 4^3 tem de produzir a mesma saida.
// ---------------------------------------------------------------------------

static void dumpProfile(Sim &sim, int steps)
{
    sim.init(INIT_TAYLOR_GREEN);
    sim.run(steps);
    sim.download();
    for (int z = 0; z < NZ; ++z)
    for (int y = 0; y < NY; ++y)
    for (int x = 0; x < NX; ++x) {
        const MacroState m = sim.at(x, y, z);
        printf("%2d %2d %2d % .8e % .8e % .8e % .8e\n",
               x, y, z, m.rho, m.ux, m.uy, m.uz);
    }
}

// ---------------------------------------------------------------------------

int main(int argc, char **argv)
{
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));

    const size_t ghostScalars = 2 * (2 * GHOST_X_SIZE + 2 * GHOST_Y_SIZE +
                                     2 * GHOST_Z_SIZE);
    const double M = (double)(MOM_SIZE + ghostScalars) / (NX * NY * NZ);

    Sim sim;

    if (argc > 1 && argv[1][0] == 'b') {          // "bench [passos] [-q]"
        if (argc < 4) benchHeader();               // -q = so a linha de dados
        benchmark(sim, argc > 2 ? atoi(argv[2]) : 200);
        return 0;
    }
    if (argc > 1 && argv[1][0] == 't') {          // "tgv"
        runTGV(sim, argc > 2 ? atof(argv[2]) : 20.0, argc > 3 ? atoi(argv[3]) : 80);
        return 0;
    }
    if (argc > 1 && argv[1][0] == 'p') {
        dumpProfile(sim, argc > 2 ? atoi(argv[2]) : 200);
        return 0;
    }

    printf("GPU: %s (%s)\n", prop.name, prop.gcnArchName);
    printf("dominio %dx%dx%d = %d blocos de %dx%dx%d  |  shared %.1f KB\n",
           NX, NY, NZ, NUM_BLOCK, BLOCK_NX, BLOCK_NY, BLOCK_NZ,
           SPOP_COUNT * sizeof(dfloat) / 1024.0);
    printf("momentos %.2f MB + ghosts %.2f MB  ->  M = %.2f escalares/no (Eq. 16)\n",
           MOM_SIZE * sizeof(dfloat) / 1048576.0,
           ghostScalars * sizeof(dfloat) / 1048576.0, M);
    printf("populacoes: %s\n\n", SHIFTED_POP ? "shiftadas" : "NAO shiftadas");

    int fails = 0;
    printf("[A] escoamento uniforme (solucao estacionaria exata)\n");
    if (!testUniform(sim, 1000)) { printf("  FALHOU\n"); ++fails; }

    printf("\n[B] conservacao de massa e momento (Taylor-Green)\n");
    if (!testConservation(sim, 1000)) { printf("  FALHOU\n"); ++fails; }

    printf("\n[C] decaimento de onda de cisalhamento (mede nu)\n");
    if (!testShearWave(sim, 200)) { printf("  FALHOU\n"); ++fails; }

    printf("\n[D] forca de corpo: aceleracao uniforme exata\n");
    if (!testBodyForce(sim, 1000)) { printf("  FALHOU\n"); ++fails; }

    printf("\n[E] varredura de amplitude (precisao FP32)\n");
    if (!testPrecisionSweep(sim, 200)) { printf("  FALHOU\n"); ++fails; }

    printf(fails ? "\n%d teste(s) falharam.\n" : "\nEtapa 3 OK.\n", fails);
    return fails ? 1 : 0;
}
