#ifndef MRLBM_SIMULATION_HPP_
#define MRLBM_SIMULATION_HPP_

#include "core/Check.hpp"
#include "geometry/Geometry.hpp"
#include "solver/Kernel.hpp"
#include <vector>
#include <utility>

struct Simulation
{
    Fields f;
    GhostBuffers gA, gB;

    dim3 grid()    const { return dim3(NUM_BLOCK_X, NUM_BLOCK_Y, NUM_BLOCK_Z); }
    dim3 threads() const { return dim3(BLOCK_SIZE_X, BLOCK_SIZE_Y, BLOCK_SIZE_Z); }

    static void allocGhost(GhostBuffers &g)
    {
        HIP_CHECK(hipMalloc(&g.X_m, GHOST_X_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.X_p, GHOST_X_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Y_m, GHOST_Y_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Y_p, GHOST_Y_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Z_m, GHOST_Z_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&g.Z_p, GHOST_Z_COUNT * sizeof(dfloat)));
    }

    void allocate()
    {
        const size_t nodes = static_cast<size_t>(NX) * NY * NZ;

        HIP_CHECK(hipMalloc(&f.mom,          MOM_COUNT * sizeof(dfloat)));
        HIP_CHECK(hipMalloc(&f.region,       nodes * sizeof(uint8_t)));
        HIP_CHECK(hipMalloc(&f.bulk,         nodes * sizeof(uint8_t)));
        HIP_CHECK(hipMalloc(&f.blockIsSolid, NUM_BLOCKS * sizeof(uint8_t)));
        HIP_CHECK(hipMalloc(&f.blockIsBulk,  NUM_BLOCKS * sizeof(uint8_t)));

        allocGhost(gA);
        allocGhost(gB);
    }

    void setGeometry(const std::vector<uint8_t> &region)
    {
        setGeometry(region, std::vector<dfloat>(3 * 256, 0.0));
    }

    void setGeometry(const std::vector<uint8_t> &region, const std::vector<dfloat> &regionVelocity)
    {
        const size_t nodes = NODE_COUNT;

        std::vector<uint8_t> bulk(nodes);
        std::vector<uint8_t> blockSolid(NUM_BLOCKS);
        std::vector<uint8_t> blockBulk(NUM_BLOCKS);

        setRegionVelocity(regionVelocity.data());

        initBulk(region.data(), bulk.data());
        initBlockIsSolid(region.data(), blockSolid.data());
        initBlockIsBulk(bulk.data(), blockBulk.data());

        HIP_CHECK(hipMemcpy(f.region, region.data(), nodes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(f.bulk, bulk.data(), nodes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(f.blockIsSolid, blockSolid.data(), NUM_BLOCKS, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(f.blockIsBulk, blockBulk.data(), NUM_BLOCKS, hipMemcpyHostToDevice));
    }

    void initialize(const std::vector<float> &field)
    {
        float *d = nullptr;
        HIP_CHECK(hipMalloc(&d, field.size() * sizeof(float)));
        HIP_CHECK(hipMemcpy(d, field.data(), field.size() * sizeof(float),
                            hipMemcpyHostToDevice));

        initField<<<grid(), threads()>>>(f, d);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipFree(d));

        finishInit();
    }

    void initialize(dfloat ux, dfloat uy, dfloat uz)
    {
        initMoments<<<grid(), threads()>>>(f, ux, uy, uz);
        HIP_CHECK(hipGetLastError());

        finishInit();
    }

    void finishInit()
    {
        initGhost<<<grid(), threads()>>>(f, gA);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
    }

    void run(int steps, Force force)
    {
        for (int t = 0; t < steps; ++t) {
            lbmStep<<<grid(), threads()>>>(f, gA, gB, force);
            std::swap(gA, gB);
        }
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
    }

    std::vector<dfloat> moments() const
    {
        std::vector<dfloat> out(MOM_COUNT);
        HIP_CHECK(hipMemcpy(out.data(), f.mom, MOM_COUNT * sizeof(dfloat), hipMemcpyDeviceToHost));
        return out;
    }

    void release()
    {
        HIP_CHECK(hipFree(f.mom));
        HIP_CHECK(hipFree(f.region));
        HIP_CHECK(hipFree(f.bulk));
        HIP_CHECK(hipFree(f.blockIsSolid));
        HIP_CHECK(hipFree(f.blockIsBulk));

        for (GhostBuffers *g : {&gA, &gB}) {
            HIP_CHECK(hipFree(g->X_m)); HIP_CHECK(hipFree(g->X_p));
            HIP_CHECK(hipFree(g->Y_m)); HIP_CHECK(hipFree(g->Y_p));
            HIP_CHECK(hipFree(g->Z_m)); HIP_CHECK(hipFree(g->Z_p));
        }
    }
};

#endif
