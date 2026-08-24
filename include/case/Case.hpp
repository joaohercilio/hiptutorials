#ifndef MRLBM_CASE_HPP_
#define MRLBM_CASE_HPP_

#include "core/Config.hpp"
#include "geometry/Face.hpp"
#include "memory/Fields.hpp"
#include "memory/Index.hpp"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

struct Case
{
    int steps = 0;
    int writeInterval = 0;
    Force force;

    dfloat u0[3] = {0.0, 0.0, 0.0};
    std::vector<float> field;

    std::vector<uint8_t> region;
    std::vector<dfloat> regionVelocity;
    std::vector<std::string> regionNames;
    FaceSpec faces[FACE_COUNT];

    static Case fromConfig(const Config &config)
    {
        setDomain(config.get<int>("nx"), config.get<int>("ny"), config.get<int>("nz"));
        setRelaxation(config.get<dfloat>("tau"));

        Case c;
        c.steps = config.get<int>("nSteps");
        c.writeInterval = config.getOr<int>("writeInterval", 0);

        c.force.x_t30 = SCALE_U * config.getOr<dfloat>("force.x", 0.0);
        c.force.y_t30 = SCALE_U * config.getOr<dfloat>("force.y", 0.0);
        c.force.z_t30 = SCALE_U * config.getOr<dfloat>("force.z", 0.0);

        c.u0[0] = config.getOr<dfloat>("internalField.ux", 0.0);
        c.u0[1] = config.getOr<dfloat>("internalField.uy", 0.0);
        c.u0[2] = config.getOr<dfloat>("internalField.uz", 0.0);

        c.region.assign(NODE_COUNT, REGION_FLUID);
        c.regionVelocity.assign(3 * 256, 0.0);
        c.regionNames.assign(256, std::string{});

        c.loadField(config);
        c.loadGeometry(config);
        c.applyFaces(config);

        return c;
    }

private:
    static void requireSize(const std::filesystem::path &path, size_t expected,
                            const char *key, const char *what)
    {
        const auto actual = std::filesystem::file_size(path);
        if (actual != expected)
            throw std::runtime_error(std::string(key) + ": '" + path.string() + "' has " +
                                     std::to_string(actual) + " bytes, expected " +
                                     std::to_string(expected) + " (" + what + ")");
    }

    void loadField(const Config &config)
    {
        const std::string name = config.getOr<std::string>("initialField", std::string{});
        if (name.empty()) return;

        const auto path = config.caseRoot() / name;
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("initialField: cannot open '" + path.string() + "'");

        const size_t bytes = 4 * NODE_COUNT * sizeof(float);
        requireSize(path, bytes, "initialField", "4*nx*ny*nz float32 values");

        field.resize(4 * NODE_COUNT);
        file.read(reinterpret_cast<char *>(field.data()),
                  static_cast<std::streamsize>(bytes));
    }

    void loadGeometry(const Config &config)
    {
        const std::string name = config.getOr<std::string>("geometryFile", std::string{});
        if (name.empty()) return;

        const auto path = config.caseRoot() / name;
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("geometryFile: cannot open '" + path.string() + "'");

        requireSize(path, NODE_COUNT, "geometryFile", "nx*ny*nz bytes");

        std::vector<uint8_t> voxels(NODE_COUNT);
        file.read(reinterpret_cast<char *>(voxels.data()),
                  static_cast<std::streamsize>(NODE_COUNT));

        for (int z = 0; z < NZ; ++z)
            for (int y = 0; y < NY; ++y)
                for (int x = 0; x < NX; ++x) {
                    const uint8_t v = voxels[(static_cast<size_t>(z) * NY + y) * NX + x];
                    if (v == 0) continue;

                    region[idxScalarGlobal(x, y, z)] = v;
                    if (regionNames[v].empty())
                        regionNames[v] = config.getOr<std::string>(
                            "region." + std::to_string(v), "solid");
                }
    }

    void applyFaces(const Config &config)
    {
        for (int i = 0; i < FACE_COUNT; ++i) {
            const Face face = static_cast<Face>(i);
            const FaceSpec spec =
                config.getOr<FaceSpec>(std::string("boundary.") + faceName(face), FaceSpec{});
            faces[i] = spec;
            if (!spec.isWall()) continue;

            const int axis = faceAxis(face);
            const int n[3] = {NX, NY, NZ};
            const int plane = faceIsMax(face) ? n[axis] - 1 : 0;

            const uint8_t id = static_cast<uint8_t>(200 + i);
            regionNames[id] = faceName(face);
            for (int d = 0; d < 3; ++d)
                regionVelocity[3 * id + d] = SCALE_U * spec.velocity[d];

            for (int a = 0; a < n[(axis + 1) % 3]; ++a)
                for (int b = 0; b < n[(axis + 2) % 3]; ++b) {
                    int p[3];
                    p[axis] = plane;
                    p[(axis + 1) % 3] = a;
                    p[(axis + 2) % 3] = b;

                    region[idxScalarGlobal(p[0], p[1], p[2])] = id;
                }
        }
    }
};

#endif
