#ifndef MRLBM_REPORT_HPP_
#define MRLBM_REPORT_HPP_

#include "case/Case.hpp"
#include "solver/Diagnostics.hpp"

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

class Report
{
public:
    explicit Report(const Case &setup) : setup_(setup) {}

    void banner() const
    {
        const auto row = [](const char *label) -> std::ostream & {
            return std::cout << "  " << std::left << std::setw(16) << label << std::right;
        };

        std::cout << "\n  MR-LBM\n\n";

        row("Domain") << NX << " x " << NY << " x " << NZ << "   ("
                      << std::fixed << std::setprecision(0)
                      << static_cast<double>(NODE_COUNT) << " cells)\n";
        row("Blocks") << NUM_BLOCK_X << " x " << NUM_BLOCK_Y << " x " << NUM_BLOCK_Z
                      << "   (" << BLOCK_SIZE_X << " x " << BLOCK_SIZE_Y << " x "
                      << BLOCK_SIZE_Z << " cells each)\n";
        row("Lattice") << "D3Q19\n";
        row("Precision") << (sizeof(dfloat) == 8 ? "double" : "float") << "\n\n";

        std::cout << std::defaultfloat << std::setprecision(6);
        row("Relaxation") << TAU << "   (nu = " << cs2 * (TAU - 0.5) << ")\n";
        row("Body force") << setup_.force.x_t30 / SCALE_U << "  "
                          << setup_.force.y_t30 / SCALE_U << "  "
                          << setup_.force.z_t30 / SCALE_U << "\n";
        row("Steps") << setup_.steps << "\n\n";

        for (int f = 0; f < FACE_COUNT; ++f) {
            std::cout << "  " << std::left << std::setw(16) << (f == 0 ? "Faces" : "")
                      << std::setw(8) << faceName(static_cast<Face>(f));

            const FaceSpec &spec = setup_.faces[f];
            switch (spec.kind) {
                case FaceSpec::Kind::Periodic: std::cout << "periodic"; break;
                case FaceSpec::Kind::Wall:     std::cout << "wall"; break;
                case FaceSpec::Kind::MovingWall:
                    std::cout << "moving wall  (" << spec.velocity[0] << ", "
                              << spec.velocity[1] << ", " << spec.velocity[2] << ")";
                    break;
            }
            std::cout << "\n" << std::right;
        }
        std::cout << "\n";

        std::vector<size_t> cells(256, 0);
        for (uint8_t r : setup_.region) ++cells[r];
        bool first = true;
        for (size_t r = 0; r < cells.size(); ++r) {
            if (cells[r] == 0) continue;
            const std::string name = r == REGION_FLUID ? "fluid" : setup_.regionNames[r];
            std::cout << "  " << std::left << std::setw(16) << (first ? "Regions" : "")
                      << std::setw(14) << name << std::right << std::setw(12)
                      << std::fixed << std::setprecision(0)
                      << static_cast<double>(cells[r]) << " cells\n";
            first = false;
        }
        std::cout << "\n";

        const double mb = 1.0 / (1024 * 1024);
        const double memory[3] = {
            MOM_COUNT * sizeof(dfloat) * mb,
            2 * (GHOST_X_COUNT + GHOST_Y_COUNT + GHOST_Z_COUNT) * sizeof(dfloat) * mb,
            (NODE_COUNT * 2 + 2 * NUM_BLOCKS) * mb
        };
        const char *label[3] = {"moments", "interfaces", "geometry"};

        for (int i = 0; i < 3; ++i)
            std::cout << "  " << std::left << std::setw(16) << (i == 0 ? "Memory" : "")
                      << std::setw(14) << label[i] << std::right << std::setw(9)
                      << std::fixed << std::setprecision(1) << memory[i] << " MB\n";

        std::cout << "  " << std::setw(16) << "" << std::setfill('-') << std::setw(33) << ""
                  << std::setfill(' ') << "\n"
                  << "  " << std::left << std::setw(16) << "" << std::setw(14) << "total"
                  << std::right << std::setw(9) << (memory[0] + memory[1] + memory[2])
                  << " MB\n\n";

        std::cout << std::left << std::setw(10) << "  step" << std::right
                  << std::setw(15) << "mass" << std::setw(15) << "px"
                  << std::setw(15) << "py" << std::setw(15) << "pz" << "\n"
                  << std::setfill('-') << std::setw(77) << "" << std::setfill(' ') << "\n"
                  << std::defaultfloat;
    }

    void step(int step, const Totals &t) const
    {
        std::cout << std::left << std::setw(10) << step << std::right
                  << std::scientific << std::setprecision(5)
                  << std::setw(15) << t.mass << std::setw(15) << t.px
                  << std::setw(15) << t.py << std::setw(15) << t.pz
                  << std::defaultfloat << "\n";
    }

    void summary(double totalSeconds, double stepSeconds, double outputSeconds) const
    {
        const double updates = static_cast<double>(setup_.steps) * NODE_COUNT;
        const double other = totalSeconds - stepSeconds - outputSeconds;
        const auto share = [&](double part) { return 100 * part / totalSeconds; };

        std::cout << std::setfill('-') << std::setw(77) << "" << std::setfill(' ') << "\n"
                  << std::fixed << std::setprecision(3)
                  << "  Total time        " << std::setw(9) << totalSeconds << " s\n"
                  << "    timestep        " << std::setw(9) << stepSeconds << " s   "
                  << std::setprecision(1) << std::setw(5) << share(stepSeconds) << "%\n"
                  << std::setprecision(3)
                  << "    output          " << std::setw(9) << outputSeconds << " s   "
                  << std::setprecision(1) << std::setw(5) << share(outputSeconds) << "%\n"
                  << std::setprecision(3)
                  << "    other           " << std::setw(9) << other << " s   "
                  << std::setprecision(1) << std::setw(5) << share(other) << "%\n"
                  << std::setprecision(3)
                  << "  Performance       " << std::setw(9)
                  << (stepSeconds > 0 ? updates / stepSeconds / 1e6 : 0.0)
                  << " MLUPS\n" << std::defaultfloat;
    }

private:
    const Case &setup_;
};

#endif
