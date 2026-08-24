#ifndef MRLBM_SOLVER_HPP_
#define MRLBM_SOLVER_HPP_

#include "case/Case.hpp"
#include "io/Report.hpp"
#include "io/VtkWriter.hpp"
#include "solver/Diagnostics.hpp"
#include "solver/Simulation.hpp"

#include <algorithm>
#include <chrono>
#include <iostream>

int main(int argc, char **argv)
{
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::duration d) {
        return std::chrono::duration<double>(d).count();
    };

    try {
        const auto begin = Clock::now();

        const Config config(argc, argv);
        const Case setup = Case::fromConfig(config);

        const Report report(setup);
        report.banner();

        Simulation sim;
        sim.allocate();
        sim.setGeometry(setup.region, setup.regionVelocity);
        if (setup.field.empty())
            sim.initialize(setup.u0[0], setup.u0[1], setup.u0[2]);
        else
            sim.initialize(setup.field);

        VtkWriter writer(config.outputDir());

        double stepSeconds = 0.0;
        double outputSeconds = 0.0;

        const int interval = setup.writeInterval > 0 ? setup.writeInterval : setup.steps;

        {
            const auto outputBegin = Clock::now();
            const std::vector<dfloat> mom = sim.moments();
            report.step(0, totals(mom));
            if (setup.writeInterval > 0) writer.write(0, mom, setup.region, setup.regionNames);
            outputSeconds += seconds(Clock::now() - outputBegin);
        }

        for (int done = 0; done < setup.steps; done += interval) {
            const int chunk = std::min(interval, setup.steps - done);

            const auto stepBegin = Clock::now();
            sim.run(chunk, setup.force);
            stepSeconds += seconds(Clock::now() - stepBegin);

            const auto outputBegin = Clock::now();
            const std::vector<dfloat> mom = sim.moments();
            report.step(done + chunk, totals(mom));
            if (setup.writeInterval > 0) writer.write(done + chunk, mom, setup.region, setup.regionNames);
            outputSeconds += seconds(Clock::now() - outputBegin);
        }

        report.summary(seconds(Clock::now() - begin), stepSeconds, outputSeconds);

        sim.release();
        return 0;
    } catch (const std::exception &error) {
        std::cout << "error: " << error.what() << "\n";
        return 1;
    }
}

#endif
