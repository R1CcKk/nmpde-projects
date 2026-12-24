#include <exception>
#include <iostream>

#include "AdvectionDiffusionReaction.hpp"
#include "SimulationParameters.hpp"

/**
 * @brief Initialize MPI and run the problem on all participating ranks.
 * @param argc Number of command-line arguments.
 * @param argv Command-line arguments, with an optional parameter file path.
 * @return Zero on success, or a nonzero status on failure.
 */
int main(int argc, char* argv[]) {
  dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);

  const auto rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  if (argc > 2) {
    if (rank == 0) {
      std::cerr << "Usage: " << argv[0] << " [parameters.prm]\n";
    }
    return 1;
  }

  try {
    SimulationParameters parameters;
    if (argc == 2) {
      parameters.read_input(argv[1]);
    }

    AdvectionDiffusionReaction problem(MPI_COMM_WORLD, parameters);
    problem.run();
  } catch (const std::exception& exception) {
    std::cerr << "Rank " << rank << ": " << exception.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
