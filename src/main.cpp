#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <exception>
#include <iostream>

#include "AdvectionDiffusionReaction.hpp"
#include "SimulationParameters.hpp"

template <int dim>
void run_problem(const SimulationParameters& parameters) {
  const auto mu = [](const dealii::Point<dim>& /*p*/) { return 1.0; };
  const auto beta = [](const dealii::Point<dim>& /*p*/) {
    dealii::Tensor<1, dim> b;
    b[0] = 1.0;
    return b;
  };
  const auto div_beta = [](const dealii::Point<dim>& /*p*/) { return 0.0; };
  const auto gamma = [](const dealii::Point<dim>& /*p*/) { return 1.0; };
  const auto f = [](const dealii::Point<dim>& /*p*/) { return 1.0; };
  const auto g = [](const dealii::Point<dim>& /*p*/) { return 0.0; };
  const auto h = [](const dealii::Point<dim>& /*p*/) { return 0.0; };

  AdvectionDiffusionReaction<dim> problem(MPI_COMM_WORLD, parameters, mu, beta,
                                          div_beta, gamma, f, g, h);
  problem.setup();
  problem.solve_matrix_free();
  problem.output("solution_mf");

  problem.assemble();
  problem.solve();
  problem.output("solution_mb");
}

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

    if (parameters.dimension == 2) {
      run_problem<2>(parameters);
    } else {
      run_problem<3>(parameters);
    }
  } catch (const std::exception& exception) {
    std::cerr << "Rank " << rank << ": " << exception.what() << '\n';
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
}
