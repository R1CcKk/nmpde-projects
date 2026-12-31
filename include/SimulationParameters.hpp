#ifndef SIMULATION_PARAMETERS_HPP
#define SIMULATION_PARAMETERS_HPP

#include <string>

/** Runtime settings read from a deal.II parameter file. */
struct SimulationParameters {
  const unsigned int dimension = 2;
  const unsigned int degree = 2;
  unsigned int global_refinements = 3;
  bool write_visualization = true;

  /** Read and validate any values supplied in the given parameter file. */
  void read_input(const std::string& filename);
};

#endif
