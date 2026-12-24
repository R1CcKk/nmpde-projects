#include "SimulationParameters.hpp"

#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/patterns.h>

/**
 * @details Registers the current values as defaults and validates the degree
 * and number of refinements before applying the values from the file.
 * @param filename Path to the deal.II parameter file.
 */
void SimulationParameters::read_input(const std::string& filename) {
  dealii::ParameterHandler prm;
  prm.add_parameter("Degree", degree, "Polynomial degree of FE_Q.",
                    dealii::Patterns::Integer(1));
  prm.add_parameter("Global refinements", global_refinements,
                    "Number of uniform mesh refinements.",
                    dealii::Patterns::Integer(0));
  prm.add_parameter("Write visualization", write_visualization,
                    "Write VTU and PVTU files for ParaView.");
  prm.parse_input(filename);
}
