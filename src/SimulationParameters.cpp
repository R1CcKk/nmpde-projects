#include "SimulationParameters.hpp"

#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/patterns.h>

void SimulationParameters::read_input(const std::string& filename) {
  dealii::ParameterHandler prm;
  prm.add_parameter("Dimension", dimension,
                    "Spatial dimension of the domain (2 or 3).",
                    dealii::Patterns::Integer(2, 3));
  prm.add_parameter("Degree", degree, "Polynomial degree of FE_Q.",
                    dealii::Patterns::Integer(1));
  prm.add_parameter("Global refinements", global_refinements,
                    "Number of uniform mesh refinements.",
                    dealii::Patterns::Integer(0));
  prm.add_parameter("Write visualization", write_visualization,
                    "Write VTU and PVTU files for ParaView.");
  prm.parse_input(filename);
}
