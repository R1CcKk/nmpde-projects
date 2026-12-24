#ifndef ADVECTION_DIFFUSION_REACTION_HPP
#define ADVECTION_DIFFUSION_REACTION_HPP

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/matrix_free/matrix_free.h>

#include "SimulationParameters.hpp"

/** Sets up the advection--diffusion--reaction problem on a distributed mesh. */
class AdvectionDiffusionReaction {
 public:
  static constexpr unsigned int dim = 2;

  /** Create the problem with the requested MPI communicator and FE degree. */
  AdvectionDiffusionReaction(MPI_Comm communicator,
                             const SimulationParameters& parameters);

  /** Initialize the problem, assemble the diffusion matrix, and write the mesh
   * output. */
  void run();

 private:
  /** Prepare the mesh, degrees of freedom, and constraints for both operators.
   */
  void setup();

  /** Refine a unit square with homogeneous Dirichlet data on the left face. */
  void make_grid(unsigned int refinements);

  /** Build homogeneous constraints on the locally relevant degrees of freedom.
   */
  void setup_constraints();

  /** Assemble the unit-diffusion bilinear form into a distributed sparse
   * matrix. */
  void assemble();

  /** Initialize matrix-free data and the distributed system vectors. */
  void setup_matrix_free();

  /** Export the mesh and its MPI partition to ParaView when enabled. */
  void output() const;

  MPI_Comm communicator;
  const SimulationParameters parameters;
  dealii::ConditionalOStream pcout;

  dealii::parallel::distributed::Triangulation<dim> mesh;
  const dealii::MappingQ1<dim> mapping;
  const dealii::FE_Q<dim> fe;
  dealii::DoFHandler<dim> dof_handler;
  dealii::IndexSet locally_relevant_dofs;
  dealii::AffineConstraints<double> homogeneous_constraints;
  dealii::TrilinosWrappers::SparseMatrix assembled_matrix;
  dealii::MatrixFree<dim, double> matrix_free;

  dealii::LinearAlgebra::distributed::Vector<double> solution;
  dealii::LinearAlgebra::distributed::Vector<double> system_rhs;
};

#endif
