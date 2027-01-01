#ifndef ADVECTION_DIFFUSION_REACTION_HPP
#define ADVECTION_DIFFUSION_REACTION_HPP

#include <deal.II/distributed/tria.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>


#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/data_out.h>

#include <functional>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "SimulationParameters.hpp"

using namespace dealii;

namespace {
  constexpr types::boundary_id dirichlet_boundary_id = 0;
} 

/**
 * Class managing the steady advection--diffusion--reaction problem:
 *   -div(mu * grad(u)) + div(beta * u) + gamma * u = f   in Omega = (0,1)^d,
 *   u = g                                                on Gamma_D (x_0 = 0),
 *   grad(u) . n = h                                      on Gamma_N.
 */
template <int dim>
class AdvectionDiffusionReaction {
 public:
  // Constructor.
  AdvectionDiffusionReaction(
      MPI_Comm communicator, const SimulationParameters& parameters,
      const std::function<double(const dealii::Point<dim>&)>& mu_,
      const std::function<dealii::Tensor<1, dim>(const dealii::Point<dim>&)>&
          beta_,
      const std::function<double(const dealii::Point<dim>&)>& div_beta_,
      const std::function<double(const dealii::Point<dim>&)>& gamma_,
      const std::function<double(const dealii::Point<dim>&)>& f_,
      const std::function<double(const dealii::Point<dim>&)>& g_,
      const std::function<double(const dealii::Point<dim>&)>& h_) 
      : communicator(communicator),
        mpi_size(Utilities::MPI::n_mpi_processes(communicator)),
        mpi_rank(Utilities::MPI::this_mpi_process(communicator)),
        pcout(std::cout, mpi_rank == 0),
        parameters(parameters),
        mu(mu_),
        beta(beta_),
        div_beta(div_beta_),
        gamma(gamma_),
        f(f_),
        g(g_),
        h(h_),
        mesh(communicator),
        fe(parameters.degree),
        quadrature(parameters.degree + 1),
        quadrature_boundary(parameters.degree + 1),
        dof_handler(mesh) 
    {}

  // Initialization.
  void setup();

  // System assembly (matrix-based).
  void assemble();

  // System solution (matrix-based).
  void solve();

  // Matrix-free solve for the default problem.
  void solve_matrix_free();

  // Output.
  void output(const std::string& filename_prefix) const;

  // Compute the error against a given exact solution.
  double compute_error(const dealii::VectorTools::NormType& norm_type,
                       const dealii::Function<dim>& exact_solution) const;

 protected:
  // Adapter to pass the Dirichlet lambda g to deal.II boundary interpolation.
  class FunctionG : public dealii::Function<dim> {
   public:
    explicit FunctionG(
        const std::function<double(const dealii::Point<dim>&)>& g_)
        : g(g_) {}

    double value(const dealii::Point<dim>& p,
                 const unsigned int /*component*/ = 0) const override {
      return g(p);
    }

   private:
    const std::function<double(const dealii::Point<dim>&)>& g;
  };

  // MPI parallel. /////////////////////////////////////////////////////////////
  MPI_Comm communicator;
  const unsigned int mpi_size;
  const unsigned int mpi_rank;
  dealii::ConditionalOStream pcout;

  // Problem definition. ///////////////////////////////////////////////////////
  const SimulationParameters parameters;
  std::function<double(const dealii::Point<dim>&)> mu;
  std::function<dealii::Tensor<1, dim>(const dealii::Point<dim>&)> beta;
  std::function<double(const dealii::Point<dim>&)> div_beta;
  std::function<double(const dealii::Point<dim>&)> gamma;
  std::function<double(const dealii::Point<dim>&)> f;
  std::function<double(const dealii::Point<dim>&)> g;
  std::function<double(const dealii::Point<dim>&)> h;

  // Discretization. ///////////////////////////////////////////////////////////
  dealii::parallel::distributed::Triangulation<dim> mesh;
  const dealii::MappingQ1<dim> mapping;
  const dealii::FE_Q<dim> fe;
  const dealii::QGauss<dim> quadrature;
  const dealii::QGauss<dim - 1> quadrature_boundary;
  dealii::DoFHandler<dim> dof_handler;

  dealii::IndexSet locally_owned_dofs;
  dealii::IndexSet locally_relevant_dofs;

  dealii::AffineConstraints<double> homogeneous_constraints;
  dealii::AffineConstraints<double> dirichlet_constraints;

  dealii::TrilinosWrappers::SparseMatrix system_matrix;
  dealii::TrilinosWrappers::MPI::Vector system_rhs;
  dealii::TrilinosWrappers::MPI::Vector solution_homogeneous;
  dealii::TrilinosWrappers::MPI::Vector lifting_owned;
  dealii::TrilinosWrappers::MPI::Vector lifting;
  dealii::TrilinosWrappers::MPI::Vector solution_owned;
  dealii::TrilinosWrappers::MPI::Vector solution;
};

#endif
