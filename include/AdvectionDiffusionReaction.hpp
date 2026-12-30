#ifndef ADVECTION_DIFFUSION_REACTION_HPP
#define ADVECTION_DIFFUSION_REACTION_HPP

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/numerics/vector_tools.h>

#include <functional>

#include "SimulationParameters.hpp"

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
      const std::function<double(const dealii::Point<dim>&)>& h_);

  // Initialization.
  void setup();

  // System assembly (matrix-based).
  void assemble();

  // System solution (matrix-based).
  void solve();

  // Output.
  void output() const;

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

  // Initialize MatrixFree data and distributed vectors.
  void setup_matrix_free();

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

  // Matrix-based linear system (Trilinos). ////////////////////////////////////
  dealii::TrilinosWrappers::SparseMatrix system_matrix;
  dealii::TrilinosWrappers::MPI::Vector system_rhs;
  dealii::TrilinosWrappers::MPI::Vector solution_homogeneous;
  dealii::TrilinosWrappers::MPI::Vector lifting_owned;
  dealii::TrilinosWrappers::MPI::Vector lifting;
  dealii::TrilinosWrappers::MPI::Vector solution_owned;
  dealii::TrilinosWrappers::MPI::Vector solution;

  // Matrix-free structures. ///////////////////////////////////////////////////
  dealii::MatrixFree<dim, double> matrix_free;
  dealii::LinearAlgebra::distributed::Vector<double> mf_solution;
  dealii::LinearAlgebra::distributed::Vector<double> mf_rhs;
  dealii::LinearAlgebra::distributed::Vector<double> mf_lifting;
};

#endif
