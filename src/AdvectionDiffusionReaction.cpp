#include "AdvectionDiffusionReaction.hpp"

#include <deal.II/base/function_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>

#include <filesystem>
#include <iostream>
#include <vector>

using namespace dealii;

namespace {
constexpr types::boundary_id dirichlet_boundary_id = 0;
}  // namespace

template <int dim>
AdvectionDiffusionReaction<dim>::AdvectionDiffusionReaction(
    const MPI_Comm communicator, const SimulationParameters& parameters,
    const std::function<double(const Point<dim>&)>& mu_,
    const std::function<Tensor<1, dim>(const Point<dim>&)>& beta_,
    const std::function<double(const Point<dim>&)>& div_beta_,
    const std::function<double(const Point<dim>&)>& gamma_,
    const std::function<double(const Point<dim>&)>& f_,
    const std::function<double(const Point<dim>&)>& g_,
    const std::function<double(const Point<dim>&)>& h_)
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
      dof_handler(mesh) {}

template <int dim>
void AdvectionDiffusionReaction<dim>::setup() {
  pcout << "===============================================\n";

  // Create the mesh.
  {
    pcout << "Initializing the mesh\n";
    GridGenerator::hyper_cube(mesh, 0.0, 1.0, /*colorize=*/true);
    mesh.refine_global(parameters.global_refinements);

    pcout << "  Number of elements = " << mesh.n_global_active_cells() << '\n';
  }

  pcout << "-----------------------------------------------\n";

  // Initialize the DoF handler.
  {
    pcout << "Initializing the DoF handler\n";
    dof_handler.distribute_dofs(fe);

    locally_owned_dofs = dof_handler.locally_owned_dofs();
    locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);

    pcout << "  Degree         = " << fe.degree << '\n';
    pcout << "  Number of DoFs = " << dof_handler.n_dofs() << '\n';
  }

  pcout << "-----------------------------------------------\n";

  // Initialize homogeneous and Dirichlet constraints and lifting vector R_{g,h}.
  {
    pcout << "Initializing constraints and Dirichlet lifting\n";
    homogeneous_constraints.clear();
    homogeneous_constraints.reinit(locally_relevant_dofs);
    DoFTools::make_hanging_node_constraints(dof_handler,
                                            homogeneous_constraints);
    VectorTools::interpolate_boundary_values(
        mapping, dof_handler, dirichlet_boundary_id,
        Functions::ZeroFunction<dim>(), homogeneous_constraints);
    homogeneous_constraints.close();

    dirichlet_constraints.clear();
    dirichlet_constraints.reinit(locally_relevant_dofs);
    DoFTools::make_hanging_node_constraints(dof_handler, dirichlet_constraints);
    const FunctionG function_g(g);
    VectorTools::interpolate_boundary_values(
        mapping, dof_handler, dirichlet_boundary_id, function_g,
        dirichlet_constraints);
    dirichlet_constraints.close();

    lifting_owned.reinit(locally_owned_dofs, communicator);
    lifting_owned = 0.0;
    dirichlet_constraints.distribute(lifting_owned);

    lifting.reinit(locally_owned_dofs, locally_relevant_dofs, communicator);
    lifting = lifting_owned;
  }

  pcout << "-----------------------------------------------\n";

  // Initialize the linear system.
  {
    pcout << "Initializing the linear system\n";
    DynamicSparsityPattern sparsity(locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(dof_handler, sparsity,
                                    homogeneous_constraints,
                                    /*keep_constrained_dofs=*/false);
    SparsityTools::distribute_sparsity_pattern(
        sparsity, locally_owned_dofs, communicator, locally_relevant_dofs);

    system_matrix.reinit(locally_owned_dofs, locally_owned_dofs, sparsity,
                         communicator);
    system_rhs.reinit(locally_owned_dofs, communicator);
    solution_homogeneous.reinit(locally_owned_dofs, communicator);
    solution_owned.reinit(locally_owned_dofs, communicator);
    solution.reinit(locally_owned_dofs, locally_relevant_dofs, communicator);
  }

  setup_matrix_free();
}

template <int dim>
void AdvectionDiffusionReaction<dim>::setup_matrix_free() {
  pcout << "-----------------------------------------------\n";
  pcout << "Initializing MatrixFree data and distributed vectors\n";

  typename MatrixFree<dim, double>::AdditionalData options;
  options.tasks_parallel_scheme =
      MatrixFree<dim, double>::AdditionalData::none;
  options.mapping_update_flags = update_values | update_gradients |
                                 update_JxW_values | update_quadrature_points;
  options.mapping_update_flags_boundary_faces =
      update_values | update_JxW_values | update_quadrature_points |
      update_normal_vectors;

  matrix_free.reinit(mapping, dof_handler, homogeneous_constraints,
                     QGauss<1>(fe.degree + 1), options);
  matrix_free.initialize_dof_vector(mf_solution);
  matrix_free.initialize_dof_vector(mf_rhs);
  matrix_free.initialize_dof_vector(mf_lifting);

  mf_lifting = 0.0;
  dirichlet_constraints.distribute(mf_lifting);
  mf_lifting.update_ghost_values();
}

template <int dim>
void AdvectionDiffusionReaction<dim>::assemble() {
  pcout << "===============================================\n";
  pcout << "Assembling the linear system\n";

  const unsigned int dofs_per_cell = fe.dofs_per_cell;
  const unsigned int n_q = quadrature.size();
  const unsigned int n_q_face = quadrature_boundary.size();

  FEValues<dim> fe_values(mapping, fe, quadrature,
                          update_values | update_gradients |
                              update_quadrature_points | update_JxW_values);

  FEFaceValues<dim> fe_face_values(
      mapping, fe, quadrature_boundary,
      update_values | update_quadrature_points | update_JxW_values);

  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  Vector<double> cell_rhs(dofs_per_cell);
  Vector<double> local_lifting(dofs_per_cell);
  Vector<double> cell_lifting_rhs(dofs_per_cell);

  std::vector<types::global_dof_index> dof_indices(dofs_per_cell);

  system_matrix = 0.0;
  system_rhs = 0.0;

  for (const auto& cell : dof_handler.active_cell_iterators()) {
    if (!cell->is_locally_owned()) {
      continue;
    }

    fe_values.reinit(cell);
    cell_matrix = 0.0;
    cell_rhs = 0.0;

    for (unsigned int q = 0; q < n_q; ++q) {
      const Point<dim>& x_q = fe_values.quadrature_point(q);
      const double mu_loc = mu(x_q);
      const Tensor<1, dim> beta_loc = beta(x_q);
      const double div_beta_loc = div_beta(x_q);
      const double gamma_loc = gamma(x_q);
      const double f_loc = f(x_q);

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        for (unsigned int j = 0; j < dofs_per_cell; ++j) {
          cell_matrix(i, j) += mu_loc * fe_values.shape_grad(i, q) *
                               fe_values.shape_grad(j, q) * fe_values.JxW(q);

          cell_matrix(i, j) += (beta_loc * fe_values.shape_grad(j, q)) *
                               fe_values.shape_value(i, q) * fe_values.JxW(q);

          cell_matrix(i, j) += (gamma_loc + div_beta_loc) *
                               fe_values.shape_value(j, q) *
                               fe_values.shape_value(i, q) * fe_values.JxW(q);
        }

        cell_rhs(i) += f_loc * fe_values.shape_value(i, q) * fe_values.JxW(q);
      }
    }

    // Neumann boundary condition on Gamma_N: int_{Gamma_N} mu * h * v ds.
    for (const auto& face : cell->face_iterators()) {
      if (!face->at_boundary() || face->boundary_id() == dirichlet_boundary_id) {
        continue;
      }

      fe_face_values.reinit(cell, face);
      for (unsigned int q = 0; q < n_q_face; ++q) {
        const Point<dim>& x_q = fe_face_values.quadrature_point(q);
        const double mu_loc = mu(x_q);
        const double h_loc = h(x_q);

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          cell_rhs(i) += mu_loc * h_loc * fe_face_values.shape_value(i, q) *
                         fe_face_values.JxW(q);
        }
      }
    }

    // Subtract Dirichlet lifting contribution -a(R_{g,h}, phi_i).
    cell->get_dof_indices(dof_indices);
    for (unsigned int j = 0; j < dofs_per_cell; ++j) {
      local_lifting[j] = lifting[dof_indices[j]];
    }
    cell_matrix.vmult(cell_lifting_rhs, local_lifting);
    cell_rhs -= cell_lifting_rhs;

    homogeneous_constraints.distribute_local_to_global(
        cell_matrix, cell_rhs, dof_indices, system_matrix, system_rhs);
  }

  system_matrix.compress(VectorOperation::add);
  system_rhs.compress(VectorOperation::add);
}

template <int dim>
void AdvectionDiffusionReaction<dim>::solve() {
  pcout << "===============================================\n";
  pcout << "Solving the linear system\n";

  SolverControl solver_control(1000, 1e-10 * system_rhs.l2_norm());
  SolverGMRES<TrilinosWrappers::MPI::Vector> solver(solver_control);

  TrilinosWrappers::PreconditionSSOR preconditioner;
  preconditioner.initialize(
      system_matrix, TrilinosWrappers::PreconditionSSOR::AdditionalData(1.0));

  solution_homogeneous = 0.0;
  solver.solve(system_matrix, solution_homogeneous, system_rhs, preconditioner);
  pcout << "  " << solver_control.last_step() << " GMRES iterations\n";

  homogeneous_constraints.distribute(solution_homogeneous);

  // Reconstruct physical solution u_h = u_{0,h} + R_{g,h}.
  solution_owned = solution_homogeneous;
  solution_owned += lifting_owned;
  solution = solution_owned;
}

template <int dim>
void AdvectionDiffusionReaction<dim>::output() const {
  if (!parameters.write_visualization) {
    return;
  }

  pcout << "===============================================\n";

  constexpr char output_directory[] = "output/";
  if (mpi_rank == 0) {
    std::filesystem::create_directories(output_directory);
  }
  MPI_Barrier(communicator);

  DataOut<dim> data_out;
  data_out.add_data_vector(dof_handler, solution, "u");

  std::vector<types::subdomain_id> subdomain_ids(mesh.n_active_cells());
  GridTools::get_subdomain_association(mesh, subdomain_ids);
  const Vector<double> partitioning(subdomain_ids.begin(), subdomain_ids.end());
  data_out.add_data_vector(partitioning, "partitioning",
                           DataOut<dim>::type_cell_data);

  data_out.build_patches();

  const auto filename = data_out.write_vtu_with_pvtu_record(
      output_directory, "solution", 0, communicator);
  pcout << "Output written to " << output_directory << filename << '\n';
}

template <int dim>
double AdvectionDiffusionReaction<dim>::compute_error(
    const VectorTools::NormType& norm_type,
    const Function<dim>& exact_solution) const {
  const QGauss<dim> quadrature_error(fe.degree + 2);

  Vector<double> error_per_cell(mesh.n_active_cells());
  VectorTools::integrate_difference(mapping, dof_handler, solution,
                                    exact_solution, error_per_cell,
                                    quadrature_error, norm_type);

  return VectorTools::compute_global_error(mesh, error_per_cell, norm_type);
}

template class AdvectionDiffusionReaction<2>;
template class AdvectionDiffusionReaction<3>;
