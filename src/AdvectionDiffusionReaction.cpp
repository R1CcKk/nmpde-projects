#include "AdvectionDiffusionReaction.hpp"

#include <deal.II/base/function_lib.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <filesystem>
#include <iostream>
#include <vector>

using namespace dealii;

namespace {
constexpr types::boundary_id dirichlet_boundary_id = 0;
}  // namespace

/**
 * @details Copies the run parameters and binds the DoF handler to the
 * distributed triangulation. Terminal output is enabled on rank zero.
 * @param communicator MPI communicator shared by the mesh and matrix.
 * @param parameters Finite element, refinement, and visualization settings.
 */
AdvectionDiffusionReaction::AdvectionDiffusionReaction(
    const MPI_Comm communicator, const SimulationParameters& parameters)
    : communicator(communicator),
      parameters(parameters),
      pcout(std::cout, Utilities::MPI::this_mpi_process(communicator) == 0),
      mesh(communicator),
      fe(parameters.degree),
      dof_handler(mesh) {}

/**
 * @details The mesh and constraints are initialized before assembling the
 * diffusion matrix and preparing the matrix-free data.
 */
void AdvectionDiffusionReaction::run() {
  pcout << "Problem setup\n"
        << "MPI ranks: " << Utilities::MPI::n_mpi_processes(communicator)
        << ", FE_Q degree: " << fe.degree << '\n';
  setup();
  assemble();
  setup_matrix_free();
  output();
}

/**
 * @details The locally relevant index set includes owned DoFs and the
 * neighboring DoFs needed to impose constraints and assemble local cells.
 */
void AdvectionDiffusionReaction::setup() {
  pcout << "\nCommon setup\n";
  make_grid(parameters.global_refinements);
  dof_handler.distribute_dofs(fe);
  pcout << "  Distributed " << dof_handler.n_dofs() << " DoFs\n";

  locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);
  setup_constraints();
}

/**
 * @details Boundary coloring assigns ID zero to the face at @f$x=0@f$.
 * @param refinements Number of uniform refinement steps.
 */
void AdvectionDiffusionReaction::make_grid(const unsigned int refinements) {
  GridGenerator::hyper_cube(mesh, 0.0, 1.0, /*colorize=*/true);
  mesh.refine_global(refinements);
  pcout << "  Unit square: " << mesh.n_global_active_cells()
        << " active cells after " << refinements << " global refinements\n";
}

/**
 * @details Adds hanging-node relations and imposes zero Dirichlet values on
 * the left face. Homogeneous Neumann data give a zero boundary load.
 */
void AdvectionDiffusionReaction::setup_constraints() {
  homogeneous_constraints.reinit(locally_relevant_dofs);
  DoFTools::make_hanging_node_constraints(dof_handler, homogeneous_constraints);
  VectorTools::interpolate_boundary_values(
      mapping, dof_handler, dirichlet_boundary_id,
      Functions::ZeroFunction<dim>(), homogeneous_constraints);
  homogeneous_constraints.close();
  pcout << "  Dirichlet on x = 0, homogeneous Neumann on the other faces\n";
}

/**
 * @details Each rank integrates @f$\nabla\phi_i\cdot\nabla\phi_j@f$ on its
 * locally owned cells. The constraints are applied during insertion, and
 * compression sends off-rank contributions to the owning processes.
 */
void AdvectionDiffusionReaction::assemble() {
  pcout << "\nAssembling the reference diffusion matrix (Trilinos)\n";
  const IndexSet& owned_dofs = dof_handler.locally_owned_dofs();
  DynamicSparsityPattern sparsity(locally_relevant_dofs);
  DoFTools::make_sparsity_pattern(dof_handler, sparsity,
                                  homogeneous_constraints,
                                  /*keep_constrained_dofs=*/false);
  SparsityTools::distribute_sparsity_pattern(sparsity, owned_dofs, communicator,
                                             locally_relevant_dofs);
  assembled_matrix.reinit(owned_dofs, owned_dofs, sparsity, communicator);

  const QGauss<dim> quadrature(fe.degree + 1);
  FEValues<dim> fe_values(mapping, fe, quadrature,
                          update_gradients | update_JxW_values);
  FullMatrix<double> cell_matrix(fe.dofs_per_cell, fe.dofs_per_cell);
  std::vector<types::global_dof_index> cell_dof_indices(fe.dofs_per_cell);

  for (const auto& cell : dof_handler.active_cell_iterators()) {
    if (!cell->is_locally_owned()) {
      continue;
    }

    fe_values.reinit(cell);
    cell_matrix = 0;
    for (const unsigned int q : fe_values.quadrature_point_indices()) {
      for (const unsigned int i : fe_values.dof_indices()) {
        const auto weighted_gradient =
            fe_values.shape_grad(i, q) * fe_values.JxW(q);
        for (const unsigned int j : fe_values.dof_indices()) {
          cell_matrix(i, j) += weighted_gradient * fe_values.shape_grad(j, q);
        }
      }
    }
    cell->get_dof_indices(cell_dof_indices);
    homogeneous_constraints.distribute_local_to_global(
        cell_matrix, cell_dof_indices, assembled_matrix);
  }
  assembled_matrix.compress(VectorOperation::add);
}

/**
 * @details Uses the same Gauss rule as the assembled path. The solution and
 * right-hand side inherit the DoF partitioning required by MatrixFree.
 */
void AdvectionDiffusionReaction::setup_matrix_free() {
  pcout << "\nInitializing MatrixFree data and distributed vectors\n";
  MatrixFree<dim, double>::AdditionalData options;
  options.tasks_parallel_scheme = MatrixFree<dim, double>::AdditionalData::none;
  options.mapping_update_flags = update_values | update_gradients |
                                 update_JxW_values | update_quadrature_points;
  matrix_free.reinit(mapping, dof_handler, homogeneous_constraints,
                     QGauss<1>(fe.degree + 1), options);
  matrix_free.initialize_dof_vector(solution);
  matrix_free.initialize_dof_vector(system_rhs);
}

/**
 * @details Writes the mesh and the MPI subdomain ID of each cell, using VTU
 * pieces and a PVTU record in the output directory.
 */
void AdvectionDiffusionReaction::output() const {
  if (!parameters.write_visualization) {
    pcout << "\nParaView output disabled\n";
    return;
  }

  constexpr char output_directory[] = "output/";
  if (Utilities::MPI::this_mpi_process(communicator) == 0) {
    std::filesystem::create_directories(output_directory);
  }
  MPI_Barrier(communicator);

  pcout << "\nWriting mesh and MPI partition to " << output_directory << '\n';
  std::vector<types::subdomain_id> subdomain_ids(mesh.n_active_cells());
  GridTools::get_subdomain_association(mesh, subdomain_ids);
  const Vector<double> partitioning(subdomain_ids.begin(), subdomain_ids.end());

  DataOut<dim> data_out;
  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(partitioning, "partitioning",
                           DataOut<dim>::type_cell_data);
  data_out.build_patches(mapping, /*n_subdivisions=*/1);

  const auto filename = data_out.write_vtu_with_pvtu_record(
      output_directory, "mesh", 0, communicator);
  pcout << "ParaView mesh: " << output_directory << filename << '\n';
}
