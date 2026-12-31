#include "MF.hpp"

template <int dim>
void MF<dim>::setup()
{
  make_grid();
  setup_dofs();
}

template <int dim>
void MF<dim>::make_grid()
{
  GridGenerator::hyper_cube(mesh, 0.0, 1.0, true);
  mesh.refine_global(parameters.n_refinements);
}

template <int dim>
void MF<dim>::setup_dofs()
{
  dof_handler.distribute_dofs(fe);

  locally_owned_dofs    = dof_handler.locally_owned_dofs();
  locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);

  // deal.II >= 9.6 prefers reinit(locally_owned_dofs, locally_relevant_dofs).
  homogeneous_constraints.clear();
  homogeneous_constraints.reinit(locally_relevant_dofs);
  DoFTools::make_hanging_node_constraints(dof_handler, homogeneous_constraints);
  VectorTools::interpolate_boundary_values(mapping,
                                           dof_handler,
                                           dirichlet_boundary_id,
                                           Functions::ZeroFunction<dim>(),
                                           homogeneous_constraints);
  homogeneous_constraints.close();

  dirichlet_constraints.clear();
  dirichlet_constraints.reinit(locally_relevant_dofs);
  DoFTools::make_hanging_node_constraints(dof_handler, dirichlet_constraints);
  VectorTools::interpolate_boundary_values(mapping,
                                           dof_handler,
                                           dirichlet_boundary_id,
                                           FunctionG(g),
                                           dirichlet_constraints);
  dirichlet_constraints.close();

  mf_solution.reinit(locally_owned_dofs, locally_relevant_dofs, communicator);
  mf_rhs.reinit(mf_solution);
  mf_lifting.reinit(mf_solution);

  pcout << "Cells: " << mesh.n_global_active_cells()
        << ", DoFs: " << dof_handler.n_dofs() << std::endl;
}

template <int dim>
void MF<dim>::apply_add(VectorType &dst, const VectorType &src) const
{
    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
    const unsigned int n_q_points    = quadrature_formula.size();

    // Shape functions on the reference cell
    FEValues<dim> fe_values_reference(fe,
                                        quadrature_formula,
                                        update_values | update_gradients);
    Triangulation<dim> reference_cell;

    GridGenerator::hyper_cube(reference_cell, 0.0, 1.0);
    fe_values_reference.reinit(reference_cell.begin());

    // Cell 
    FEValues<dim> fe_values(mapping,
                            fe,
                            quadrature_formula,
                            update_inverse_jacobians | update_JxW_values |
                                update_quadrature_points);

    Vector<double> cell_src(dofs_per_cell);
    Vector<double> cell_dst(dofs_per_cell);
    Vector<double> temp_gradient(n_q_points * dim);
    Vector<double> temp_value(n_q_points);

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    for (const auto &cell : dof_handler.active_cell_iterators())
    {
        if (!cell->is_locally_owned()) continue;

        fe_values.reinit(cell);
        cell->get_dof_indices(local_dof_indices); 

        // equivalente a u_cell = P_cell * u
        for (unsigned int i = 0; i < dofs_per_cell; ++i)
            cell_src(i) = src(local_dof_indices[i]); 

        // B_cell^{t} * J^{-1} * D_cell * J^{-t} * B_cell * u_cell
        // 1. u and its reference gradient at the quadrature points
        temp_value    = 0;
        temp_gradient = 0;
        for (unsigned int q = 0; q < n_q_points; ++q)
        {
            for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
                temp_value(q) += fe_values_reference.shape_value(i, q) * cell_src(i);
                for (unsigned int d = 0; d < dim; ++d)
                    temp_gradient(q * dim + d) += fe_values_reference.shape_grad(i, q)[d] * cell_src(i);
            }

        }

        for (unsigned int q = 0; q < n_q_points; ++q)
        {
            const Point<dim>    &x      = fe_values.quadrature_point(q);
            const auto          &inv_J  = fe_values.inverse_jacobian(q);
            const double         JxW    = fe_values.JxW(q);
            const double         mu_q   = mu(x);
            const Tensor<1, dim> beta_q = beta(x);
            const double         reaction_q = gamma(x) + div_beta(x);

            // Real gradient: J^{-T} grad_ref(u).
            Tensor<1, dim> grad_u;
            for (unsigned int d = 0; d < dim; ++d)
                for (unsigned int e = 0; e < dim; ++e)
                    grad_u[d] += inv_J[e][d] * temp_gradient(q * dim + e);

            // Terms tested against v: (beta * grad u + (gamma + div_beta) u) JxW.
            temp_value(q) = (beta_q * grad_u + reaction_q * temp_value(q)) * JxW;

            // Term tested against grad v: J^{-1} (mu grad u) JxW.
            for (unsigned int d = 0; d < dim; ++d)
            {
                double sum = 0;
                for (unsigned int e = 0; e < dim; ++e)
                    sum += inv_J[d][e] * grad_u[e];
                temp_gradient(q * dim + d) = sum * mu_q * JxW;
            }
        }

        // 2. Test against the reference shape functions.
        cell_dst = 0;
        for (unsigned int i = 0; i < dofs_per_cell; ++i)
            for (unsigned int q = 0; q < n_q_points; ++q)
            {
                cell_dst(i) += fe_values_reference.shape_value(i, q) * temp_value(q);
                for (unsigned int d = 0; d < dim; ++d)
                    cell_dst(i) += fe_values_reference.shape_grad(i, q)[d] * temp_gradient(q * dim + d);
            }

        // Replaces "dst(local_dof_indices(i)) += cell_dst(i)": constrained rows
        // are skipped (Dirichlet) or moved to their master DoFs (hanging nodes).
        homogeneous_constraints.distribute_local_to_global(cell_dst, local_dof_indices, dst);
    }

    dst.compress(VectorOperation::add);
}

template <int dim>
void MF<dim>::vmult(VectorType &dst, const VectorType &src) const
{
  // src is const and has no ghost values: work on a copy.
  VectorType src_constrained(locally_owned_dofs,
                             locally_relevant_dofs,
                             communicator);
  src_constrained.copy_locally_owned_data_from(src);
  homogeneous_constraints.distribute(src_constrained);
  src_constrained.update_ghost_values();

  dst = 0;
  apply_add(dst, src_constrained);

  // Identity on constrained DoFs, otherwise the operator would be singular.
  for (const auto &line : homogeneous_constraints.get_lines())
    if (locally_owned_dofs.is_element(line.index))
      dst(line.index) = src(line.index);
}

template <int dim>
void MF<dim>::assemble_rhs()
{
  // Lifting: g on Gamma_D, zero on all the other unconstrained DoFs.
  mf_lifting = 0;
  dirichlet_constraints.distribute(mf_lifting);
  mf_lifting.update_ghost_values();

  // rhs = F - A * lifting
  mf_rhs = 0;
  apply_add(mf_rhs, mf_lifting);
  mf_rhs *= -1.;

  const unsigned int dofs_per_cell = fe.n_dofs_per_cell();

  FEValues<dim>     fe_values(mapping,
                          fe,
                          quadrature_formula,
                          update_values | update_quadrature_points |
                            update_JxW_values);
  FEFaceValues<dim> fe_face_values(mapping,
                                   fe,
                                   quadrature_boundary,
                                   update_values | update_quadrature_points |
                                     update_JxW_values);

  Vector<double>                       cell_rhs(dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      if (!cell->is_locally_owned())
        continue;

      fe_values.reinit(cell);
      cell_rhs = 0;

      for (const unsigned int q : fe_values.quadrature_point_indices())
        {
          const double f_JxW = f(fe_values.quadrature_point(q)) * fe_values.JxW(q);
          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            cell_rhs(i) += f_JxW * fe_values.shape_value(i, q);
        }

      // Every non-Dirichlet boundary face is Neumann.
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary() && face->boundary_id() != dirichlet_boundary_id)
          {
            fe_face_values.reinit(cell, face);
            for (const unsigned int q :
                 fe_face_values.quadrature_point_indices())
              {
                const double h_JxW = h(fe_face_values.quadrature_point(q)) *
                                     fe_face_values.JxW(q);
                for (unsigned int i = 0; i < dofs_per_cell; ++i)
                  cell_rhs(i) += h_JxW * fe_face_values.shape_value(i, q);
              }
          }

      cell->get_dof_indices(local_dof_indices);
      homogeneous_constraints.distribute_local_to_global(cell_rhs,
                                                         local_dof_indices,
                                                         mf_rhs);
    }

  mf_rhs.compress(VectorOperation::add);
}

template <int dim>
void MF<dim>::solve()
{
  // The transport term makes the operator non-symmetric: GMRES, not CG.
  SolverControl solver_control(parameters.max_iterations,
                               parameters.tolerance * mf_rhs.l2_norm());
  SolverGMRES<VectorType> solver(solver_control);

  mf_solution.zero_out_ghost_values();
  mf_solution = 0;
  solver.solve(*this, mf_solution, mf_rhs, PreconditionIdentity());

  pcout << "GMRES iterations: " << solver_control.last_step() << std::endl;

  // u = u_0 + lifting
  homogeneous_constraints.distribute(mf_solution);
  mf_lifting.zero_out_ghost_values();
  mf_solution += mf_lifting;
  mf_solution.update_ghost_values();
}

template <int dim>
void MF<dim>::mf()
{
  Timer timer(communicator);
  assemble_rhs();
  solve();
  timer.stop();
  pcout << "Assembly of the rhs + solve: " << timer.wall_time() << " s" << std::endl;
}

template class MF<2>;
template class MF<3>;