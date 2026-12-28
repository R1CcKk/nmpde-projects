#include "ADROperator.hpp"

#include <deal.II/base/tensor.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/tools.h>

#include <cmath>

using namespace dealii;

/**
 * @details Dispatches @p local_apply over all cell batches via
 * @p MatrixFree::cell_loop, handling ghost exchange automatically.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::apply_add(
    VectorType& dst, const VectorType& src) const {
  this->data->cell_loop(&ADROperator::local_apply, this, dst, src);
}

/**
 * @details Prepares the cell-batch evaluator for the given @p cell_range.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::local_apply(
    const MatrixFree<dim, Number>& data, VectorType& dst, const VectorType& src,
    const std::pair<unsigned int, unsigned int>& cell_range) const {
  FEEvaluation<dim, fe_degree, fe_degree + 1, 1, Number> fe_values(data);

  for (unsigned int cell = cell_range.first; cell < cell_range.second; ++cell) {
    fe_values.reinit(cell);
    fe_values.read_dof_values(src);
    local_apply_cell(fe_values);
    fe_values.distribute_local_to_global(dst);
  }
}

/**
 * @details Evaluates solution values and gradients via sum-factorization,
 * applies the diffusion, advection, and reaction coefficients at each
 * quadrature point, and integrates against the test functions.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::local_apply_cell(
    FEEvaluation<dim, fe_degree, fe_degree + 1, 1, Number>& fe_values) const {
  fe_values.evaluate(EvaluationFlags::values | EvaluationFlags::gradients);

  for (const unsigned int q : fe_values.quadrature_point_indices()) {
    const auto x_q = fe_values.quadrature_point(q);

    const auto mu_loc = mu_func(fe_values.quadrature_point(q));
    const auto gamma_loc = gamma_func(fe_values.quadrature_point(q));
    const auto beta_loc = beta_func(fe_values.quadrature_point(q));

    const auto u = fe_values.get_value(q);
    const auto grad_u = fe_values.get_gradient(q);

    // Diffusion term tested against grad(v): mu * grad(u).
    fe_values.submit_gradient(mu_loc * grad_u, q);

    // Advection and reaction terms tested against v: (beta . grad(u)) + gamma *
    // u.
    fe_values.submit_value(scalar_product(beta_loc, grad_u) + gamma_loc * u, q);
  }

  fe_values.integrate(EvaluationFlags::values | EvaluationFlags::gradients);
}

/**
 * @details Assembles the operator diagonal using @p MatrixFreeTools, sets
 * constrained DoF entries to unity, and inverts each locally owned entry in
 * place with a safeguard against near-zero values.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::compute_diagonal() {
  this->inverse_diagonal_entries.reset(new DiagonalMatrix<VectorType>());
  VectorType& inverse_diagonal = this->inverse_diagonal_entries->get_vector();
  this->data->initialize_dof_vector(inverse_diagonal);

  MatrixFreeTools::compute_diagonal(*this->data, inverse_diagonal,
                                    &ADROperator::local_apply_cell, this);

  // Set diagonal entries on constrained DoFs (Dirichlet / hanging nodes)
  // to 1.0.
  this->set_constrained_entries_to_one(inverse_diagonal);

  for (unsigned int i = 0; i < inverse_diagonal.locally_owned_size(); ++i) {
    const Number val = inverse_diagonal.local_element(i);
    if (std::abs(val) > static_cast<Number>(1e-10)) {
      inverse_diagonal.local_element(i) = static_cast<Number>(1.0) / val;
    } else {
      inverse_diagonal.local_element(i) = static_cast<Number>(1.0);
    }
  }

  template class ADROperator<2, 1, double>;
  template class ADROperator<2, 2, double>;
  template class ADROperator<2, 3, double>;
  template class ADROperator<3, 1, double>;
  template class ADROperator<3, 2, double>;
  template class ADROperator<3, 3, double>;
}
