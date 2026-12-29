#include "ADROperator.hpp"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/tools.h>

#include <cmath>
#include <limits>

using namespace dealii;

/**
 * @details Stores the vectorized diffusion, advection, and reaction callables
 * evaluated at quadrature points.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::set_coefficients(
    const ScalarCoefficient& mu_func, const VectorCoefficient& beta_func,
    const ScalarCoefficient& gamma_func) {
  this->mu_func = mu_func;
  this->beta_func = beta_func;
  this->gamma_func = gamma_func;
}

/**
 * @details Assembles the operator diagonal using @p MatrixFreeTools, sets
 * constrained DoF entries to unity, and inverts each locally owned entry in
 * place with a safeguard against near-zero values.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::compute_diagonal() {
  Assert(this->data != nullptr, ExcNotInitialized());
  Assert(mu_func && beta_func && gamma_func, ExcNotInitialized());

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
}

/**
 * @details Verifies that the operator and coefficients are initialized, then
 * dispatches @p local_apply over all cell batches via @p MatrixFree::cell_loop,
 * handling ghost exchange automatically.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::apply_add(
    VectorType& dst, const VectorType& src) const {
  Assert(this->data != nullptr, ExcNotInitialized());
  Assert(mu_func && beta_func && gamma_func, ExcNotInitialized());

  this->data->cell_loop(&ADROperator::local_apply, this, dst, src);
}

/**
 * @details Throws an exception because the transpose action of the
 * non-symmetric ADR operator is not implemented.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::Tapply_add(
    VectorType& /*dst*/, const VectorType& /*src*/) const {
  AssertThrow(false, ExcNotImplemented());
}

/**
 * @details Reads local DoF values from @p src, delegates quadrature evaluation
 * to @p local_apply_cell, and distributes contributions into @p dst for every
 * cell batch in @p cell_range.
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
 * applies the diffusion, advection, and reaction coefficients (approximating
 * @f$\nabla \cdot \boldsymbol{\beta}@f$ via centered finite differences) at
 * each quadrature point, and integrates against the test functions.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::local_apply_cell(
    FEEvaluation<dim, fe_degree, fe_degree + 1, 1, Number>& fe_values) const {
  fe_values.evaluate(EvaluationFlags::values | EvaluationFlags::gradients);

  const Number eps = std::cbrt(std::numeric_limits<Number>::epsilon());
  const auto eps_vec = make_vectorized_array<Number>(eps);
  const auto inv_two_eps_vec =
      make_vectorized_array<Number>(static_cast<Number>(0.5) / eps);

  for (const unsigned int q : fe_values.quadrature_point_indices()) {
    const auto x_q = fe_values.quadrature_point(q);

    /** @note Evaluating coefficients via @p std::function inside the innermost
     * quadrature loop prevents compiler inlining and does not maximize
     * matrix-free throughput. */
    const auto mu_loc = mu_func(x_q);
    const auto beta_loc = beta_func(x_q);
    const auto gamma_loc = gamma_func(x_q);

    const auto div_beta_loc =
        beta_func(x_q).divergence(eps_vec, inv_two_eps_vec);

    const auto u = fe_values.get_value(q);
    const auto grad_u = fe_values.get_gradient(q);

    // Diffusion term tested against grad(v): mu * grad(u).
    fe_values.submit_gradient(mu_loc * grad_u, q);

    // Advection and conservative reaction terms tested against v:
    // (beta . grad(u)) + (gamma + div(beta)) * u.
    fe_values.submit_value(
        scalar_product(beta_loc, grad_u) + (gamma_loc + div_beta_loc) * u, q);
  }

  fe_values.integrate(EvaluationFlags::values | EvaluationFlags::gradients);
}

template class ADROperator<2, 1, double>;
template class ADROperator<2, 2, double>;
template class ADROperator<2, 3, double>;
template class ADROperator<3, 1, double>;
template class ADROperator<3, 2, double>;
template class ADROperator<3, 3, double>;
