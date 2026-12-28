#include "ADROperator.hpp"

#include <deal.II/base/tensor.h>
#include <deal.II/matrix_free/evaluation_flags.h>
#include <deal.II/matrix_free/fe_evaluation.h>

using namespace dealii;

/**
 * @details Uses @p cell_loop to zero @p dst, handle MPI ghost updates, and
 * dispatch @p local_apply over all cell batches.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::vmult(
    LinearAlgebra::distributed::Vector<Number>& dst,
    const LinearAlgebra::distributed::Vector<Number>& src) const {
  data.cell_loop(&ADROperator::local_apply, this, dst, src, /*zero_dst=*/true);
}

/**
 * @details Evaluates values and gradients with sum-factorization, applies the
 * diffusion, advection, and reaction terms at quadrature points, and scatters
 * the integrated contributions back into @p dst.
 */
template <int dim, int fe_degree, typename Number>
void ADROperator<dim, fe_degree, Number>::local_apply(
    const MatrixFree<dim, Number>& mf_data,
    LinearAlgebra::distributed::Vector<Number>& dst,
    const LinearAlgebra::distributed::Vector<Number>& src,
    const std::pair<unsigned int, unsigned int>& cell_range) const {
  FEEvaluation<dim, fe_degree, fe_degree + 1, 1, Number> phi(mf_data);

  for (unsigned int cell = cell_range.first; cell < cell_range.second; ++cell) {
    // 1. Punta FEEvaluation al batch di celle corrente
    phi.reinit(cell);

    // 2. Gather dei DoF da src (applicando i vincoli) + 3. Sum-factorization
    //    per interpolare sia i valori (u) sia i gradienti (grad u) nei punti q
    phi.gather_evaluate(src,
                        EvaluationFlags::values | EvaluationFlags::gradients);

    // 4. Operazione punto-per-punto sui punti di quadratura (vettorizzata SIMD)
    for (const unsigned int q : phi.quadrature_point_indices()) {
      const auto u = phi.get_value(q);
      const auto grad_u = phi.get_gradient(q);

      // Coefficienti valutati/precalcolati come VectorizedArray<Number>
      const auto mu = diffusion_coeff(cell, q);
      const auto beta =
          advection_field(cell, q);  // Tensor<1, dim, VectorizedArray<Number>>
      const auto gamma = reaction_coeff(cell, q);

      // Contributo da testare contro grad(v): mu * grad(u)
      phi.submit_gradient(mu * grad_u, q);

      // Contributo da testare contro v: (beta . grad(u)) + gamma * u
      phi.submit_value(scalar_product(beta, grad_u) + gamma * u, q);
    }

    // 5. Moltiplicazione per JxW, sum-factorization trasposta e scatter-add su
    //    dst
    phi.integrate_scatter(EvaluationFlags::values | EvaluationFlags::gradients,
                          dst);
  }
}
