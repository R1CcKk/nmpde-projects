#ifndef ADR_OPERATOR_HPP
#define ADR_OPERATOR_HPP

#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/vectorization.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/operators.h>

#include <functional>
#include <utility>

/** Matrix-free operator for the advection--diffusion--reaction problem. */
template <int dim, int fe_degree, typename Number = double>
class ADROperator
    : public dealii::MatrixFreeOperators::Base<
          dim, dealii::LinearAlgebra::distributed::Vector<Number>> {
 public:
  using value_type = Number;
  using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;
  using ScalarCoefficient = std::function<dealii::VectorizedArray<Number>(
      const dealii::Point<dim, dealii::VectorizedArray<Number>>&)>;
  using VectorCoefficient =
      std::function<dealii::Tensor<1, dim, dealii::VectorizedArray<Number>>(
          const dealii::Point<dim, dealii::VectorizedArray<Number>>&)>;

  /** Default constructor. */
  ADROperator() = default;

  /** Set vectorized coefficient functions, including the divergence of
   * the advection field. */
  void set_coefficients(const ScalarCoefficient& mu_func,
                        const VectorCoefficient& beta_func,
                        const ScalarCoefficient& div_beta_func,
                        const ScalarCoefficient& gamma_func);

  /** Compute the inverse diagonal entries of the operator for
   * preconditioning. */
  void compute_diagonal() override;

 private:
  /** Add the action of the ADR operator on @p src into @p dst. */
  void apply_add(VectorType& dst, const VectorType& src) const override;

  /** Guard against transpose operator calls on the non-symmetric ADR
   * operator. */
  void Tapply_add(VectorType& dst, const VectorType& src) const override;

  /** Loop over a range of cell batches and accumulate local contributions. */
  void local_apply(
      const dealii::MatrixFree<dim, Number>& data, VectorType& dst,
      const VectorType& src,
      const std::pair<unsigned int, unsigned int>& cell_range) const;

  /** Evaluate the ADR weak form at quadrature points on a single cell batch. */
  void local_apply_cell(
      dealii::FEEvaluation<dim, fe_degree, fe_degree + 1, 1, Number>& fe_values)
      const;

  ScalarCoefficient mu_func;
  VectorCoefficient beta_func;
  ScalarCoefficient div_beta_func;
  ScalarCoefficient gamma_func;
};

#endif
