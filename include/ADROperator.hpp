#ifndef ADR_OPERATOR_HPP
#define ADR_OPERATOR_HPP

#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/operators.h>

#include <utility>

/** Matrix-free operator for the advection--diffusion--reaction problem. */
template <int dim, int fe_degree, typename Number = double>
class ADROperator
    : public dealii::MatrixFreeOperators::Base<
          dim, dealii::LinearAlgebra::distributed::Vector<Number>> {
 public:
  using value_type = Number;
  using VectorType = dealii::LinearAlgebra::distributed::Vector<Number>;

  /** Default constructor. */
  ADROperator() = default;

  /** Compute the inverse diagonal entries of the operator for
   * preconditioning. */
  void compute_diagonal() override;

 private:
  /** Add the action of the ADR operator on @p src into @p dst. */
  void apply_add(VectorType& dst, const VectorType& src) const override;

  /** Loop over a range of cell batches and accumulate local contributions. */
  void local_apply(
      const dealii::MatrixFree<dim, Number>& data, VectorType& dst,
      const VectorType& src,
      const std::pair<unsigned int, unsigned int>& cell_range) const;

  /** Evaluate the ADR weak form at quadrature points on a single cell batch. */
  void local_apply_cell(dealii::FEEvaluation<dim, fe_degree, fe_degree + 1, 1,
                                             Number>& fe_values) const;
};

#endif
