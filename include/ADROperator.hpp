#ifndef ADR_OPERATOR_HPP
#define ADR_OPERATOR_HPP

#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/matrix_free/matrix_free.h>

#include <utility>

/** Matrix-free operator for the advection--diffusion--reaction problem. */
template <int dim, int fe_degree, typename Number = double>
class ADROperator {
 public:
  // TODO: inizializzazione di data (MatrixFree) e dei coefficienti.

  /** Apply the matrix-free ADR operator to @p src and store the result in
   * @p dst. */
  void vmult(dealii::LinearAlgebra::distributed::Vector<Number>& dst,
             const dealii::LinearAlgebra::distributed::Vector<Number>& src)
      const;

 private:
  /** Evaluate the cell-local ADR operator on the given range of cell batches.
   */
  void local_apply(
      const dealii::MatrixFree<dim, Number>& mf_data,
      dealii::LinearAlgebra::distributed::Vector<Number>& dst,
      const dealii::LinearAlgebra::distributed::Vector<Number>& src,
      const std::pair<unsigned int, unsigned int>& cell_range) const;

  dealii::MatrixFree<dim, Number> data;
};

#endif
