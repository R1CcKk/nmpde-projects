#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/function.h>
#include <deal.II/base/timer.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/precondition.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>

#include <deal.II/multigrid/multigrid.h>
#include <deal.II/multigrid/mg_transfer_matrix_free.h>
#include <deal.II/multigrid/mg_tools.h>
#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_smoother.h>
#include <deal.II/multigrid/mg_matrix.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <deal.II/matrix_free/matrix_free.h>
#include <deal.II/matrix_free/operators.h>
#include <deal.II/matrix_free/fe_evaluation.h>

#include <iostream>
#include <fstream>

using namespace dealii; 

namespace {
    constexpr types::boundary_id dirichlet_boundary_id = 0;
} 

template<int dim> 
class MF
{
    public: 
        using Value = std::function<double(const dealii::Point<dim>&)>; 
        using Vec = std::function<dealii::Tensor<1, dim>(const dealii::Point<dim>&)>; 
        using VectorType = dealii::LinearAlgebra::distributed::Vector<double>;
        MF
        (
            MPI_Comm communicator, const SimulationParameters& parameters,
            const Value mu_,
            const Vec &beta_,
            const Value div_beta_,
            const Value gamma_,
            const Value f_,
            const Value g_,
            const Value h_ 
        ) : communicator(communicator),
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
            dof_handler(mesh) 
        {}

        void setup(); 
        void mf(); 
        void vmult(VectorType &dst, const VectorType &src) const;

    protected:
        static constexpr dealii::types::boundary_id dirichlet_boundary_id = 0;

        class FunctionG : public dealii::Function<dim> 
        {
            public:
                explicit FunctionG(
                    const std::function<double(const dealii::Point<dim>&)>& g_) : g(g_) {}

                double value(const dealii::Point<dim>& p, const unsigned int /*component*/ = 0) const override { return g(p);}

            private:
                const std::function<double(const dealii::Point<dim>&)>& g;
        };
        
        void make_grid();
        void setup_dofs();
        void assemble_rhs();
        void solve();

        void apply_add(VectorType &dst, const VectorType &src) const;


        // MPI parallel. /////////////////////////////////////////////////////////////
        MPI_Comm communicator;
        const unsigned int mpi_size;
        const unsigned int mpi_rank;
        dealii::ConditionalOStream pcout;

        // Problem definition. ///////////////////////////////////////////////////////
        const SimulationParameters parameters;
        const Value mu;
        const Vec beta;
        const Value div_beta;
        const Value gamma;
        const Value f;
        const Value g;
        const Value h;

        // Discretization. ///////////////////////////////////////////////////////////
        dealii::parallel::distributed::Triangulation<dim> mesh;
        const dealii::MappingQ1<dim> mapping;
        const dealii::FE_Q<dim> fe;
        const dealii::QGauss<dim> quadrature_formula;
        const dealii::QGauss<dim - 1> quadrature_boundary;
        dealii::DoFHandler<dim> dof_handler;

        dealii::IndexSet locally_owned_dofs;
        dealii::IndexSet locally_relevant_dofs;

        dealii::AffineConstraints<double> homogeneous_constraints;
        dealii::AffineConstraints<double> dirichlet_constraints;

        dealii::MatrixFree<dim, double> matrix_free;
        VectorType mf_solution;
        VectorType mf_rhs;
        VectorType mf_lifting;
        
}; 