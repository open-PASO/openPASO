"""Linear elasticity templates for deal.II.

Based on deal.II tutorial step-8.
"""

from ..._placeholders import count, is_placeholder, value as _v


def _elasticity_2d(params: dict) -> str:
    """FORMAT TEMPLATE: generates a compilable deal.II C++ program.

    Every problem value is a SET_<name> placeholder unless params give it;
    determine each one for your specific problem.
    Based on deal.II step-8.
    """
    degree = _v(params, ("degree", "order"), count)        # FE_Q degree: 1 Q1, 2 Q2
    # (a "refinements" value was read here and entered no text: the program never refines; dropped)
    E_val = _v(params, "E")
    nu_val = _v(params, "nu")
    lx = _v(params, "lx")                                 # domain [0, lx] x [0, ly]
    ly = _v(params, "ly")
    nx_cells = _v(params, "nx", count)                      # cells along x and y
    ny_cells = _v(params, "ny", count)
    f_x, f_y = _v(params, "f_x"), _v(params, "f_y")      # body force components
    u_left_x, u_left_y = _v(params, "u_left_x"), _v(params, "u_left_y")   # the support: the left edge's displacement
    # the C++ unsigned suffix u goes on a given count only, so a placeholder stays a clean name
    nx_u = nx_cells if is_placeholder(nx_cells) else f"{nx_cells}u"
    ny_u = ny_cells if is_placeholder(ny_cells) else f"{ny_cells}u"
    return f'''\
/* Linear elasticity — based on deal.II step-8
 * 2D plane strain, the left edge's displacement given (the support), a body force
 */
#include <deal.II/base/logstream.h>
#include <deal.II/base/revision.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/function.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/component_mask.h>
#include <fstream>
#include <iostream>

using namespace dealii;

// Body force — set direction and magnitude for your problem
template <int dim>
class BodyForce : public Function<dim>
{{
public:
  BodyForce() : Function<dim>(dim) {{}}
  virtual void vector_value(const Point<dim> &, Vector<double> &values) const override
  {{
    values    = {f_x};
    values[1] = {f_y}; // downward
  }}
}};

int main()
{{
  deallog.depth_console(2);   // and SolverControl at its defaults: a log flag adds a line per iteration
  // the library's own line, its version and git revision from its headers, so the console shows
  // which code ran whatever the solve (a direct one prints none)
  deallog << DEAL_II_PACKAGE_NAME << ' ' << DEAL_II_PACKAGE_VERSION << ", git revision " << DEAL_II_GIT_REVISION
          << std::endl;
  const int dim = 2;

  // Domain
  Triangulation<dim> triangulation;
  GridGenerator::subdivided_hyper_rectangle(triangulation,
    {{{nx_u}, {ny_u}}}, Point<dim>(0, 0), Point<dim>({lx}, {ly}), true /*colorize*/);

  FESystem<dim> fe(FE_Q<dim>({degree}), dim);
  DoFHandler<dim> dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);

  std::cout << "Number of DOFs: " << dof_handler.n_dofs() << std::endl;

  // Sparsity
  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_sparsity_pattern(dof_handler, dsp);
  SparsityPattern sparsity_pattern;
  sparsity_pattern.copy_from(dsp);

  SparseMatrix<double> system_matrix;
  system_matrix.reinit(sparsity_pattern);
  Vector<double> solution(dof_handler.n_dofs());
  Vector<double> system_rhs(dof_handler.n_dofs());

  // Material
  const double E  = {E_val};
  const double nu = {nu_val};
  const double mu     = E / (2.0 * (1.0 + nu));
  const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));

  // Assemble
  QGauss<dim> quadrature(fe.degree + 1);
  FEValues<dim> fe_values(fe, quadrature,
    update_values | update_gradients | update_quadrature_points | update_JxW_values);

  const unsigned int dpc = fe.n_dofs_per_cell();
  FullMatrix<double> cell_matrix(dpc, dpc);
  Vector<double>     cell_rhs(dpc);
  std::vector<types::global_dof_index> local_dof_indices(dpc);

  BodyForce<dim> body_force;

  for (const auto &cell : dof_handler.active_cell_iterators())
    {{
      fe_values.reinit(cell);
      cell_matrix = 0;
      cell_rhs    = 0;

      for (unsigned int q = 0; q < quadrature.size(); ++q)
        {{
          // Body force at quadrature point
          Vector<double> f_val(dim);
          body_force.vector_value(fe_values.quadrature_point(q), f_val);

          for (unsigned int i = 0; i < dpc; ++i)
            {{
              const unsigned int ci = fe.system_to_component_index(i).first;

              for (unsigned int j = 0; j < dpc; ++j)
                {{
                  const unsigned int cj = fe.system_to_component_index(j).first;

                  // step-8's cell matrix, the same for dim = 2 and dim = 3 (only dim changes):
                  // lambda d_ci phi_i d_cj phi_j + mu delta_(ci cj) grad phi_i . grad phi_j + mu d_cj phi_i d_ci phi_j
                  cell_matrix(i, j) +=
                    (fe_values.shape_grad(i, q)[ci] *
                     fe_values.shape_grad(j, q)[cj] * lambda
                     +
                     fe_values.shape_grad(i, q) *
                     fe_values.shape_grad(j, q) *
                     (ci == cj ? mu : 0.0)
                     +
                     fe_values.shape_grad(i, q)[cj] *
                     fe_values.shape_grad(j, q)[ci] * mu
                    ) * fe_values.JxW(q);
                }}

              cell_rhs(i) += fe_values.shape_value(i, q) * f_val[ci] *
                             fe_values.JxW(q);
            }}
        }}

      cell->get_dof_indices(local_dof_indices);
      for (unsigned int i = 0; i < dpc; ++i)
        {{
          for (unsigned int j = 0; j < dpc; ++j)
            system_matrix.add(local_dof_indices[i],
                              local_dof_indices[j],
                              cell_matrix(i, j));
          system_rhs(local_dof_indices[i]) += cell_rhs(i);
        }}
    }}

  // BC: the support on the left edge (x=0), its displacement given
  std::map<types::global_dof_index, double> boundary_values;
  // Left boundary = id 0 for hyper_rectangle
  VectorTools::interpolate_boundary_values(dof_handler,
    0, Functions::ConstantFunction<dim>(std::vector<double>{{{u_left_x}, {u_left_y}}}), boundary_values);
  MatrixTools::apply_boundary_values(boundary_values,
    system_matrix, solution, system_rhs);

  // Solve
  SolverControl solver_control(5000, 1e-12);
  SolverCG<Vector<double>> solver(solver_control);
  solver.solve(system_matrix, solution, system_rhs, PreconditionIdentity());

  std::cout << "Solver converged in " << solver_control.last_step()
            << " iterations." << std::endl;

  // Output
  DataOut<dim> data_out;
  data_out.attach_dof_handler(dof_handler);
  std::vector<std::string> names = {{"ux", "uy"}};
  data_out.add_data_vector(solution, names);
  data_out.build_patches();

  std::ofstream output("result.vtu");
  data_out.write_vtu(output);

  std::cout << "Output written to result.vtu" << std::endl;
  return 0;
}}
'''


def _elasticity_3d(params: dict) -> str:
    """FORMAT TEMPLATE: generates a compilable deal.II C++ program, linear elasticity in 3-D.

    Every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific
    problem. The program is written for any dimension (dim = 3 here): the operator through FEValuesExtractors, the
    boundary data on every colorized boundary id, AffineConstraints, CG with SSOR, deal.II's own console line first,
    the dof count, and the field at the points of a file read inside the program by VectorTools::point_value.
    """
    degree = _v(params, ("degree", "order"), count)        # FE_Q degree: 1 Q1, 2 Q2
    lam, mu = _v(params, "lam"), _v(params, "mu")          # Lame parameters
    x0, x1 = _v(params, "x0"), _v(params, "x1")            # the box (x0, x1) x (y0, y1) x (z0, z1)
    y0, y1 = _v(params, "y0"), _v(params, "y1")
    z0, z1 = _v(params, "z0"), _v(params, "z1")
    # the body force and the boundary data: C++ expressions of x, y, z (a number is one too)
    f_x, f_y, f_z = _v(params, "source_ux"), _v(params, "source_uy"), _v(params, "source_uz")
    g_x, g_y, g_z = _v(params, "u_outer_x"), _v(params, "u_outer_y"), _v(params, "u_outer_z")
    return f'''\
/* Linear elasticity, -div(sigma(u)) = f in a box, u = g on its whole boundary,
 * sigma(u) = 2 mu eps(u) + lambda tr(eps(u)) I -- based on deal.II step-8. main() is written for any dim; dim = 3
 * here, and the data above main() (the box, f and g) is the 3-D problem's.
 * One level per run:
 *   ./<program> <k> <cells along x> <cells along y> <cells along z> <points.csv> <values.csv> > <the level's log> 2>&1
 * It solves on the box with those cells, prints deal.II's own line, the dof count and the solve, and writes
 * <values.csv>: the field at every point of <points.csv> (a header line, then x,y,z first on each row), read inside
 * this program by VectorTools::point_value; and solution_level<k>.vtu, the field for viewing (single precision).
 */
#include <deal.II/base/function.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/revision.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace dealii;
constexpr int dim = 3;

// THE PROBLEM'S DATA: each SET_<name> is a value of your problem
const double lambda = {lam}, mu = {mu};
const double lo[dim] = {{{x0}, {y0}, {z0}}};      // the box: lo[d] < x_d < hi[d]
const double hi[dim] = {{{x1}, {y1}, {z1}}};

// the body force f, one component per line, a C++ expression of x, y, z (pow(x, 3) for x**3)
class BodyForce : public Function<dim>
{{
public:
  BodyForce() : Function<dim>(dim) {{}}
  void vector_value(const Point<dim> &p, Vector<double> &v) const override
  {{
    const double x = p[0], y = p[1], z = p[2];
    v[0] = {f_x};
    v[1] = {f_y};
    v[2] = {f_z};
  }}
}};

// the displacement g the boundary holds, one component per line, a C++ expression of x, y, z
class BoundaryData : public Function<dim>
{{
public:
  BoundaryData() : Function<dim>(dim) {{}}
  void vector_value(const Point<dim> &p, Vector<double> &v) const override
  {{
    const double x = p[0], y = p[1], z = p[2];
    v[0] = {g_x};
    v[1] = {g_y};
    v[2] = {g_z};
  }}
}};

int main(int argc, char **argv)
{{
  deallog.depth_console(2);   // and SolverControl at its defaults: a log flag adds a line per iteration
  // the library's own line, its version and git revision from its headers, so the console shows
  // which code ran whatever the solve
  deallog << DEAL_II_PACKAGE_NAME << ' ' << DEAL_II_PACKAGE_VERSION << ", git revision " << DEAL_II_GIT_REVISION
          << std::endl;
  if (argc != dim + 4)
    {{
      std::cerr << "usage: " << argv[0] << " <k> <cells along each of the " << dim
                << " axes> <points.csv> <values.csv>" << std::endl;
      return 2;
    }}
  const std::string level = argv[1];
  std::vector<unsigned int> cells(dim);
  Point<dim> p_lo, p_hi;      // set coordinate by coordinate: Point<3>(L) is the origin
  for (unsigned int d = 0; d < dim; ++d)
    {{
      cells[d] = std::stoul(argv[2 + d]);
      p_lo[d] = lo[d];
      p_hi[d] = hi[d];
    }}

  Triangulation<dim> triangulation;
  // colorize = true: boundary id 2 d on the face x_d = lo[d], id 2 d + 1 on x_d = hi[d]
  GridGenerator::subdivided_hyper_rectangle(triangulation, cells, p_lo, p_hi, true);

  const FESystem<dim> fe(FE_Q<dim>({degree}), dim);
  DoFHandler<dim> dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);
  std::cout << "NDOF = " << dof_handler.n_dofs() << std::endl;   // every dof, the held ones included

  // the boundary data on EVERY colorized id, 0 .. 2 dim - 1, the whole boundary: an id left out leaves its face free
  AffineConstraints<double> constraints;
  for (types::boundary_id id = 0; id < 2 * dim; ++id)
    VectorTools::interpolate_boundary_values(dof_handler, id, BoundaryData(), constraints);
  constraints.close();

  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, false);
  SparsityPattern sparsity_pattern;
  sparsity_pattern.copy_from(dsp);
  SparseMatrix<double> system_matrix(sparsity_pattern);
  Vector<double> solution(dof_handler.n_dofs());
  Vector<double> system_rhs(dof_handler.n_dofs());

  // the form 2 mu eps(u):eps(v) + lambda div(u) div(v) and the load f.v, read through the vector extractor;
  // the Gauss rule has degree + 2 points in each direction
  const QGauss<dim> quadrature(fe.degree + 2);
  FEValues<dim> fe_values(fe, quadrature,
                          update_values | update_gradients | update_quadrature_points | update_JxW_values);
  const FEValuesExtractors::Vector displacement(0);
  const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  Vector<double> cell_rhs(dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
  const BodyForce body_force;
  Vector<double> f(dim);
  for (const auto &cell : dof_handler.active_cell_iterators())
    {{
      fe_values.reinit(cell);
      cell_matrix = 0;
      cell_rhs = 0;
      for (const unsigned int q : fe_values.quadrature_point_indices())
        {{
          body_force.vector_value(fe_values.quadrature_point(q), f);
          Tensor<1, dim> f_q;
          for (unsigned int d = 0; d < dim; ++d)
            f_q[d] = f[d];
          for (const unsigned int i : fe_values.dof_indices())
            {{
              const SymmetricTensor<2, dim> eps_i = fe_values[displacement].symmetric_gradient(i, q);
              const double div_i = fe_values[displacement].divergence(i, q);
              for (const unsigned int j : fe_values.dof_indices())
                cell_matrix(i, j) += (2.0 * mu * scalar_product(eps_i, fe_values[displacement].symmetric_gradient(j, q))
                                      + lambda * div_i * fe_values[displacement].divergence(j, q))
                                     * fe_values.JxW(q);
              cell_rhs(i) += fe_values[displacement].value(i, q) * f_q * fe_values.JxW(q);
            }}
        }}
      cell->get_dof_indices(local_dof_indices);
      // the held rows take the boundary data here, and the other rows the held values' share
      constraints.distribute_local_to_global(cell_matrix, cell_rhs, local_dof_indices, system_matrix, system_rhs);
    }}

  // CG with SSOR; it stops where the residual's 2-norm is 1e-12 of the right-hand side's
  SolverControl solver_control(100000, 1e-12 * system_rhs.l2_norm());
  SolverCG<Vector<double>> solver(solver_control);
  PreconditionSSOR<SparseMatrix<double>> preconditioner;
  preconditioner.initialize(system_matrix, 1.2);
  solver.solve(system_matrix, solution, system_rhs, preconditioner);
  constraints.distribute(solution);
  std::cout << "CG converged in " << solver_control.last_step() << " steps, residual "
            << solver_control.last_value() << " (tolerance " << solver_control.tolerance() << ")" << std::endl;

  // the field at the points of <points.csv>, read inside this program by deal.II's own point evaluation: the vector
  // form VectorTools::point_value(dof_handler, solution, p, values), values one entry per component
  std::ifstream points_in(argv[2 + dim]);
  if (!points_in)
    {{
      std::cerr << "cannot read " << argv[2 + dim] << std::endl;
      return 1;
    }}
  std::ofstream values_out(argv[3 + dim]);
  const char *axis[3] = {{"x", "y", "z"}};
  for (unsigned int d = 0; d < dim; ++d)
    values_out << axis[d] << ", ";
  for (unsigned int d = 0; d < dim; ++d)
    values_out << "u" << axis[d] << (d + 1 < dim ? ", " : "\\n");
  values_out << std::scientific << std::setprecision(16);      // 17 significant digits
  std::string line;
  std::getline(points_in, line);                               // the header
  Vector<double> u_p(dim);
  unsigned int n_points = 0;
  while (std::getline(points_in, line))
    {{
      if (line.find_first_not_of(" \\t\\r") == std::string::npos)
        continue;
      std::replace(line.begin(), line.end(), ',', ' ');
      std::istringstream row(line);
      Point<dim> p;
      for (unsigned int d = 0; d < dim; ++d)
        row >> p[d];
      VectorTools::point_value(dof_handler, solution, p, u_p);
      for (unsigned int d = 0; d < dim; ++d)
        values_out << p[d] << ", ";
      for (unsigned int d = 0; d < dim; ++d)
        values_out << u_p[d] << (d + 1 < dim ? ", " : "\\n");
      ++n_points;
    }}
  std::cout << n_points << " points written to " << argv[3 + dim] << std::endl;

  DataOut<dim> data_out;
  data_out.attach_dof_handler(dof_handler);
  std::vector<std::string> names;
  for (unsigned int d = 0; d < dim; ++d)
    names.push_back(std::string("u") + axis[d]);
  data_out.add_data_vector(solution, names);
  data_out.build_patches();
  std::ofstream vtu("solution_level" + level + ".vtu");
  data_out.write_vtu(vtu);
  return 0;
}}
'''


def _elasticity_thick_beam(params: dict) -> str:
    """FORMAT TEMPLATE: generates a compilable deal.II C++ program.

    Every problem value is a SET_<name> placeholder unless params give it;
    determine each one for your specific problem.
    """
    degree = _v(params, ("degree", "order"), count)        # FE_Q degree: 1 Q1, 2 Q2
    lx = _v(params, "lx")                                 # domain [0, lx] x [0, ly]
    ly = _v(params, "ly")
    E = _v(params, "E")
    nu = _v(params, "nu")
    nx = _v(params, "nx", count)                            # cells along x and y
    ny = _v(params, "ny", count)
    f_x, f_y = _v(params, "f_x"), _v(params, "f_y")      # body force components
    u_left_x, u_left_y = _v(params, "u_left_x"), _v(params, "u_left_y")   # the support: the left edge's displacement
    # "LXxLY" in the header: a space keeps two placeholders apart; given values render as before
    size = (f"{lx} x {ly}" if is_placeholder(lx) or is_placeholder(ly) else f"{lx}x{ly}")
    # the C++ unsigned suffix u goes on a given count only, so a placeholder stays a clean name
    nx_u, ny_u = (nx if is_placeholder(nx) else f"{nx}u"), (ny if is_placeholder(ny) else f"{ny}u")
    return f'''\
/* Linear elasticity on {size} domain — deal.II
 * The left edge's displacement given (the support), a body force.
 */
#include <deal.II/base/logstream.h>
#include <deal.II/base/revision.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/function.h>
#include <deal.II/fe/fe_values.h>
#include <fstream>
#include <iostream>

using namespace dealii;

template <int dim>
class BodyForce : public Function<dim>
{{
public:
  BodyForce() : Function<dim>(dim) {{}}
  virtual void vector_value(const Point<dim> &, Vector<double> &values) const override
  {{
    values = {f_x};
    values[1] = {f_y};
  }}
}};

int main()
{{
  deallog.depth_console(2);   // and SolverControl at its defaults: a log flag adds a line per iteration
  // the library's own line, its version and git revision from its headers, so the console shows
  // which code ran whatever the solve (a direct one prints none)
  deallog << DEAL_II_PACKAGE_NAME << ' ' << DEAL_II_PACKAGE_VERSION << ", git revision " << DEAL_II_GIT_REVISION
          << std::endl;
  const int dim = 2;
  Triangulation<dim> triangulation;
  GridGenerator::subdivided_hyper_rectangle(triangulation,
    {{{nx_u}, {ny_u}}}, Point<dim>(0, 0), Point<dim>({lx}, {ly}), true /*colorize*/);

  FESystem<dim> fe(FE_Q<dim>({degree}), dim);
  DoFHandler<dim> dof_handler(triangulation);
  dof_handler.distribute_dofs(fe);
  std::cout << "DOFs: " << dof_handler.n_dofs() << std::endl;

  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_sparsity_pattern(dof_handler, dsp);
  SparsityPattern sparsity_pattern;
  sparsity_pattern.copy_from(dsp);

  SparseMatrix<double> system_matrix;
  system_matrix.reinit(sparsity_pattern);
  Vector<double> solution(dof_handler.n_dofs());
  Vector<double> system_rhs(dof_handler.n_dofs());

  const double E  = {E};
  const double nu = {nu};
  const double mu     = E / (2.0 * (1.0 + nu));
  const double lambda = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));

  QGauss<dim> quadrature(fe.degree + 1);
  FEValues<dim> fe_values(fe, quadrature,
    update_values | update_gradients | update_quadrature_points | update_JxW_values);

  const unsigned int dpc = fe.n_dofs_per_cell();
  FullMatrix<double> cell_matrix(dpc, dpc);
  Vector<double> cell_rhs(dpc);
  std::vector<types::global_dof_index> local_dof_indices(dpc);
  BodyForce<dim> body_force;

  for (const auto &cell : dof_handler.active_cell_iterators())
    {{
      fe_values.reinit(cell);
      cell_matrix = 0; cell_rhs = 0;
      for (unsigned int q = 0; q < quadrature.size(); ++q)
        {{
          Vector<double> f_val(dim);
          body_force.vector_value(fe_values.quadrature_point(q), f_val);
          for (unsigned int i = 0; i < dpc; ++i)
            {{
              const unsigned int ci = fe.system_to_component_index(i).first;
              for (unsigned int j = 0; j < dpc; ++j)
                {{
                  const unsigned int cj = fe.system_to_component_index(j).first;
                  // step-8's cell matrix, the same for dim = 2 and dim = 3 (only dim changes):
                  // lambda d_ci phi_i d_cj phi_j + mu delta_(ci cj) grad phi_i . grad phi_j + mu d_cj phi_i d_ci phi_j
                  cell_matrix(i, j) +=
                    (fe_values.shape_grad(i, q)[ci] *
                     fe_values.shape_grad(j, q)[cj] * lambda
                     + fe_values.shape_grad(i, q) *
                       fe_values.shape_grad(j, q) * (ci == cj ? mu : 0.0)
                     + fe_values.shape_grad(i, q)[cj] *
                       fe_values.shape_grad(j, q)[ci] * mu
                    ) * fe_values.JxW(q);
                }}
              cell_rhs(i) += fe_values.shape_value(i, q) * f_val[ci] * fe_values.JxW(q);
            }}
        }}
      cell->get_dof_indices(local_dof_indices);
      for (unsigned int i = 0; i < dpc; ++i)
        {{
          for (unsigned int j = 0; j < dpc; ++j)
            system_matrix.add(local_dof_indices[i], local_dof_indices[j], cell_matrix(i, j));
          system_rhs(local_dof_indices[i]) += cell_rhs(i);
        }}
    }}

  std::map<types::global_dof_index, double> boundary_values;
  VectorTools::interpolate_boundary_values(dof_handler, 0,
    Functions::ConstantFunction<dim>(std::vector<double>{{{u_left_x}, {u_left_y}}}), boundary_values);   // the support
  MatrixTools::apply_boundary_values(boundary_values, system_matrix, solution, system_rhs);

  SolverControl solver_control(5000, 1e-12);
  SolverCG<Vector<double>> solver(solver_control);
  solver.solve(system_matrix, solution, system_rhs, PreconditionIdentity());

  std::cout << "Solver: " << solver_control.last_step() << " iterations" << std::endl;

  DataOut<dim> data_out;
  data_out.attach_dof_handler(dof_handler);
  std::vector<std::string> names = {{"ux", "uy"}};
  data_out.add_data_vector(solution, names);
  data_out.build_patches();
  std::ofstream output("result.vtu");
  data_out.write_vtu(output);
  return 0;
}}
'''


# ── Knowledge ────────────────────────────────────────────────────────────

KNOWLEDGE = {
    "description": "Linear elasticity (step-8, step-17 parallel, step-18 quasi-static)",
    "tutorial_steps": ["step-8 (basic)", "step-17 (MPI parallel)", "step-18 (incremental)"],
    "function_space": "FESystem<dim>(FE_Q<dim>(1), dim) — vector Lagrange",
    "solver": "CG + PreconditionSSOR (serial), SolverCG + BoomerAMG (parallel)",
    # ── Structured catalog keys, post-canonical-element refactor.
    #    Each entry is { class_name: physics-keyed applicability
    #    note }. The canonical class description / header / version
    #    gate lives in `backends.dealii.element_catalog.ELEMENTS`;
    #    `get_knowledge('linear_elasticity')` joins them at
    #    retrieval time. Encoded 2026-05-31; refactored after the
    #    senior-AI-scientist critic flagged per-physics duplication
    #    as the top-1 risk.
    "elements": {
        "FE_Q":
            "Default for linear elasticity. Wrap as "
            "FESystem<dim>(FE_Q<dim>(degree), dim) for the vector "
            "displacement field. degree=2 strongly preferred when "
            "the Poisson ratio approaches 0.5 to avoid volumetric "
            "locking; degree=1 is fine away from that limit.",
        "FE_Q_Bubbles":
            "Useful when elasticity is paired with an "
            "incompressible Stokes pressure (FSI / poromechanics) — "
            "the bubble enrichment helps LBB stability without "
            "dropping to a full mixed formulation.",
        "FE_Q_Hierarchical":
            "Use when running p-adaptive refinement during load "
            "stepping — coarse-level DoFs survive a polynomial-"
            "degree change.",
        "FE_Q_DG0":
            "Lumped-mass dynamics; the DG0 enrichment gives a "
            "diagonal block in the time-stepping matrix.",
        "FE_Bernstein":
            "Higher-p elasticity where mass-matrix conditioning "
            "matters (modal analysis, transient with implicit "
            "integration).",
        "FE_RannacherTurek":
            "Locking-free P1-non-conforming element on quads/hexes — "
            "the cheap alternative to degree-2 FE_Q for nearly-"
            "incompressible elasticity.",
        "FE_Nothing":
            "Placeholder inside FESystem on subdomains where "
            "displacement should be inactive (FSI solid region "
            "when modelling the fluid, or vice versa). Zero "
            "DoFs there, but you still need a manifold-id or "
            "hp::DoFHandler::active_fe_index switch to actually "
            "skip assembly.",
        "FESystem":
            "The vector wrapper. A bare FE_Q gives scalar u, "
            "NOT the displacement field — forgetting FESystem is "
            "the single most common deal.II elasticity bug.",
    },
    "mesh_generators": {
        "hyper_cube": "Smallest reproducer for any elasticity problem; the [0,1]^dim cube.",
        "hyper_rectangle": "Cantilever beams (typical {0,0}-{L,h}) — non-square aspect ratios.",
        "subdivided_hyper_rectangle": "Per-direction element counts; aspect-ratio control for beam tests.",
        "plate_with_a_hole": "Kirsch problem — classic stress-concentration-factor test.",
        "hyper_L": "Re-entrant corner — singularity-driven adaptive refinement benchmark.",
        "hyper_cube_with_cylindrical_hole": "3D generalisation of plate_with_a_hole.",
        "cylinder": "Axisymmetric beam tests, torsion problems.",
        "hyper_shell": "Pressure vessels — spherical / cylindrical shells.",
        "merge_triangulations": "Combine two domains for inclusion / dissimilar-material problems.",
    },
    "preconditioners": [
        "PreconditionSSOR<>          — serial default for symmetric positive-definite elasticity stiffness; cheap, works well up to ~10^5 DoFs",
        "PreconditionAMG / BoomerAMG — parallel AMG for >10^5 DoFs; via TrilinosWrappers (BoomerAMG is HYPRE through Trilinos)",
        "PreconditionJacobi          — diagonal scaling only; useful baseline when debugging convergence stall",
        "PreconditionChebyshev       — for smoothing inside multigrid; not a top-level preconditioner for direct CG use",
    ],
    "solvers": [
        "SolverCG<>                  — symmetric positive-definite stiffness; the canonical choice for linear elasticity",
        "SolverGMRES<>               — non-symmetric (rare in pure elasticity but needed when coupling with advection terms)",
        "SolverMinRes<>              — symmetric but indefinite; mixed displacement-pressure formulations",
    ],
    "pitfalls": [
                "[Syntax] Use FEValuesExtractors::Vector(0) for the "
        "displacement field in assembly: fe_values[u].symmetric_"
        "gradient(i, q) and fe_values[u].divergence(i, q) give the "
        "strain and volumetric parts directly. Plain "
        "fe_values.shape_value(i, q) returns ONE scalar component "
        "and silently ignores the vector structure. Signal: there is "
        "no exception named ExcSolverFail — that name does not exist in deal.II. When an "
        "iterative solver fails, deal.II throws "
        "SolverControl::NoConvergence, whose text is 'Iterative "
        "method reported convergence failure in step <N>. The "
        "residual in the last step was <R>.' — this AssertThrow is "
        "active in Release too, so it is a signal you can rely on in "
        "any build. Catch it and read e.last_step / e.last_residual: "
        "a residual that has GROWN relative to the starting value "
        "indicates a rank-deficient operator rather than a "
        "too-small iteration budget. Cheaper positive check before "
        "solving: with a correct vector assembly and all rigid-body "
        "modes constrained the operator is SPD, so a few CG "
        "iterations from a random start must reduce the residual "
        "monotonically.",
        "[Physics] Lame parameters: mu = E/(2(1+nu)), "
        "lambda = E*nu/((1+nu)(1-2nu)). Computing one and forgetting "
        "the other (or swapping their roles in the bilinear form) is "
        "a common silent error. Signal: tip displacement from "
        "DataOut differs from the Euler-Bernoulli reference "
        "u_max = P*L^3 / (3*E*I) by a constant factor (typically "
        "2-5x) that does NOT decrease with refinement; the ratio "
        "u_computed / u_reference is mesh-independent.",
        "[Physics] For plane stress, modify lambda to "
        "lambda_star = 2*mu*lambda/(2*mu+lambda). Code: "
        "`double lam_star = 2*mu*lam / (2*mu + lam);`. Forgetting this "
        "is plane STRAIN, not plane STRESS — the response is too stiff "
        "in 2D. Signal: tip deflection from `DataOut` on a cantilever "
        "2D beam is ~30% smaller than the Euler-Bernoulli reference "
        "P*L^3 / (3*E*I); the discrepancy is bias not noise — it "
        "persists under mesh refinement.",
        "[Syntax] Body force is added to cell_rhs via "
        "`fe_values[velocities].value(i,q)`. Using fe_values.shape_value "
        "alone gives the wrong scalar component. Signal: DataOut "
        "writes a displacement field where only the first component "
        "is non-zero (u_x has the expected gravity-driven profile, "
        "u_y is identically zero); per-component norm "
        "`solution.block(1).l2_norm() == 0` on a vector FESystem.",
        "[Integration] deal.II reads BOTH triangles and quads from "
        "Gmsh in 2D. `gmsh.option.setNumber"
        "('Mesh.RecombineAll', 1)` is a preference (tensor-product "
        "cells, matrix-free eligibility), NOT a requirement. "
        "Signal: after GridIn<2>::read_msh, count "
        "cell->n_vertices() over the active cells — 3 means "
        "triangles, 4 means quads; no exception is raised either "
        "way. Verified on deal.II 9.x with "
        "hand-written MSH 2.2 files: a 4-quad mesh (Gmsh element "
        "type 3) reads back as 4 quad cells and an 8-triangle mesh "
        "(type 2) as 8 triangle cells. The real constraint is downstream: a simplex "
        "mesh needs FE_SimplexP / FE_SimplexDGP plus QGaussSimplex, "
        "and everything downstream (FEValues, VectorTools, DataOut, "
        "KellyErrorEstimator) needs that mapping passed EXPLICITLY. "
        "(MatrixFree itself does support FE_SimplexP on a tet mesh "
        "on deal.II 9.8 — verified.) ('ONLY QUADS — no triangles' is wrong since deal.II 9.3 added simplex support, and it is no deal.II message.)",
        "[API] Gmsh element order != FE polynomial degree. ALWAYS use "
        "first-order geometry elements in Gmsh (default). The FE degree "
        "(Q1, Q2) is set in the C++ code via `FE_Q<dim>(degree)`. Do "
        "NOT set `Mesh.ElementOrder=2` in Gmsh — deal.II cannot read "
        "second-order geometry elements (Tri6, Quad9). Signal: GridIn "
        "reports \"The Element Identifier <9> is not supported in "
        "the deal.II library when reading meshes in 2 dimensions\" "
        "for Tri6, and the same message with <10> for Quad9 — those "
        "numbers are GMSH element types, captured verbatim from a "
        "real GridIn run. ('25' and '28' are VTK cell-type codes and never appear in a GridIn message.)",
        # New entries shipped with this encoding pass — each lifted
        # from concrete deal.II tutorials or upstream issues.
        "[Numerical] FE_Q<dim>(1) locks in nearly-incompressible "
        "elasticity (Poisson ratio approaching 0.5). The cure is "
        "FE_Q<dim>(2) or higher, or a mixed displacement-pressure "
        "formulation. "
        "THE TELL IS THE TREND UNDER REFINEMENT, NOT A NUMBER. "
        "Locking and ordinary discretisation error look identical on "
        "any single mesh; what separates them is that ordinary "
        "h-error closes quickly under uniform refinement and locking "
        "does not. Verified on a plane-strain, body-force-loaded "
        "cantilever, comparing FE_Q(1) and FE_Q(2) tip deflection "
        "against a converged high-order reference across four "
        "uniformly refined meshes: "
        "at nu = 0.3 the FE_Q(1) deficit fell steadily from roughly "
        "a third of the reference on the coarsest mesh to about one "
        "per cent on the finest — that is ordinary h-error, NOT locking; "
        "at nu = 0.499 FE_Q(1) started near three per cent of the "
        "reference and was still only about a third of it after "
        "three refinements — improving, but hopelessly slowly; "
        "at nu = 0.49999 FE_Q(1) sat near two per cent of the "
        "reference and did NOT move across the whole refinement "
        "sequence — fully locked. "
        "FE_Q(2) recovered the reference to well under one per cent on "
        "the finer meshes at every nu, and that is where the cure is "
        "visible; on the COARSEST mesh it is not within a few per cent "
        "and must not be quoted as such — measured 12.6 per cent short "
        "of the reference at nu = 0.49999 and 12.2 per cent at "
        "nu = 0.499 on the 8x1 mesh, improving to 0.7 per cent by the "
        "64x8 mesh. The cure holds, but it is itself mesh-dependent at "
        "the coarsest resolution, so do not read a single FE_Q(2) "
        "number as proof. "
        "Signal: solve the SAME problem on two or three uniformly "
        "refined meshes and watch the gap to a richer reference. A "
        "gap that shrinks by a large factor per refinement is "
        "discretisation error. A gap that stays put while nu is "
        "raised toward 0.5 is locking. Do not compare against a "
        "textbook Euler-Bernoulli value for this — the beam formula "
        "carries its own modelling error and hides the trend. "
        "CAVEAT on the nonconforming cure: FE_RannacherTurek is locking-free in theory but "
        "has no support points (has_support_points() == false), so "
        "VectorTools::interpolate_boundary_values on "
        "FESystem(FE_RannacherTurek<dim>(), dim) SEGFAULTS on a "
        "Release build (exit 139); on a Debug build the same call "
        "aborts with ExcFEHasNoSupportPoints, which opens 'You are "
        "trying to access the support points of a finite' and closes "
        "'which the corresponding tables have not been implemented.' "
        "— three adjacent literals at fe/fe.h:2441-2443 that read as "
        "one sentence: You are trying to access the support points of "
        "a finite element that either has no support points at all, "
        "or for which the corresponding tables have not been "
        "implemented. Use VectorTools::project_boundary_values "
        "instead — it works on that element and on every other "
        "non-interpolatory one.",
        "[API] FE_Nothing<dim>() inside an FESystem on a subdomain "
        "where displacement should be inactive does NOT skip "
        "assembly on those cells — it just makes the DoF count zero "
        "there. You still need to mark the cells with a manifold ID "
        "or a hp::DoFHandler<dim> active_fe_index switch. Signal: "
        "DataOut shows non-zero residual values on cells that should "
        "be 'off'; `system_rhs.l2_norm()` is larger than expected "
        "even though `dof_handler.n_dofs_on_subdomain()` reports the "
        "FE_Nothing region has 0 DoFs.",
        "[Numerical] Use SolverCG only when the stiffness matrix is "
        "symmetric positive-definite. Adding a Dirichlet penalty "
        "(rather than constraining the DoFs) keeps it SPD; using "
        "asymmetric face stabilisation or a Nitsche-style boundary "
        "term breaks symmetry — switch to SolverGMRES. Signal: do not "
        "wait for SolverCG to object; it cannot report a 'breakdown' "
        "(the guard in solver_cg.h is an Assert, compiled out in "
        "Release, and even in Debug it needs an exactly-zero "
        "operator — see the essentials block). Measure the symmetry "
        "yourself: loop the assembled matrix and compute "
        "max|A_ij - A_ji|, which is at round-off for a symmetric "
        "operator and at O(max|A|) once a Nitsche or one-sided "
        "stabilisation term is in. If you run CG anyway the outcomes "
        "are: SolverControl::NoConvergence ('Iterative method "
        "reported convergence failure in step <N>. The residual in "
        "the last step was <R>.'), a residual that stalls above the "
        "tolerance, or silent convergence to the wrong answer — "
        "SolverGMRES on the same matrix is the cross-check.",
        # The two entries below: measured on this install by
        # tests/test_the_dealii_vector_vertex_facts_are_measured.py,
        # which rebuilds the programs and compares their output with the
        # numbers served here.
        "[API] A VECTOR FIELD AT A VERTEX: with FESystem<dim>(FE_Q<dim>(k), "
        "dim), component c at vertex v of a cell is "
        "solution(cell->vertex_dof_index(v, c)); cell->get_dof_indices "
        "lists the cell's dof numbers, 24 on an FE_Q(1) hexahedron (local "
        "dof 3 v + c) and 81 on FE_Q(2), not its 8 vertices. Measured on "
        "this install (deal.II 9.8.0-pre, a linear field interpolated on "
        "3-D FE_Q(1) and FE_Q(2) hexahedra): vertex_dof_index read it to "
        "round-off at every vertex. Signal: solution(3 * vertex_index(v) + "
        "c) read another dof at 240 and solution(vertex_index(v) + c * "
        "n_vertices) at 284 of 288 readings (FE_Q(1)), the latter at 240 "
        "after DoFRenumbering::component_wise too.",
        "[API] deal.II numbers a hexahedron's vertices lexicographically, "
        "x fastest: v = 0..7 at the cell's (0,0,0), (1,0,0), (0,1,0), "
        "(1,1,0), (0,0,1), (1,0,1), (0,1,1), (1,1,1); a quadrilateral's "
        "v = 0..3 likewise. VTK's corner k is deal.II's vertex "
        "{0, 1, 3, 2, 4, 5, 7, 6}[k] ({0, 1, 3, 2}[k] for a "
        "quadrilateral), the number "
        "cell->reference_cell().vtk_vertex_to_deal_vertex(k) returns. "
        "Measured on this install (deal.II 9.8.0-pre, the unit cell). "
        "Signal: a hexahedron listed in deal.II's order and read in VTK's "
        "is twisted: its isoparametric map's Jacobian determinant runs "
        "from -1 to 1 inside the unit cell. openPASO's cell reader "
        "refuses it as degenerate where the cell is axis-parallel "
        "(measured: the 12 cells of a subdivided_hyper_rectangle); where it is not (the same cells after GridTools::distort_random(0.3)), the catalogue names it folded, as it does the axis-parallel ones, and no check reads a field through a folded cell.",
    ],
}
