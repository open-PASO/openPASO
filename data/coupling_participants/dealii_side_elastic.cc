/* deal.II side of a coupling run by the openPASO `couple` driver: plane-strain
 * linear elasticity -div(sigma(u)) = b on ONE rectangle, with
 * sigma = lam tr(eps) I + 2 mu eps and eps = (grad u + grad u^T) / 2, holding
 * the partner's interface displacement (DIRICHLET role) or applying its
 * interface traction (NEUMANN role). participant_dealii_elastic.py writes
 * dealii_input.txt, builds this file into ./build and runs
 * ./build/dealii_side_elastic <input file> <interface output file>, both
 * absolute paths (the field file goes beside the interface file).
 *
 * AS SERVED IT DOES NOT COMPILE: its five holes are yours (1 mesh and
 * boundary ids, 2 material law and body force, 3 assembly, 4 boundary data,
 * 5 solve). The comment above each hole is its contract: the names it may
 * use, what it must leave set, and what the served lines after it check.
 * How to write it in deal.II is yours; the deal.II calls, one fact each and
 * measured on this install, are in write_participant_contract's reply for
 * this file; fill_hole(path=<this file>, hole=k, code=...) fills hole k and
 * changes nothing else. The
 * rest -- input, the two-component element and its dofs, interface nodes,
 * checks, consistent traction recovery, output -- is served and runs as it
 * stands once the holes are filled. Holes 1, 3, 4 and 5 fill variables
 * declared above them: keep their own helpers inside a { } block, since the
 * served lines after them declare names of their own. Hole 2 declares the
 * two names it leaves, at the level of main, outside any block.
 *
 * THE DISPLACEMENT HAS TWO COMPONENTS. fe is FESystem<2>(FE_Q<2>(degree), 2):
 * every support point carries one dof per component, fe.n_dofs_per_cell()
 * counts both (8 on a degree-1 cell), component[i] (served) is the component
 * of dof i (0 for u_x, 1 for u_y), and twin[i] the dof of the other component
 * at the same support point.
 *
 * SIGN. The exported traction is q = -(sigma . n_own), n_own this side's
 * outward normal: the two sides' exports cancel, and the Neumann role applies
 * the partner's q unchanged, as the load +integral(q . phi_i) over the
 * interface.
 *
 * INPUT lines: side dirichlet|neumann; lame lam mu (the plane-strain Lame
 * constants); box x0 x1 y0 y1; interface x|y <position> (the line x = .. or
 * y = ..); held (the outer edges the outer data hold, by the problem file's
 * names left, right, bottom, top, or none: every other outer edge is natural,
 * traction free; the outer edges are the box's edges less the interface);
 * mesh nx ny; degree; level; samples n, then
 * n lines "s v_x v_y" (at s along the interface, the partner's displacement on
 * the Dirichlet role, its traction q on the Neumann role); source mx my, then
 * my lines of 2 mx values (b_x b_y at each point of a uniform grid of the box,
 * x fastest); outer mx my, the same for the displacement held on the outer
 * edges.
 * THE n = 1 CASE (the wrapper's config.json declares no interface): "interface
 * none", "side none" and "samples 0". No face carries INTERFACE_ID, every
 * edge of the box is an outer edge, held where the outer data hold it,
 * nothing is recovered and no interface file is written; the field and
 * cells files are, and every other check runs as on a coupled side.
 * OUTPUT: dealii_interface.txt, "x y u_x u_y q_x q_y s_x s_y" per interface node in
 * order along it (q = int q phi_i ds, the functional of q; s = (|A||u| + |volume_rhs|) at those rows, the scale
 * of the computed residual q is); dealii_field.txt, "x y u_x u_y" per support point;
 * dealii_cells.txt, per cell its field rows, and dealii_interface_cells.txt,
 * per interface face its interface rows, each in the dof order of fe's FE_Q
 * base element after a first line "# ..." of its unit support points. On the
 * console: deal.II's own version line (the library's version and git
 * revision, from its headers, through its log stream), then "NDOF = <n>"
 * (both components counted), "BODY_FORCE on|off", the residual the served
 * solve check measured, and a closing line.
 */
#include <deal.II/base/config.h>
static_assert(DEAL_II_VERSION_GTE(9, 5, 0), "this program needs deal.II 9.5 or newer, and the build found "
                                            "an older one: set DEAL_II_DIR to the tree discover names");
#include <deal.II/base/function.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/revision.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/component_mask.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/fe_values_extractors.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace dealii;

struct Grid                      // two values (x and y component) per point of a uniform grid of the box
{
  unsigned int mx = 0, my = 0;
  std::vector<double> v;
};

struct Input
{
  bool coupled = true;            // false: "interface none", the n = 1 case
  std::string side, axis_name;
  double lam = 0, mu = 0, x0 = 0, x1 = 1, y0 = 0, y1 = 1, position = 0;
  unsigned int nx = 0, ny = 0, degree = 1, level = 1;
  bool held[4] = {false, false, false, false};   // the outer edges the outer data hold: left, right, bottom, top
  double solver_tol = 0;          // the solver tolerance config.json declares with its test (0: none, reported)
  bool direct = false;            // config.json declares solver_tol 0: a direct solve
  unsigned int print_digits = 0;  // the significant digits config.json declares its numbers printed with (0: none)
  std::vector<double> s;         // the partner's sample points along the interface, ascending
  std::vector<std::array<double, 2>> v;   // its two components at each
  Grid f, g;                     // the body force; the displacement held on the outer edges
};

const char *const EDGE[4] = {"left", "right", "bottom", "top"};   // the box's edges by the problem file's names

[[noreturn]] void fail(const std::string &what)
{
  std::cerr << "dealii_side_elastic: " << what << std::endl;
  std::exit(1);
}

std::string num(const double v, const int digits = 0)   // %.3e, or `digits` significant digits
{
  char b[40];
  if (digits)
    std::snprintf(b, sizeof b, "%.*g", digits, v);
  else
    std::snprintf(b, sizeof b, "%.3e", v);
  return b;
}
// THE DIGITS A HELD VALUE AND THE DATA IT IS COMPARED WITH ARE PRINTED WITH, as the participant library prints them: 6
// significant digits where those tell the value from every datum, 17 (each double its own digits) where they do not.
int digits_apart(const double v, const std::initializer_list<double> data)
{
  for (const double c : data)
    if (num(v, 6) == num(c, 6))
      return 17;
  return 6;
}

// THE FLOATING-POINT ZERO of the checks below: two numbers that are equal in exact arithmetic, computed by the
// same formula, agree to ZERO_REL of their size (tools/interface_stats.REL_FLOOR); a sum of N terms carries at most
// gamma_N = N u / (1 - N u) of the sum of their magnitudes (Higham 2002, Lemma 3.1; u the unit round-off). No
// check below holds a tolerance of its own: an identity is judged at these bounds, the solve against a declared
// iterative solver_tol (0, a direct solve, is reported on its free rows and holds its held dofs, which it imposes,
// at ZERO_REL), and what depends on a quadrature is the catalogue's to judge (its weak form), not this program's.
constexpr double ZERO_REL = 1e-14;
// THE COORDINATE IDENTITY, openPASO's interface_stats.coord_tol restated (as the participant library restates it):
// two points are the same point within coord_rel(digits) x max(extent, max |coordinate|), coord_rel the half-unit
// spread 10^(1 - digits) of the declared print digits, at least ZERO_REL (ZERO_REL alone when none are declared).
inline double coord_tol(const unsigned int digits, const double extent, const std::vector<double> &X)
{
  double mag = 0;
  for (const double c : X)
    mag = std::isfinite(c) ? std::max(mag, std::abs(c)) : mag;
  const double rel = digits ? std::max(std::pow(10.0, 1.0 - static_cast<double>(digits)), ZERO_REL) : ZERO_REL;
  return rel * std::max(extent, mag);
}
inline double gam(const double N)
{
  const double u = 1.1102230246251565e-16;
  return N * u / (1 - N * u);
}

Input read_input(const std::string &name)
{
  std::ifstream file(name);
  Input in;
  std::string line, key, need = " side lame box interface held mesh samples source outer ";
  auto grid = [&](std::istringstream &ls, Grid &g) {
    ls >> g.mx >> g.my;
    g.v.resize(2 * std::size_t(g.mx) * g.my);
    for (double &val : g.v)
      file >> val;
  };
  while (std::getline(file, line))
  {
    std::istringstream ls(line);
    if (!(ls >> key))
      continue;
    if (need.find(" " + key + " ") != std::string::npos)
      need.erase(need.find(" " + key + " "), key.size() + 1);
    if (key == "side") ls >> in.side;
    else if (key == "lame") ls >> in.lam >> in.mu;
    else if (key == "box") ls >> in.x0 >> in.x1 >> in.y0 >> in.y1;
    else if (key == "interface")
    {
      ls >> in.axis_name;
      in.coupled = in.axis_name != "none";
      if (in.coupled)
        ls >> in.position;
    }
    else if (key == "held")
    {
      for (std::string name; ls >> name;)
      {
        const auto e = std::find_if(std::begin(EDGE), std::end(EDGE), [&](const char *w) { return name == w; });
        if (e == std::end(EDGE) && name != "none")
          fail("the held line names '" + name + "', no edge of the box (left, right, bottom, top, or none)");
        if (e != std::end(EDGE))
          in.held[e - std::begin(EDGE)] = true;
      }
      ls.clear();
    }
    else if (key == "mesh") ls >> in.nx >> in.ny;
    else if (key == "degree") ls >> in.degree;
    else if (key == "level") ls >> in.level;
    else if (key == "solver_tol") ls >> in.solver_tol, in.direct = !(in.solver_tol > 0);
    else if (key == "print_digits") ls >> in.print_digits;
    else if (key == "samples")
    {
      unsigned int count = 0;
      ls >> count;
      std::vector<std::pair<double, std::array<double, 2>>> sv(count);
      for (auto &e : sv)
        file >> e.first >> e.second[0] >> e.second[1];
      std::sort(sv.begin(), sv.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
      for (const auto &e : sv)
        in.s.push_back(e.first), in.v.push_back(e.second);
    }
    else if (key == "source") grid(ls, in.f);
    else if (key == "outer") grid(ls, in.g);
    else
      fail("input key '" + key + "' is not one this program reads");
    if (ls.fail() || (file.fail() && !file.eof()))
      fail("input line '" + line + "' (or the values after it) did not parse");
  }
  if (need != " " || (in.coupled && ((in.side != "dirichlet" && in.side != "neumann") || in.s.empty())) || in.f.mx < 2 ||
      in.f.my < 2 || in.g.mx < 2 || in.g.my < 2 || !(in.mu > 0) || !(in.lam + in.mu > 0))
    fail("cannot read " + name + ": it lacks" + need + "or its side, samples, source or outer grid, or its Lame "
         "constants (mu > 0 and lam + mu > 0) are missing");
  return in;
}

// The partner's data at t along the interface from samples s (sorted) and their values get(i): the wrapper projected
// the partner's trace onto this side's interface support points (openpaso_interface.apply_trace, the consistent L2
// projection), so between them it is this side's own degree-k Lagrange interpolant on each element of k + 1
// consecutive samples (piecewise linear when their count does not form elements of degree k); held at its end
// values beyond them.
template <class Get>
double samples_at(const std::vector<double> &s, unsigned int k, const double t, Get get)
{
  const unsigned int n = s.size();
  if (n == 0)
    return 0.0;
  if (n == 1 || t <= s.front())
    return get(0);
  if (t >= s.back())
    return get(n - 1);
  if (k < 1 || (n - 1) % k)
    k = 1;
  unsigned int e = 0;
  while ((e + 1) * k < n - 1 && t > s[(e + 1) * k])
    ++e;
  double v = 0.0;
  for (unsigned int i = 0; i <= k; ++i)
  {
    double L = 1.0;
    for (unsigned int j = 0; j <= k; ++j)
      if (j != i)
        L *= (t - s[e * k + j]) / (s[e * k + i] - s[e * k + j]);
    v += L * get(e * k + i);
  }
  return v;
}

// The partner's samples at s along the interface, component c (samples_at).
double partner_at(const Input &in, const double s, const unsigned int c)
{
  return samples_at(in.s, in.degree, s, [&](unsigned int i) { return in.v[i][c]; });
}

// One of the wrapper's grids at a point, read with the program's own degree k: the grid runs through the support
// points of the program's own mesh (mx = nx k + 1 points along x), so on each cell its k + 1 by k + 1 points carry the
// cell's Q_k Lagrange interpolant, which is evaluated here (error O(h^(k+1)), the order of a Q_k field; the bilinear
// read it replaced is O(h^2) and held a Q2 field to order 2). get(i, j) is the value at grid point (i, j). A grid whose
// point count does not form cells of degree k is read bilinearly.
template <class Get>
double grid_lagrange(const double x0, const double x1, const double y0, const double y1, const unsigned int mx,
                     const unsigned int my, unsigned int k, const Point<2> &p, Get get)
{
  if ((mx - 1) % k || (my - 1) % k)
    k = 1;
  auto axis = [k](double t, double a, double b, unsigned int m, unsigned int &first, double *L) {
    const double r = std::min(std::max((t - a) / (b - a), 0.0), 1.0) * (m - 1);  // in grid spacings
    const unsigned int cells = (m - 1) / k;
    const unsigned int e = std::min(static_cast<unsigned int>(r / k), cells - 1);
    first = e * k;
    for (unsigned int i = 0; i <= k; ++i)
    {
      L[i] = 1.0;
      for (unsigned int j = 0; j <= k; ++j)
        if (j != i)
          L[i] *= (r - double(first + j)) / double(int(i) - int(j));
    }
  };
  double Lx[8], Ly[8];
  unsigned int i0, j0;
  axis(p[0], x0, x1, mx, i0, Lx);
  axis(p[1], y0, y1, my, j0, Ly);
  double v = 0.0;
  for (unsigned int b = 0; b <= k; ++b)
    for (unsigned int a = 0; a <= k; ++a)
      v += Lx[a] * Ly[b] * get(i0 + a, j0 + b);
  return v;
}

double grid_at(const Input &in, const Grid &g, const Point<2> &p, const unsigned int c)
{
  return grid_lagrange(in.x0, in.x1, in.y0, in.y1, g.mx, g.my, in.degree, p,
                       [&](unsigned int a, unsigned int b) { return g.v[2 * (std::size_t(b) * g.mx + a) + c]; });
}

// The body force the wrapper sampled, at a point, as a Tensor<1, 2>.
Tensor<1, 2> source_sample(const Input &in, const Point<2> &p)
{
  Tensor<1, 2> b;
  for (unsigned int c = 0; c < 2; ++c)
    b[c] = grid_at(in, in.f, p, c);
  return b;
}

// The partner's samples as a Function<2> with two components, of a point on
// the interface (its displacement on the Dirichlet role, its traction on the
// Neumann role), ready for interpolate_boundary_values or a face quadrature:
// partner.value(p, c).
class PartnerData : public Function<2>
{
public:
  PartnerData(const Input &in, const unsigned int along) : Function<2>(2), in(in), along(along) {}
  double value(const Point<2> &p, const unsigned int c = 0) const override { return partner_at(in, p[along], c); }

private:
  const Input &in;
  const unsigned int along;
};

// The displacement the wrapper gave for the held outer edges, as a Function<2>
// with two components: outer.value(p, c). The grid runs through the support
// points, so at a support point (a grid point at the coordinate identity) it is
// the grid's own value there, the wrapper's value of the data at that point;
// elsewhere the cell's Q_k Lagrange interpolant (grid_at).
class OuterData : public Function<2>
{
public:
  explicit OuterData(const Input &in)
    : Function<2>(2), in(in),
      tol(coord_tol(in.print_digits, std::max(in.x1 - in.x0, in.y1 - in.y0), {in.x0, in.x1, in.y0, in.y1}))
  {}
  double value(const Point<2> &p, const unsigned int c = 0) const override
  {
    const double hx = (in.x1 - in.x0) / (in.g.mx - 1), hy = (in.y1 - in.y0) / (in.g.my - 1);
    const double i = std::round((p[0] - in.x0) / hx), j = std::round((p[1] - in.y0) / hy);
    if (i >= 0 && j >= 0 && i < in.g.mx && j < in.g.my && std::abs(in.x0 + i * hx - p[0]) <= tol &&
        std::abs(in.y0 + j * hy - p[1]) <= tol)
      return in.g.v[2 * (std::size_t(j) * in.g.mx + std::size_t(i)) + c];
    return grid_at(in, in.g, p, c);
  }

private:
  const Input &in;
  const double tol;
};

int main(int argc, char **argv)
{
  try
  {
    deallog.depth_console(2);   // and SolverControl at its defaults: a log flag adds a line per iteration
    // served: the library's own line, its version and git revision from its headers, so the
    // console shows which code ran whatever solver hole 5 uses (a direct one prints nothing)
    deallog << DEAL_II_PACKAGE_NAME << ' ' << DEAL_II_PACKAGE_VERSION << ", git revision " << DEAL_II_GIT_REVISION
            << std::endl;
    const Input in = read_input(argc > 1 ? argv[1] : "dealii_input.txt");
    const std::string out_if = argc > 2 ? argv[2] : "dealii_interface.txt";
    const std::string out_field = out_if.substr(0, out_if.find_last_of('/') + 1) + "dealii_field.txt";
    const bool dirichlet = in.coupled && in.side == "dirichlet";
    const unsigned int AX = in.axis_name == "y", AL = 1 - AX;   // AX: fixed on the interface; AL: along it
    const double lo = AL ? in.y0 : in.x0, hi = AL ? in.y1 : in.x1;   // the interface runs lo..hi
    const double tol = coord_tol(in.print_digits, std::max(in.x1 - in.x0, in.y1 - in.y0),
                                 {in.x0, in.x1, in.y0, in.y1});
    const types::boundary_id INTERFACE_ID = 1;
    const PartnerData partner(in, AL);
    const OuterData outer(in);
    const char *const NAME[2] = {"u_x", "u_y"};
    // served: the outer edges (the box's edges less the interface) and the outer data. The data hold the edges
    // in.held names, at outer.value(p, c); every other outer edge is natural (traction free). edges_at(p): the outer
    // edges p lies on (bit e for EDGE[e]); on_held(p): p lies on an outer edge the data hold.
    auto edges_at = [&](const Point<2> &p) {
      const double at[4] = {in.x0, in.x1, in.y0, in.y1};
      unsigned int on = 0;
      for (unsigned int e = 0; e < 4; ++e)
        if (std::abs(p[e / 2] - at[e]) <= tol && !(in.coupled && e / 2 == AX && std::abs(at[e] - in.position) <= tol))
          on |= 1u << e;
      return on;
    };
    auto on_held = [&](const Point<2> &p) {
      const unsigned int on = edges_at(p);
      for (unsigned int e = 0; e < 4; ++e)
        if ((on >> e & 1u) && in.held[e])
          return true;
      return false;
    };
    for (unsigned int e = 0; e < 4; ++e)
      if (in.held[e] && in.coupled && e / 2 == AX &&
          std::abs((e % 2 ? (AX ? in.y1 : in.x1) : (AX ? in.y0 : in.x0)) - in.position) <= tol)
        fail(std::string("HELD EDGES: the held line names ") + EDGE[e] + ", the interface: an outer edge is held");

    Triangulation<2> triangulation;
    // HOLE 1 OF 5 -- THE MESH AND ITS BOUNDARY IDS.
    // Uses: the box in.x0 to in.x1 by in.y0 to in.y1, the cell counts in.nx
    // and in.ny, the interface (the line where coordinate AX equals
    // in.position), on_held (true at a point of an outer edge the outer data
    // hold) and tol.
    // Leaves: `triangulation`, declared above and empty, holding the box
    // meshed with in.nx by in.ny quadrilateral cells. Every boundary face on
    // the interface line carries boundary id INTERFACE_ID, and every other
    // boundary face another id, so that hole 4 can tell the interface from
    // the outer edges.
    // The lines after it stop when a face on the line lacks INTERFACE_ID, a
    // face off it carries it, the marked faces do not cover the interface,
    // or the mesh does not have in.nx cells along x and in.ny along y. With
    // no interface (in.coupled false, the n = 1 case) no face carries
    // INTERFACE_ID.
    // ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    GridGenerator::subdivided_hyper_rectangle(triangulation, std::vector<unsigned int>{in.nx, in.ny},
                                              Point<2>(in.x0, in.y0), Point<2>(in.x1, in.y1));
    for (const auto &cell : triangulation.active_cell_iterators())
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary())
        {
          const double c = face->center()[AX];
          face->set_boundary_id(in.coupled && std::abs(c - in.position) < tol ? INTERFACE_ID
                                : on_held(face->center()) ? 0 : 2);
        }
    // ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    double iface_length = 0;   // served: INTERFACE_ID marks exactly the interface line
    unsigned int on_edge[2] = {0, 0};   // served: the boundary faces on the edges y = y0 and x = x0
    for (const auto &cell : triangulation.active_cell_iterators())
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary())
        {
          const bool on_line = in.coupled && std::abs(face->center()[AX] - in.position) <= tol;
          if (on_line != (face->boundary_id() == INTERFACE_ID))
            fail(std::string("BOUNDARY IDS: a face ") + (on_line ? "on" : "off") + " the interface line has id " +
                 std::to_string(face->boundary_id()) + "; INTERFACE_ID goes on exactly the interface faces");
          iface_length += on_line ? face->measure() : 0.0;
          on_edge[0] += std::abs(face->center()[1] - in.y0) <= tol;
          on_edge[1] += std::abs(face->center()[0] - in.x0) <= tol;
        }
    if (in.coupled && std::abs(iface_length - (hi - lo)) > gam(triangulation.n_active_cells()) * (hi - lo))
      fail("BOUNDARY IDS: the INTERFACE_ID faces are " + num(iface_length) + " long, the interface " + num(hi - lo));
    if (on_edge[0] != in.nx || on_edge[1] != in.ny || triangulation.n_active_cells() != in.nx * in.ny)
      fail("MESH: the mesh's edge y = in.y0 has " + std::to_string(on_edge[0]) + " boundary faces and its edge x = "
           "in.x0 has " + std::to_string(on_edge[1]) + " (" + std::to_string(triangulation.n_active_cells()) +
           " cells in all), and the input asks for in.nx = " + std::to_string(in.nx) + " cells along x and in.ny = " +
           std::to_string(in.ny) + " along y: hole 1 meshes the box with in.nx by in.ny cells");

    // served: the displacement's element, two FE_Q components, and what each dof is
    const FESystem<2> fe(FE_Q<2>(in.degree), 2);
    DoFHandler<2> dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);
    const MappingQ<2> mapping(1);
    const unsigned int n = dof_handler.n_dofs(), dpc = fe.n_dofs_per_cell();
    std::cout << "\nNDOF = " << n << std::endl;
    std::vector<Point<2>> support(n);
    DoFTools::map_dofs_to_support_points(mapping, dof_handler, support);
    std::vector<unsigned int> component(n);
    std::vector<types::global_dof_index> twin(n), dofs(dpc);
    for (const auto &cell : dof_handler.active_cell_iterators())
    {
      cell->get_dof_indices(dofs);
      for (unsigned int i = 0; i < dpc; ++i)
      {
        component[dofs[i]] = fe.system_to_component_index(i).first;
        for (unsigned int k = 0; k < dpc; ++k)
          if (k != i && fe.system_to_component_index(k).second == fe.system_to_component_index(i).second)
            twin[dofs[i]] = dofs[k];
      }
    }
    DynamicSparsityPattern dsp(n);
    DoFTools::make_sparsity_pattern(dof_handler, dsp);
    SparsityPattern sparsity;
    sparsity.copy_from(dsp);
    SparseMatrix<double> system_matrix(sparsity);
    Vector<double> volume_rhs(n), system_rhs(n), solution(n);
    std::map<types::global_dof_index, double> boundary_values;

    // HOLE 2 OF 5 -- THE MATERIAL LAW AND THE BODY FORCE, for hole 3.
    // Uses: in.lam and in.mu (the plane-strain Lame constants the wrapper
    // passed) and source_sample(in, p) (the wrapper's samples of the body
    // force b, interpolated to a point p, as a Tensor<1, 2>).
    // Leaves: `stress`, callable with a symmetric strain e, giving the stress
    // of linear elasticity, both a SymmetricTensor<2, 2>: lam times the trace
    // of e times the identity, plus 2 mu times e. `body_force`, callable with
    // a const Point<2> p, giving b at p as a Tensor<1, 2>. Both are declared
    // here at the level of main (inside a { } block they end at its brace,
    // and the build stops on hole 3's first use of them). Hole 3 reads both.
    // The lines after it stop unless stress gives that law for the three
    // unit strains, and body_force(p) equals the wrapper's samples at every
    // sample point.
    // ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    auto stress = [&](const SymmetricTensor<2, 2> &e) {
      return in.lam * trace(e) * unit_symmetric_tensor<2>() + 2 * in.mu * e;
    };
    auto body_force = [&](const Point<2> &p) { return source_sample(in, p); };
    // ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    double law_gap = 0;   // served: `stress` is the law of the lam and mu the wrapper passed
    for (unsigned int k = 0; k < 3; ++k)
    {
      SymmetricTensor<2, 2> e;   // the unit strains: e_xx = 1; e_yy = 1; e_xy = e_yx = 1
      e[k == 2 ? 0 : k][k == 2 ? 1 : k] = 1;
      const SymmetricTensor<2, 2> got = stress(e);
      const double want[3][3] = {{in.lam + 2 * in.mu, in.lam, 0}, {in.lam, in.lam + 2 * in.mu, 0}, {0, 0, 2 * in.mu}};
      law_gap = std::max({law_gap, std::abs(got[0][0] - want[k][0]), std::abs(got[1][1] - want[k][1]),
                          std::abs(got[0][1] - want[k][2])});
    }
    if (!(law_gap <= ZERO_REL * (std::abs(in.lam) + 2 * in.mu)))
      fail("MATERIAL LAW: stress(e) misses lam tr(e) I + 2 mu e by up to " + num(law_gap) +
           " on a unit strain, with lam = " + num(in.lam) + " and mu = " + num(in.mu) + " from the wrapper");
    double b_max = 0, b_gap = 0;   // served: `body_force` is the body force the wrapper passed
    for (unsigned int j = 0; j < in.f.my; ++j)
      for (unsigned int i = 0; i < in.f.mx; ++i)
      {
        const Point<2> p(in.x0 + (in.x1 - in.x0) * i / (in.f.mx - 1), in.y0 + (in.y1 - in.y0) * j / (in.f.my - 1));
        const Tensor<1, 2> bp = body_force(p);
        for (unsigned int c = 0; c < 2; ++c)
        {
          const double bij = in.f.v[2 * (std::size_t(j) * in.f.mx + i) + c];
          b_max = std::max(b_max, std::abs(bij)), b_gap = std::max(b_gap, std::abs(bp[c] - bij));
        }
      }
    if (!(b_gap <= ZERO_REL * b_max))
      fail("BODY FORCE: body_force(p) differs from the wrapper's samples by up to " + num(b_gap) +
           "; one b must reach both (config source_ux and source_uy, or B_SRC in the wrapper)");

    // HOLE 3 OF 5 -- THE ASSEMBLY, WITH NO BOUNDARY CONDITION IN IT.
    // Uses: dof_handler (fe on the mesh: two FE_Q components of degree
    // in.degree), fe, mapping, dpc (the dofs of one cell, both components
    // counted), dofs (declared above: room for one cell's dpc dof indices), n,
    // and stress and body_force from hole 2.
    // Leaves: `system_matrix` (built on sparsity, zero on entry) holding the
    // stiffness matrix of plane-strain elasticity: entry (i, j) is the
    // integral over the box of stress(eps(phi_j)) contracted with eps(phi_i),
    // eps the symmetric gradient of a vector shape function phi. And
    // `volume_rhs` (zero on entry) holding the load vector of the body force:
    // entry i is the integral of b . phi_i. Neither carries a boundary value
    // or a constraint: the consistent traction recovery reads system_matrix u
    // - volume_rhs on the interface rows, and a row a boundary condition
    // emptied has lost the traction it carried.
    // The lines after it stop when b is non-zero and volume_rhs is zero, when
    // system_matrix does not vanish on the three rigid motions (the two
    // translations and the rotation), and when it does not give the strain
    // energy of the three uniform unit strains. The load of b against those
    // six linear displacements depends on the quadrature, and no number
    // judges it here.
    // ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    {
      FEValues<2> fe_values(mapping, fe, QGauss<2>(fe.degree + 1),
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);
      const FEValuesExtractors::Vector displacement(0);
      FullMatrix<double> cell_matrix(dpc, dpc);
      Vector<double> cell_rhs(dpc);
      std::vector<types::global_dof_index> local_dof_indices(dpc);
      std::vector<SymmetricTensor<2, 2>> eps(dpc);
      for (const auto &cell : dof_handler.active_cell_iterators())
      {
        fe_values.reinit(cell);
        cell_matrix = 0;
        cell_rhs = 0;
        for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q)
        {
          const double dx = fe_values.JxW(q);
          const Tensor<1, 2> bq = body_force(fe_values.quadrature_point(q));
          for (unsigned int i = 0; i < dpc; ++i)
            eps[i] = fe_values[displacement].symmetric_gradient(i, q);
          for (unsigned int i = 0; i < dpc; ++i)
          {
            for (unsigned int j = 0; j < dpc; ++j)
              cell_matrix(i, j) += scalar_product(stress(eps[j]), eps[i]) * dx;
            cell_rhs(i) += (bq * fe_values[displacement].value(i, q)) * dx;
          }
        }
        cell->get_dof_indices(local_dof_indices);
        system_matrix.add(local_dof_indices, cell_matrix);
        for (unsigned int i = 0; i < dpc; ++i)
          volume_rhs(local_dof_indices[i]) += cell_rhs(i);
      }
    }
    // ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    if (b_max > 0 && volume_rhs.linfty_norm() == 0)
      fail("BODY_FORCE: the body force is not zero and volume_rhs is: hole 3 never integrated b");
    {   // served: system_matrix is the stiffness of that law, read off the linear displacements
      const double xc = 0.5 * (in.x0 + in.x1), yc = 0.5 * (in.y0 + in.y1);
      const double area = (in.x1 - in.x0) * (in.y1 - in.y0);
      auto field = [&](const unsigned int k, Vector<double> &u) {   // 0-2 rigid, 3-5 the unit strains
        for (unsigned int i = 0; i < n; ++i)
        {
          const double x = support[i][0] - xc, y = support[i][1] - yc, c = component[i];
          const double ux[6] = {1, 0, -y, x, 0, y}, uy[6] = {0, 1, x, 0, y, x};
          u(i) = c == 0 ? ux[k] : uy[k];
        }
      };
      const char *const RIGID[3] = {"the translation along x", "the translation along y", "the rotation"};
      const double energy[3][3] = {{in.lam + 2 * in.mu, in.lam, 0}, {in.lam, in.lam + 2 * in.mu, 0},
                                   {0, 0, 4 * in.mu}};
      Vector<double> u(n), w(n), image(n);
      for (unsigned int k = 0; k < 3; ++k)
      {
        field(k, u);
        system_matrix.vmult(image, u);
        const double scale = system_matrix.linfty_norm() * u.linfty_norm();
        if (!(image.linfty_norm() <= gam(system_matrix.n_nonzero_elements()) * scale))
          fail("ASSEMBLY: system_matrix times " + std::string(RIGID[k]) + " is " + num(image.linfty_norm()) +
               " (the matrix's scale " + num(scale) + "), not zero: it is not the stiffness of stress : eps, "
               "which vanishes on every rigid motion");
      }
      for (unsigned int a = 0; a < 3; ++a)
        for (unsigned int b = a; b < 3; ++b)
        {
          field(3 + a, u);
          field(3 + b, w);
          const double got = system_matrix.matrix_scalar_product(u, w), want = area * energy[a][b];
          double absum = 0;
          for (auto it = system_matrix.begin(); it != system_matrix.end(); ++it)
            absum += std::abs(u(it->row()) * it->value() * w(it->column()));
          if (!(std::abs(got - want) <= gam(system_matrix.n_nonzero_elements() + n) * (absum + std::abs(want))))
            fail("ASSEMBLY: the strain energy of the uniform unit strains " + std::to_string(a) + " and " +
                 std::to_string(b) + " (0: e_xx, 1: e_yy, 2: e_xy) is " + num(got) + " from system_matrix and " +
                 num(want) + " from the law over the box: system_matrix is not the stiffness of stress : eps");
        }
    }
    std::cout << "BODY_FORCE " << (b_max > 0 ? "on" : "off") << ": max|b| = " << b_max
              << ", max|volume_rhs| = " << volume_rhs.linfty_norm() << std::endl;

    // served: the interface nodes in order along it, one dof per component (iface[c][j]),
    // and the load the partner's data makes there
    std::vector<types::global_dof_index> iface[2];
    for (unsigned int i = 0; i < n; ++i)
      if (in.coupled && std::abs(support[i][AX] - in.position) <= tol)
        iface[component[i]].push_back(i);
    for (auto &list : iface)
      std::sort(list.begin(), list.end(), [&](auto a, auto b) { return support[a][AL] < support[b][AL]; });
    const unsigned int m = iface[0].size();
    for (unsigned int j = 0; j < m; ++j)
      if (iface[1].size() != m || twin[iface[0][j]] != iface[1][j])
        fail("INTERFACE NODES: the u_x and u_y dofs on the interface do not pair up point by point");
    Vector<double> flux_load(n);
    FEFaceValues<2> fe_face(mapping, fe, QGauss<1>(fe.degree + 2),
                            update_values | update_quadrature_points | update_JxW_values);
    for (const auto &cell : dof_handler.active_cell_iterators())
      for (const unsigned int f : cell->face_indices())
        if (cell->face(f)->at_boundary() && cell->face(f)->boundary_id() == INTERFACE_ID)
        {
          fe_face.reinit(cell, f);
          cell->get_dof_indices(dofs);
          for (unsigned int q = 0; q < fe_face.n_quadrature_points; ++q)
            for (unsigned int i = 0; i < dpc; ++i)
            {
              const double phi_ds = fe_face.shape_value(i, q) * fe_face.JxW(q);
              flux_load(dofs[i]) += partner.value(fe_face.quadrature_point(q), component[dofs[i]]) * phi_ds;
            }
        }
    system_rhs = volume_rhs;
    const double matrix_size = system_matrix.frobenius_norm();   // served: hole 4 leaves system_matrix as it is

    // HOLE 4 OF 5 -- THE BOUNDARY DATA.
    // Uses: support (the support point of each dof), component (its
    // component, 0 for u_x and 1 for u_y), n, dirichlet (the role),
    // on_held (true at a point of an outer edge the outer data hold), AX and
    // AL (the coordinates the interface fixes and runs along), in.position,
    // lo and hi (the interface ends), tol,
    // INTERFACE_ID, outer (the displacement held on the outer edges, a
    // Function<2> with two components: outer.value(p, c)), partner (the
    // partner's data along the interface, a Function<2> with two components:
    // its displacement on the Dirichlet role, its traction on the Neumann
    // role) and flux_load (per dof, the integral of that data's component
    // times phi_i over the interface faces).
    // Leaves: `boundary_values` (dof to value, empty on entry) holding exactly
    // the held dofs, both components of every held point, all of them on the
    // boundary: every dof inside the box stays free. Every outer edge the
    // outer data hold is held at outer.value of each dof's support point and
    // component, and every outer edge they state natural is free and traction
    // free. On
    // the Dirichlet role every interface dof is held at partner.value of its
    // support point and component, on the Neumann role none is. An interface
    // end that lies on a held edge is held too: on the Dirichlet role at
    // outer.value or at partner.value of its support point and component, on
    // the Neumann role at outer.value. That partner value is the partner's own
    // value at its end: outer.value when the partner holds its end too, the
    // value its solve left there when it does not, and the wrapper's starting
    // value on a coupling's first iteration. The lines after it accept either,
    // so they cannot see a partner end left free. Held at outer.value, the
    // end does not depend on the partner. On the Neumann role
    // system_rhs (equal to volume_rhs on entry) also carries the partner's
    // traction as a load with its sign unchanged: system_rhs minus volume_rhs
    // equals flux_load on the interface dofs. system_matrix stays as hole 3
    // left it. With no interface (in.coupled false, the n = 1 case) every edge
    // of the box is an outer edge, held where the outer data hold it.
    // The lines after it check what boundary_values holds at every dof, by
    // where the dof lies, and that system_matrix is unchanged. No line reads
    // the load: where it is left out and the solve leaves system_matrix u -
    // volume_rhs at the floating-point zero on the interface rows (a direct
    // solve), the wrapper's export self-check stops. Otherwise its absence, its
    // sign and its size are judged after the level, by the audit's checks of
    // the field.
    // ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    VectorTools::interpolate_boundary_values(mapping, dof_handler, 0, outer, boundary_values);
    if (dirichlet)
      VectorTools::interpolate_boundary_values(mapping, dof_handler, INTERFACE_ID, partner, boundary_values);
    else
    {
      FEFaceValues<2> fv(mapping, fe, QGauss<1>(fe.degree + 1),
                         update_values | update_quadrature_points | update_JxW_values);
      for (const auto &cell : dof_handler.active_cell_iterators())
        for (const unsigned int f : cell->face_indices())
          if (cell->face(f)->at_boundary() && cell->face(f)->boundary_id() == INTERFACE_ID)
          {
            fv.reinit(cell, f);
            cell->get_dof_indices(dofs);
            for (unsigned int q = 0; q < fv.n_quadrature_points; ++q)
              for (unsigned int i = 0; i < dpc; ++i)
                system_rhs(dofs[i]) +=
                  partner.value(fv.quadrature_point(q), component[dofs[i]]) * fv.shape_value(i, q) * fv.JxW(q);
          }
    }
    // ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    // served: what hole 4 left, against the input, at every dof by where it lies: inside the box, on
    // an outer edge, on the interface between its ends, or at an interface end. One rule with the
    // participant library's (openpaso_interface.held_boundary_reason), stopped under its one label: a held
    // value on the outer edges is its datum to ZERO_REL of the largest finite datum or held value compared
    // there, over both components (held_scale[0]), and one that is not finite is not. The library leaves the
    // interface to the trace check; here a held interface dof on the Dirichlet role is the partner's trace to
    // ZERO_REL of the largest finite trace or held value compared there (held_scale[1]), a scale of its own. An
    // interface end on a held edge, which on that role may carry either, enters neither scale and is compared
    // with each at that one's scale, its own two values with it.
    auto held = [&](types::global_dof_index i) { return boundary_values.count(i) > 0; };
    double held_scale[2] = {0, 0};   // the floors' scales, the outer edges' and the interface's: set below
    auto held_at = [&](types::global_dof_index i, const double v, const bool on_trace) {
      double scale = held_scale[on_trace];   // that piece's, with this dof's own two values
      for (const double x : {held(i) ? boundary_values.at(i) : 0.0, v})
        scale = std::isfinite(x) ? std::max(scale, std::abs(x)) : scale;
      return held(i) && std::isfinite(boundary_values.at(i)) &&
             std::abs(boundary_values.at(i) - v) <= ZERO_REL * scale;
    };
    auto left = [&](types::global_dof_index i, const int digits) {   // the dof, and what hole 4 left on it
      return std::string("the ") + NAME[component[i]] + " dof at (" + num(support[i][0]) + ", " + num(support[i][1]) +
             ") is " + (held(i) ? "held at " + num(boundary_values.at(i), digits) +
                                      (std::isfinite(boundary_values.at(i)) ? "" : " (not a finite value)")
                                : std::string("free"));
    };
    for (const auto &[i, g] : boundary_values)
    {
      const Point<2> &p = support[i];
      const bool on_trace = dirichlet && std::abs(p[AX] - in.position) <= tol;
      if (on_held(p) != on_trace)   // one datum here
        for (const double v : {g, on_trace ? partner.value(p, component[i]) : outer.value(p, component[i])})
          if (std::isfinite(v))
            held_scale[on_trace] = std::max(held_scale[on_trace], std::abs(v));
    }
    for (unsigned int i = 0; i < n; ++i)
    {
      const Point<2> &p = support[i];
      const unsigned int c = component[i];
      // where it lies: on the interface (between its ends, or at an end, where it meets an outer edge), on an outer
      // edge (the box's edges less the interface; with no interface, the n = 1 case, every edge of the box), or
      // inside the box; an outer edge is held where the outer data hold it (on_held), natural where they say so
      const unsigned int on = edges_at(p);
      const bool on_if = in.coupled && std::abs(p[AX] - in.position) <= tol;
      const bool at_end = on_if && on != 0;
      const bool inside = !on_if && on == 0;
      const bool edge_held = on_held(p);
      std::string edges;   // the outer edges it lies on, by name
      for (unsigned int e = 0; e < 4; ++e)
        if (on >> e & 1u)
          edges += std::string(edges.empty() ? "" : " and ") + EDGE[e] + (in.held[e] ? " (held)" : " (natural)");
      const double trace = on_if ? partner.value(p, c) : 0.0;
      const double held_value = edge_held ? outer.value(p, c) : 0.0;
      // the digits the held value and the data it is compared with here are printed with (0: none compared)
      const int d = !held(i)                         ? 0
                    : edge_held && on_if && dirichlet ? digits_apart(boundary_values.at(i), {trace, held_value})
                    : edge_held                      ? digits_apart(boundary_values.at(i), {held_value})
                    : on_if && dirichlet             ? digits_apart(boundary_values.at(i), {trace})
                                                     : 0;
      if (inside && held(i))
        fail("OUTER BOUNDARY: " + left(i, d) + " and lies inside the box; hole 4 holds boundary dofs only and leaves "
             "every dof inside the box free");
      if (!on_if && on != 0 && (edge_held ? !held_at(i, held_value, false) : held(i)))
        fail("OUTER BOUNDARY: " + left(i, d) + " and lies on the outer edge " + edges + "; hole 4 " +
             (edge_held ? "holds it at outer.value(p, c) (" + num(held_value, d) + ")"
                        : std::string("leaves it free, the outer data stating it natural")));
      if (on_if && !at_end && (dirichlet ? !held_at(i, trace, true) : held(i)))
        fail("OUTER BOUNDARY: on the " + in.side + " role " + left(i, d) + " and lies on the interface between its "
             "ends; hole 4 " +
             (dirichlet ? "holds it at partner.value(p, c) (" + num(trace, d) + ")"
                        : std::string("leaves it free, the partner's traction being a load")));
      if (at_end &&
          !(edge_held ? held_at(i, held_value, false) || (dirichlet && held_at(i, trace, true))
                      : dirichlet ? held_at(i, trace, true) : !held(i)))
        fail("OUTER BOUNDARY: on the " + in.side + " role " + left(i, d) + " and is an end of the interface, on the "
             "outer edge " + edges + "; hole 4 " +
             (edge_held ? "holds it at " + (dirichlet ? "partner.value(p, c) (" + num(trace, d) + ") or " : std::string()) +
                            "outer.value(p, c) (" + num(held_value, d) + ")"
                        : (dirichlet ? "holds it at partner.value(p, c) (" + num(trace, d) + ")"
                                     : std::string("leaves it free")) + ", as every interface dof"));
    }
    if (std::abs(system_matrix.frobenius_norm() - matrix_size) > ZERO_REL * matrix_size)
      fail("MATRIX: hole 4 changed system_matrix (the root of the sum of its squared entries went from " + num(matrix_size) +
           " to " + num(system_matrix.frobenius_norm()) + "); hole 4 leaves it as hole 3 left it and holds dofs in "
           "boundary_values alone");

    // served: the system hole 5 answers for, as holes 3 and 4 left it
    const Vector<double> rhs_before_solve(system_rhs);

    // HOLE 5 OF 5 -- THE SOLVE.
    // Uses: system_matrix and system_rhs as holes 3 and 4 left them,
    // boundary_values, sparsity and n.
    // Leaves: `solution` (length n) equal to boundary_values on every held
    // dof and satisfying system_matrix solution = system_rhs, to round-off,
    // on every other row. system_matrix and volume_rhs leave this hole as
    // they came in: the traction recovery after it reads both
    // (r = system_matrix u - volume_rhs). system_rhs is not read after it:
    // the lines after it judge solution against rhs_before_solve, the copy
    // taken above.
    // The lines after it stop when a held row of system_matrix was emptied,
    // when every dof is held and one of them lies inside the box, and when
    // `solution` is not finite. They print
    // the backward error `solution` leaves in each of the two conditions,
    // and stop on it where it exceeds the solver_tol config.json declares
    // (a tolerance above zero: with none declared it is reported, not
    // judged). With a direct solve declared (solver_tol 0) they stop when
    // `solution` misses boundary_values on the held dofs by more than the
    // floating-point zero (a held value is imposed, not solved for), and the
    // backward error on the other rows is reported, not judged.
    // ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    {
      SparseMatrix<double> m(sparsity);
      m.copy_from(system_matrix);
      Vector<double> rhs(system_rhs);
      MatrixTools::apply_boundary_values(boundary_values, m, solution, rhs);
      SparseDirectUMFPACK direct;
      direct.initialize(m);
      direct.vmult(solution, rhs);
    }
    // ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    // served: the solve answers for the system the recovery reads
    Vector<double> r(n);
    system_matrix.vmult(r, solution);
    double row_max = 0, r_free = 0, kept = 0, r2 = 0, b2 = 0, kept2 = 0, g2 = 0, u_held2 = 0;
    unsigned int n_free = 0, held_inside = 0;   // the rows the solve answers for; held dofs inside the box
    for (unsigned int i = 0; i < n; ++i)
    {
      double row = 0, off = 0;
      for (auto it = system_matrix.begin(i); it != system_matrix.end(i); ++it)
        row += std::abs(it->value()), off += it->column() != i ? std::abs(it->value()) : 0.0;
      row_max = std::max(row_max, row);
      if (held(i) && off == 0)
        fail("SOLVE: a held row of system_matrix has no off-diagonal entries left: the boundary values went "
             "into system_matrix itself. Apply them to a copy: a SparseMatrix<double> built on `sparsity` (or "
             "given reinit(sparsity)), then filled by copy_from(system_matrix). A SparseMatrix copy-constructed "
             "from system_matrix is left empty, and a library call on it crashes with no message");
      if (held(i))
      {
        const Point<2> &p = support[i];
        kept = std::max(kept, std::abs(solution(i) - boundary_values.at(i)));
        kept2 += std::pow(solution(i) - boundary_values.at(i), 2), g2 += std::pow(boundary_values.at(i), 2),
          u_held2 += std::pow(solution(i), 2);
        held_inside += p[0] > in.x0 + tol && p[0] < in.x1 - tol && p[1] > in.y0 + tol && p[1] < in.y1 - tol;
      }
      else
      {
        ++n_free, r_free = std::max(r_free, std::abs(r(i) - rhs_before_solve(i)));
        r2 += std::pow(r(i) - rhs_before_solve(i), 2), b2 += std::pow(rhs_before_solve(i), 2);
      }
    }
    if (n_free == 0 && held_inside > 0)
      fail("SOLVE: every dof is held: boundary_values holds all " + std::to_string(n) + " of them, " +
           std::to_string(held_inside) + " inside the box, so no row of system_matrix u = system_rhs was left to "
           "solve and nothing was solved: `solution` is boundary_values alone. A dof inside the box is never held");
    // THE SOLVE CHECK: the normwise backward error in the 2-norm (Rigal & Gaches; Higham, Thm 7.1), on the free
    // rows eta = ||A_f u - b_f||_2 / (||A_f||_2 ||u||_2 + ||b_f||_2), ||A_f||_2 by the power iteration on A_f^T A_f
    // (from below, to a relative change of 1e-12 or 200 steps: STATED SETTINGS that decide no verdict -- a
    // solve that met its declared test has eta <= ||r||_2 / ||b_f||_2 <= solver_tol whatever the estimate, so a
    // short iteration only sharpens the check on a field that did not), and on the held rows
    // (I u = g) eta_h = ||u_h - g||_2 / (||u_h||_2 + ||g||_2); judged ONLY against a positive iterative solver
    // tolerance config.json declares (in.solver_tol, passed only with the test it bounds, config.json
    // "solver_test": "relative_residual_2norm": ||A_f u - b_f||_2 <= solver_tol ||b_f||_2 unpreconditioned, on
    // the system of the dofs no condition holds, with the held values moved to its right-hand side b_f, from a
    // zero guess there); with no such test it is reported, not judged. A direct solve (solver_tol 0, declared
    // with or without a test) is judged on its held dofs alone, below; eta is reported, not judged
    double A2 = 0;
    if (n_free > 0)
    {
      Vector<double> pv(n), pw(n);
      for (unsigned int i = 0; i < n; ++i)
        pv(i) = held(i) ? 0.0 : 1.0;
      pv /= pv.l2_norm();
      for (unsigned int it = 0; it < 200; ++it)
      {
        system_matrix.vmult(pw, pv);
        for (unsigned int i = 0; i < n; ++i)
          if (held(i))
            pw(i) = 0.0;
        const double est = pw.l2_norm();
        system_matrix.Tvmult(pv, pw);
        const double nv = pv.l2_norm();
        if (!(nv > 0))
          break;
        pv /= nv;
        const bool done = std::abs(est - A2) <= 1e-12 * est;
        A2 = est;
        if (done)
          break;
      }
    }
    const double den = A2 * solution.l2_norm() + std::sqrt(b2);
    const double eta = den > 0 ? std::sqrt(r2) / den : 0.0;
    const double den_h = std::sqrt(u_held2) + std::sqrt(g2);
    const double eta_h = den_h > 0 ? std::sqrt(kept2) / den_h : 0.0;
    if (!std::isfinite(solution.l2_norm()) || (in.solver_tol > 0 && (eta > in.solver_tol || eta_h > in.solver_tol)))
      fail("SOLVE: `solution` misses boundary_values by " + num(kept) + " and leaves system_matrix u - system_rhs at " +
           num(r_free) + " on the free dofs, system_rhs as holes 3 and 4 left it: backward error " + num(eta) +
           " on the free rows and " + num(eta_h) + " on the held dofs (2-norm), above the declared solver_tol " +
           num(in.solver_tol) + ", or not finite: it does not solve this system");
    // A DIRECT SOLVE IMPOSES THE HELD VALUES (served): a held value is set outright, condensed out and distributed,
    // or read off its own row emptied to the diagonal (d u_i = d g_i, one division), so a direct solve that imposes
    // it leaves |u_i - g_i| within the unit round-off of g_i, whatever the factorisation of the free rows, whose
    // backward error carries that factorisation's growth and is reported, not judged. Held dofs judged at ZERO_REL.
    if (in.direct && eta_h > ZERO_REL)
      fail("SOLVE: `solution` misses boundary_values by " + num(kept) + " on the held dofs (backward error " +
           num(eta_h) + " there, 2-norm), above the floating-point zero " + num(ZERO_REL) + ": with a direct "
           "solve (config.json declares solver_tol 0) a held value is imposed, not solved for, and `solution` "
           "leaves hole 5 equal to boundary_values on every held dof: it does not solve this system");
    std::cout << "residual of the solve: backward error " << num(eta) << " (2-norm) on the " << n_free
              << " free rows, " << num(eta_h) << " on the " << n - n_free << " held dofs"
              << (n_free ? "" : "; every dof is held, and nothing was solved") << std::endl;

    // served: per component the functional of the traction q = -(sigma . n_own),
    // q_i = -r_i = int q phi_i ds, r = system_matrix u - volume_rhs (the body force's load
    // alone, no boundary condition); participant_dealii_elastic.py turns it into the density.
    r -= volume_rhs;
    std::vector<std::array<double, 2>> q(m);
    for (unsigned int j = 0; j < m; ++j)
      for (unsigned int c = 0; c < 2; ++c)
        q[j][c] = -r(iface[c][j]);
    // served: the scale of that computed residual at each interface row, (|A||u| + |volume_rhs|)_i (Higham 2002, the
    // componentwise bound for a computed residual): the wrapper tells a zero residual from a load by it
    std::vector<std::array<double, 2>> sc(m);
    for (unsigned int j = 0; j < m; ++j)
      for (unsigned int c = 0; c < 2; ++c)
      {
        sc[j][c] = std::abs(volume_rhs(iface[c][j]));
        for (auto it = system_matrix.begin(iface[c][j]); it != system_matrix.end(iface[c][j]); ++it)
          sc[j][c] += std::abs(it->value()) * std::abs(solution(it->column()));
      }

    std::ofstream field_file(out_field);   // the n = 1 case writes no interface file
    std::ofstream if_file;
    if (in.coupled)
      if_file.open(out_if);
    if ((in.coupled && !if_file) || !field_file)
      fail("cannot write " + out_if + " or " + out_field);
    char buf[256];
    for (unsigned int j = 0; j < m; ++j)
    {
      const Point<2> &p = support[iface[0][j]];
      std::snprintf(buf, sizeof buf, "%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", p[0], p[1],
                    solution(iface[0][j]), solution(iface[1][j]), q[j][0], q[j][1], sc[j][0], sc[j][1]);
      if_file << buf;
    }
    for (unsigned int i = 0; i < n; ++i)
      if (component[i] == 0)
      {
        std::snprintf(buf, sizeof buf, "%.17g %.17g %.17g %.17g\n", support[i][0], support[i][1], solution(i),
                      solution(twin[i]));
        field_file << buf;
      }
    {   // served: the declared cells, each in the dof order of fe's FE_Q base element after a first line "# ..." of
        // the unit support points of that order (fe.base_element(0).get_unit_support_points() and
        // get_unit_face_support_points()), one node per support point (its u_x dof): dealii_cells.txt, per cell its
        // rows of dealii_field.txt; dealii_interface_cells.txt, per interface face its rows of dealii_interface.txt.
        // The wrapper puts them into VTK order from those points.
      const std::string dir = out_if.substr(0, out_if.find_last_of('/') + 1);
      std::ofstream cell_file(dir + "dealii_cells.txt"), face_file;
      if (in.coupled)
        face_file.open(dir + "dealii_interface_cells.txt");
      cell_file.precision(17), face_file.precision(17);
      const FiniteElement<2> &base = fe.base_element(0);
      cell_file << '#';
      for (const Point<2> &p : base.get_unit_support_points())
        cell_file << ' ' << p[0] << ' ' << p[1];
      face_file << '#';
      for (const Point<1> &p : base.get_unit_face_support_points())
        face_file << ' ' << p[0];
      cell_file << '\n', face_file << '\n';
      std::vector<types::global_dof_index> row(n), cd(dpc), fd(fe.n_dofs_per_face());
      for (unsigned int i = 0, k = 0; i < n; ++i)
        row[i] = component[i] == 0 ? k++ : 0;
      std::vector<unsigned int> at(n), face_nodes(base.n_dofs_per_face());   // a u_x interface dof's interface row
      for (unsigned int j = 0; j < m; ++j)
        at[iface[0][j]] = j;
      for (const auto &cell : dof_handler.active_cell_iterators())
      {
        cell->get_dof_indices(cd);
        for (unsigned int b = 0; b < base.n_dofs_per_cell(); ++b)
          cell_file << row[cd[fe.component_to_system_index(0, b)]] << (b + 1 < base.n_dofs_per_cell() ? ' ' : '\n');
        for (const auto &face : cell->face_iterators())
          if (face->at_boundary() && face->boundary_id() == INTERFACE_ID)
          {
            face->get_dof_indices(fd);
            for (unsigned int i = 0; i < fd.size(); ++i)
              if (fe.face_system_to_component_index(i).first == 0)
                face_nodes[fe.face_system_to_component_index(i).second] = at[fd[i]];
            for (unsigned int b = 0; b < face_nodes.size(); ++b)
              face_file << face_nodes[b] << (b + 1 < face_nodes.size() ? ' ' : '\n');
          }
      }
    }
    if (in.coupled)
      std::cout << "deal.II " << in.side << " side, level " << in.level << ": " << m
                << " interface nodes, max|u| = " << solution.linfty_norm() << std::endl;
    else
      std::cout << "deal.II, no interface (the n = 1 case), level " << in.level << ": max|u| = "
                << solution.linfty_norm() << std::endl;
  }
  catch (std::exception &exc)
  {
    std::cerr << "dealii_side_elastic: " << exc.what() << std::endl;
    return 1;
  }
  return 0;
}
