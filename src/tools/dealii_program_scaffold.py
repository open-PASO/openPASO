"""The deal.II program scaffolds served beside participant_dealii.py,
participant_dealii_transient.py and participant_dealii_elastic.py, their holes
elided.

These texts are what knowledge(topic='coupling', solver='dealii') shows (the
transient one with physics='transient', the elastic one with
physics='elasticity') and what write_participant_contract writes as
dealii_side.cc, dealii_side_transient.cc or dealii_side_elastic.cc next to the
wrapper. They are GENERATED: data/coupling_participants/dealii_side.cc,
dealii_side_transient.cc and dealii_side_elastic.cc are the same programs with
their five holes filled (the suite builds and runs them), and SCAFFOLD,
TRANSIENT_SCAFFOLD and ELASTIC_SCAFFOLD are those files with every marked hole
cut by coupling_knowledge._elide_cc. The complete programs are not served and
need not ship with an install; these texts do.
tests/test_the_dealii_program_is_served_by_the_door_and_the_writer.py,
tests/test_the_transient_dealii_program_is_served_as_a_scaffold.py and
tests/test_the_elastic_dealii_program_is_served_as_a_scaffold.py fail when they
drift. To regenerate after editing a .cc:

    python -c "import sys; sys.path.insert(0, 'src'); from tools.coupling_knowledge import regenerate_dealii_scaffold; regenerate_dealii_scaffold()"
"""

SCAFFOLD = r'''/* deal.II side of a coupling run by the openPASO `couple` driver:
 * -div(k grad u) + c u = f on ONE rectangle, holding the partner's interface
 * trace (DIRICHLET role) or applying its outward flux (NEUMANN role).
 * participant_dealii.py writes dealii_input.txt, builds this file into
 * ./build and runs ./build/dealii_side <input file> <interface output file>,
 * both absolute paths (the field file goes beside the interface file).
 *
 * AS SERVED IT DOES NOT COMPILE: its five holes are yours (1 mesh and
 * boundary ids, 2 coefficient and source, 3 assembly, 4 boundary data,
 * 5 solve). The comment above each hole is its contract: the names it may
 * use, what it must leave set, and what the served lines after it check.
 * How to write it in deal.II is yours; the deal.II calls, one fact each and
 * measured on this install, are in write_participant_contract's reply for
 * this file; fill_hole(path=<this file>, hole=k, code=...) fills hole k and
 * changes nothing else. The rest -- input, interface
 * nodes, checks, consistent flux recovery, output -- is served and runs as it
 * stands once the holes are filled. Holes 1, 3, 4 and 5 fill variables
 * declared above them: keep their own helpers inside a { } block, since the
 * served lines after them declare names of their own.
 *
 * INPUT lines: side dirichlet|neumann; k (one number, or four: the full
 * 2x2 conductivity row by row); reaction; box x0 x1 y0 y1;
 * interface x|y <position> (the line x = .. or y = ..); held (the outer edges
 * the outer data hold, by the problem file's names left, right, bottom, top,
 * or none: every other outer edge is natural; the outer edges are the box's
 * edges less the interface); mesh nx ny; degree; level; samples n, then
 * n lines "s value" (the partner's trace on the Dirichlet role, its outward
 * flux on the Neumann role, at s along the interface); source mx my, then my
 * lines of mx values (f on a uniform grid of the box); outer mx my, the same
 * for the outer data on the held edges.
 * THE n = 1 CASE (the wrapper's config.json declares no interface): "interface
 * none", "side none" and "samples 0". No face carries INTERFACE_ID, every
 * edge of the box is an outer edge, held where the outer data hold it,
 * nothing is recovered and no interface file is written; the field and
 * cells files are, and every other check runs as on a coupled side.
 * OUTPUT: dealii_interface.txt, "x y u q s" per interface node in order along
 * it (q = int q_out phi_i ds, the functional of this side's OUTWARD flux
 * q_out; s = (|A||u| + |volume_rhs|) at that row, the scale of the computed
 * residual q is); dealii_field.txt, "x y u" per
 * support point; dealii_cells.txt, per cell its field rows, and
 * dealii_interface_cells.txt, per interface face its interface rows, each in
 * fe's own dof order after a first line "# ..." of its unit support points. On the console: deal.II's own version line (the library's
 * version and git revision, from its headers, through its log stream), then
 * "NDOF = <n>", "VOLUME_SOURCE on|off", the residual the served solve check
 * measured, and a closing line.
 */
#include <deal.II/base/config.h>
static_assert(DEAL_II_VERSION_GTE(9, 5, 0), "this program needs deal.II 9.5 or newer, and the build found "
                                            "an older one: set DEAL_II_DIR to the tree discover names");
#include <deal.II/base/function.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/revision.h>
#include <deal.II/base/tensor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace dealii;

struct Input
{
  bool coupled = true;            // false: "interface none", the n = 1 case
  std::string side, axis_name;
  double reaction = 0, x0 = 0, x1 = 1, y0 = 0, y1 = 1, position = 0;
  Tensor<2, 2> K;                // the conductivity; k times the identity when the input gives one k
  unsigned int nx = 0, ny = 0, degree = 1, level = 1, mx = 0, my = 0, gx = 0, gy = 0;
  bool held[4] = {false, false, false, false};   // the outer edges the outer data hold: left, right, bottom, top
  double solver_tol = 0;          // the solver tolerance config.json declares with its test (0: none, reported)
  bool direct = false;            // config.json declares solver_tol 0: a direct solve
  unsigned int print_digits = 0;  // the significant digits config.json declares its numbers printed with (0: none)
  std::vector<double> s, v, f, g;   // the partner's samples along the interface; the source and outer-data grids
};

const char *const EDGE[4] = {"left", "right", "bottom", "top"};   // the box's edges by the problem file's names

[[noreturn]] void fail(const std::string &what)
{
  std::cerr << "dealii_side: " << what << std::endl;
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
  std::string line, key, need = " side k box interface held mesh samples source outer ";
  while (std::getline(file, line))
  {
    std::istringstream ls(line);
    if (!(ls >> key))
      continue;
    if (need.find(" " + key + " ") != std::string::npos)
      need.erase(need.find(" " + key + " "), key.size() + 1);
    if (key == "side") ls >> in.side;
    else if (key == "k")
    {
      // "k none": config.json's k varies (an expression, or by region), and hole 2 builds coefficient(p); in.K is
      // then not a number, so a hole that reads it yields NaN, never a k the problem did not state
      std::vector<double> k;
      std::string rest;
      std::getline(ls, rest);
      std::istringstream ks(rest);
      std::string first;
      if (std::istringstream(rest) >> first && first == "none")
        k.push_back(std::numeric_limits<double>::quiet_NaN());
      else
        for (double c; ks >> c;)
          k.push_back(c);
      if (k.size() != 1 && k.size() != 4)
        fail("the k line needs one number or four (k11 k12 k21 k22)");
      for (unsigned int i = 0; i < 4; ++i)
        in.K[i / 2][i % 2] = k.size() == 1 ? (i % 3 == 0 ? k[0] : 0.0) : k[i];
      ls.clear();
    }
    else if (key == "reaction") ls >> in.reaction;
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
      in.s.resize(count), in.v.resize(count);
      for (unsigned int i = 0; i < count; ++i)
        file >> in.s[i] >> in.v[i];
    }
    else if (key == "source")
    {
      ls >> in.mx >> in.my;
      in.f.resize(in.mx * in.my);
      for (double &val : in.f)
        file >> val;
    }
    else if (key == "outer")
    {
      ls >> in.gx >> in.gy;
      in.g.resize(in.gx * in.gy);
      for (double &val : in.g)
        file >> val;
    }
    else
      fail("input key '" + key + "' is not one this program reads");
    if (ls.fail() || (file.fail() && !file.eof()))
      fail("input line '" + line + "' (or the values after it) did not parse");
  }
  if (need != " " || (in.coupled && ((in.side != "dirichlet" && in.side != "neumann") || in.s.empty())) ||
      in.mx < 2 || in.my < 2 || in.gx != in.mx || in.gy != in.my)
    fail("cannot read " + name + ": it lacks" + need + "or has no side, samples or source grid, or an outer-data grid "
         "that is not the source's");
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

// The partner's samples at s along the interface (samples_at).
double partner_at(const Input &in, const double s)
{
  std::vector<std::pair<double, double>> sv;
  for (unsigned int i = 0; i < in.s.size(); ++i)
    sv.emplace_back(in.s[i], in.v[i]);
  std::sort(sv.begin(), sv.end());
  std::vector<double> ss;
  for (const auto &q : sv)
    ss.push_back(q.first);
  return samples_at(ss, in.degree, s, [&](unsigned int i) { return sv[i].second; });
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

double source_sample(const Input &in, const Point<2> &p)
{
  return grid_lagrange(in.x0, in.x1, in.y0, in.y1, in.mx, in.my, in.degree, p,
                       [&](unsigned int i, unsigned int j) { return in.f[std::size_t(j) * in.mx + i]; });
}

// The outer data the wrapper gave for the held outer edges, as a Function<2>: outer.value(p). The grid runs through
// the support points, so at a support point (a grid point at the coordinate identity) it is the grid's own value
// there, the wrapper's value of the data at that point; elsewhere the cell's Q_k Lagrange interpolant (grid_lagrange).
class OuterData : public Function<2>
{
public:
  explicit OuterData(const Input &in)
    : in(in), tol(coord_tol(in.print_digits, std::max(in.x1 - in.x0, in.y1 - in.y0), {in.x0, in.x1, in.y0, in.y1}))
  {}
  double value(const Point<2> &p, const unsigned int = 0) const override
  {
    const double hx = (in.x1 - in.x0) / (in.gx - 1), hy = (in.y1 - in.y0) / (in.gy - 1);
    const double i = std::round((p[0] - in.x0) / hx), j = std::round((p[1] - in.y0) / hy);
    if (i >= 0 && j >= 0 && i < in.gx && j < in.gy && std::abs(in.x0 + i * hx - p[0]) <= tol &&
        std::abs(in.y0 + j * hy - p[1]) <= tol)
      return in.g[std::size_t(j) * in.gx + std::size_t(i)];
    return grid_lagrange(in.x0, in.x1, in.y0, in.y1, in.gx, in.gy, in.degree, p,
                         [&](unsigned int a, unsigned int b) { return in.g[std::size_t(b) * in.gx + a]; });
  }

private:
  const Input &in;
  const double tol;
};

// The partner's samples as a Function<2> of a point on the interface (the
// trace on the Dirichlet role, the outward flux on the Neumann role), ready for
// interpolate_boundary_values or a face quadrature: partner.value(p).
class PartnerData : public Function<2>
{
public:
  PartnerData(const Input &in, const unsigned int along) : in(in), along(along) {}
  double value(const Point<2> &p, const unsigned int = 0) const override { return partner_at(in, p[along]); }

private:
  const Input &in;
  const unsigned int along;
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
    // served: the outer edges (the box's edges less the interface) and the outer data. The data hold the edges
    // in.held names, at outer.value(p); every other outer edge is natural. edges_at(p): the outer edges p lies on
    // (bit e for EDGE[e]); on_held(p): p lies on an outer edge the data hold.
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
    // ── HOLE 1 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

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

    FE_Q<2> fe(in.degree);
    DoFHandler<2> dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);
    const MappingQ<2> mapping(1);
    const unsigned int n = dof_handler.n_dofs(), dpc = fe.n_dofs_per_cell();
    std::cout << "\nNDOF = " << n << std::endl;
    std::vector<Point<2>> support(n);
    DoFTools::map_dofs_to_support_points(mapping, dof_handler, support);
    DynamicSparsityPattern dsp(n);
    DoFTools::make_sparsity_pattern(dof_handler, dsp);
    SparsityPattern sparsity;
    sparsity.copy_from(dsp);
    SparseMatrix<double> system_matrix(sparsity);
    Vector<double> volume_rhs(n), system_rhs(n), solution(n);
    std::map<types::global_dof_index, double> boundary_values;
    std::vector<types::global_dof_index> dofs(dpc);   // served: room for one cell's dof indices

    // HOLE 2 OF 5 -- THE COEFFICIENT AND THE SOURCE, for hole 3.
    // Uses: in.K (the conductivity the wrapper passed, a Tensor<2, 2> that is
    // k times the identity when the input gave one k, NaN where config.json's
    // k varies, "k none": build coefficient(p) from that k here) and source_sample(in, p)
    // (the wrapper's samples of f, interpolated to a point p).
    // Leaves: `coefficient`, callable with a const Point<2> p, giving the
    // conductivity at p as a Tensor<2, 2>, and `source`, callable the same
    // way, giving the value of f at p as a double. Both are declared here at
    // the level of main (inside a { } block they end at its brace, and the
    // build stops on hole 3's first use of them). Hole 3 reads both.
    // The lines after it stop unless source(p) equals the wrapper's samples
    // at every sample point.
    // ── HOLE 2 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

    double f_max = 0, f_gap = 0;   // served: `source` is the source the wrapper passed
    for (unsigned int j = 0; j < in.my; ++j)
      for (unsigned int i = 0; i < in.mx; ++i)
      {
        const double fij = in.f[j * in.mx + i];
        const Point<2> p(in.x0 + (in.x1 - in.x0) * i / (in.mx - 1), in.y0 + (in.y1 - in.y0) * j / (in.my - 1));
        f_max = std::max(f_max, std::abs(fij)), f_gap = std::max(f_gap, std::abs(source(p) - fij));
      }
    if (f_gap > ZERO_REL * f_max)
      fail("SOURCE: source(p) differs from the wrapper's samples by up to " + num(f_gap) +
           "; one f must reach both (config source_expr or F_SRC in the wrapper)");

    // HOLE 3 OF 5 -- THE ASSEMBLY, WITH NO BOUNDARY CONDITION IN IT.
    // Uses: dof_handler (FE_Q of degree in.degree on the mesh), fe, mapping,
    // dpc (the dofs of one cell), dofs (declared above: room for one cell's dpc
    // dof indices), n, in.reaction (c below), and coefficient and source from
    // hole 2.
    // Leaves: `system_matrix` (built on sparsity, zero on entry) holding the
    // finite element matrix of -div(K grad u) + c u over the whole box, and
    // `volume_rhs` (zero on entry) holding the load vector of f. Neither carries
    // a boundary value or a constraint: the consistent flux recovery reads
    // system_matrix u - volume_rhs on the interface rows, and a row a boundary
    // condition emptied has lost the flux it carried.
    // The lines after it stop when f is non-zero and volume_rhs is zero and,
    // with no reaction, when a row of system_matrix at a dof inside the box
    // does not sum to zero or, K being one tensor for the side, when
    // system_matrix does not give the two uniform unit gradients (the fields x
    // and y) the energy K_ab times the box's area, which the matrix of
    // -div(K grad u) gives them for any rule summed over all its points. With
    // a reaction c they stop when the entries of system_matrix do not sum to
    // c times the box's area, the sum the matrix of -div(K grad u) + c u has
    // for any rule summed over all its points (its test functions sum to one
    // and their gradients to zero). They print two sums of volume_rhs beside
    // the integrals a load vector of f gives them (the
    // VOLUME_SOURCE lines: its sum beside the integral of f over the box, its
    // test functions summing to one, and its sum weighted by f at the support
    // points beside the integral of f times its interpolant). A quadrature's
    // error is in them, and no number judges them here.
    // ── HOLE 3 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

    // served: the interface dofs in order along it, and the load the partner's
    // flux makes there
    std::vector<types::global_dof_index> iface;
    for (unsigned int i = 0; i < n; ++i)
      if (in.coupled && std::abs(support[i][AX] - in.position) <= tol)
        iface.push_back(i);
    std::sort(iface.begin(), iface.end(), [&](auto a, auto b) { return support[a][AL] < support[b][AL]; });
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
              flux_load(dofs[i]) += partner.value(fe_face.quadrature_point(q)) * phi_ds;
            }
        }
    if (f_max > 0 && volume_rhs.linfty_norm() == 0)
      fail("VOLUME_SOURCE: the source is not zero and volume_rhs is: hole 3 never integrated f");
    // served: for a finite element function w = sum_i w_i phi_i, a load vector of f has sum_i
    // volume_rhs_i w_i near the integral of f w over the box, to the error of the rule that built it. Two
    // such sums are printed beside their integrals, the integrals taken with a finer Gauss rule than an
    // assembly needs: w = 1 (the test functions sum to one, so volume_rhs sums to the integral of f) and
    // w = f at the support points (f times its interpolant cannot cancel over the box, as f alone can).
    // No number judges them here. Measured on coarse meshes, f written out or sampled: a right load
    // meets the first to within 8 % of the integral of |f| and the second to within 35 % of that of
    // |f w| with one Gauss point per cell, both to within 2e-2 with two; a load summed without its test
    // function is about the dofs of a cell times the right one.
    Vector<double> f_node(n);
    for (unsigned int i = 0; i < n; ++i)
      f_node(i) = source(support[i]);
    double b_sum[2] = {0, 0}, f_int[2] = {0, 0};
    FEValues<2> fe_sum(mapping, fe, QGauss<2>(fe.degree + 2), update_values | update_quadrature_points | update_JxW_values);
    for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fe_sum.reinit(cell);
      cell->get_dof_indices(dofs);
      for (unsigned int q = 0; q < fe_sum.n_quadrature_points; ++q)
      {
        double f_interp = 0;
        for (unsigned int i = 0; i < dpc; ++i)
          f_interp += f_node(dofs[i]) * fe_sum.shape_value(i, q);
        const double f_here = source(fe_sum.quadrature_point(q)), w = fe_sum.JxW(q);
        f_int[0] += f_here * w;
        f_int[1] += f_here * f_interp * w;
      }
    }
    for (unsigned int i = 0; i < n; ++i)
      b_sum[0] += volume_rhs(i), b_sum[1] += volume_rhs(i) * f_node(i);
    for (unsigned int k = 0; k < 2; ++k)
      std::cout << "VOLUME_SOURCE " << k << ": volume_rhs sums to " << num(b_sum[k]) << ", the integral " << num(f_int[k]) << std::endl;
    if (in.reaction == 0)
    {
      double worst = 0;
      unsigned int row_at = 0;
      for (unsigned int i = 0; i < n; ++i)
      {
        const Point<2> &p = support[i];
        if (p[0] <= in.x0 + tol || p[0] >= in.x1 - tol || p[1] <= in.y0 + tol || p[1] >= in.y1 - tol)
          continue;                   // a dof on the boundary
        double sum = 0, size = 0;
        for (auto it = system_matrix.begin(i); it != system_matrix.end(i); ++it)
          sum += it->value(), size += std::abs(it->value());
        if (size > 0 && std::abs(sum) > worst * size)
          worst = std::abs(sum) / size, row_at = i;
      }
      if (worst > gam(n))
        fail("MATRIX: with no reaction every row of the matrix of -div(K grad u) sums to zero (the gradients of its "
             "test functions sum to zero), and the row of the dof at (" + num(support[row_at][0]) + ", " +
             num(support[row_at][1]) + ") sums to " + num(worst) + " of the size of its entries: hole 3's system_matrix "
             "carries more than that operator");
      // served: system_matrix is the matrix of -div(K grad u), read off the two uniform unit gradients where K is one
      // tensor for the whole side (the elastic program reads its stiffness off the uniform unit strains the same way):
      // the interpolant of a linear field is the field itself, so its gradient is constant and system_matrix gives
      // the fields x and y the energy K_ab times the box's area for any rule summed over all its points (the
      // weights of a cell's rule sum to its measure)
      if (std::isfinite(in.K[0][0]) && std::isfinite(in.K[0][1]) && std::isfinite(in.K[1][0]) && std::isfinite(in.K[1][1]))
      {
        const double xc = 0.5 * (in.x0 + in.x1), yc = 0.5 * (in.y0 + in.y1);
        const double area = (in.x1 - in.x0) * (in.y1 - in.y0);
        Vector<double> lin[2] = {Vector<double>(n), Vector<double>(n)};
        for (unsigned int i = 0; i < n; ++i)
          lin[0](i) = support[i][0] - xc, lin[1](i) = support[i][1] - yc;
        for (unsigned int a = 0; a < 2; ++a)
          for (unsigned int b = 0; b < 2; ++b)
          {
            const double got = system_matrix.matrix_scalar_product(lin[a], lin[b]), want = area * in.K[a][b];
            double absum = 0;
            for (auto it = system_matrix.begin(); it != system_matrix.end(); ++it)
              absum += std::abs(lin[a](it->row()) * it->value() * lin[b](it->column()));
            if (!(std::abs(got - want) <= gam(system_matrix.n_nonzero_elements() + n) * (absum + std::abs(want))))
              fail(std::string("ASSEMBLY: the energy of the uniform unit gradients along ") + "xy"[a] + " and " + "xy"[b] +
                   " is " + num(got) + " from system_matrix and " + num(want) + " from K over the box (K_" + "xy"[a] +
                   "xy"[b] + " times its area): system_matrix is not the matrix of -div(K grad u), which gives a "
                   "linear field that energy for any rule summed over all its points");
          }
      }
    }
    else
    {
      // served: with a reaction c the test functions sum to one and their gradients to zero, so the entries of
      // system_matrix sum to c times the box's area for any rule summed over all its points (the transient program's
      // step check without its time term); the row sums and the energies depend on the rule there and are not judged
      double m_sum = 0, m_abs = 0;
      for (auto it = system_matrix.begin(); it != system_matrix.end(); ++it)
        m_sum += it->value(), m_abs += std::abs(it->value());
      const double m_want = in.reaction * (in.x1 - in.x0) * (in.y1 - in.y0);
      if (!(std::abs(m_sum - m_want) <= gam(system_matrix.n_nonzero_elements() + n) * m_abs))
        fail("ASSEMBLY: with the reaction c = " + num(in.reaction) + " the entries of system_matrix sum to " +
             num(m_sum) + ", and those of the matrix of -div(K grad u) + c u sum to c times the area of the box, " +
             num(m_want) + ", so system_matrix is " + num(m_sum / m_want) + " times that: its test functions sum to "
             "one and their gradients to zero, for any rule summed over all its points");
    }
    std::cout << "VOLUME_SOURCE " << (f_max > 0 ? "on" : "off") << ": max|f| = " << f_max
              << ", max|volume_rhs| = " << volume_rhs.linfty_norm() << "; volume_rhs sums to " << b_sum[0]
              << " (the integral of f: " << f_int[0] << ") and, weighted by f at the support points, to " << b_sum[1]
              << " (the integral of f times its interpolant: " << f_int[1] << ")" << std::endl;
    system_rhs = volume_rhs;
    const double matrix_size = system_matrix.frobenius_norm();   // served: hole 4 leaves system_matrix as it is

    // HOLE 4 OF 5 -- THE BOUNDARY DATA.
    // Uses: support (the support point of each dof), n, dirichlet (the role),
    // outer (the outer data, a Function<2>: outer.value(p)), on_held (true at a
    // point of an outer edge the outer data hold), AX and AL (the coordinates
    // the interface fixes and runs along), in.position, lo and hi (the
    // interface ends), tol, INTERFACE_ID, partner (the partner's data along the
    // interface, a Function<2>: its trace on the Dirichlet role, its outward
    // flux on the Neumann role) and flux_load (per dof, the integral of that
    // data times phi_i over the interface faces).
    // Leaves: `boundary_values` (dof to value, empty on entry) holding exactly
    // the held dofs, all of them on the boundary: every dof inside the box
    // stays free. Every outer edge the outer data hold is held at
    // outer.value of each dof's support point, and every outer edge they
    // state natural is free. On the Dirichlet role every interface dof is
    // held at partner.value of its support point, on the Neumann role none
    // is. An interface end that lies on a held edge is held too: on the
    // Dirichlet role at outer.value or at partner.value of its support point,
    // on the Neumann role at outer.value. That partner value is the partner's
    // own value at its end: outer.value when the partner holds its end too, the
    // value its solve left there when it does not, and the wrapper's starting
    // value on a coupling's first iteration. The lines after it accept
    // either, so they cannot see a partner end left free. Held at outer.value,
    // the end does not depend on the partner. On the
    // Neumann role system_rhs (equal to volume_rhs on entry) also carries the
    // partner's flux as a load with its sign unchanged, the partner's outward
    // flux being this side's inward one: system_rhs minus volume_rhs equals
    // flux_load on the interface dofs. system_matrix stays as hole 3 left it.
    // With no interface (in.coupled false, the n = 1 case) every edge of the
    // box is an outer edge, held where the outer data hold it.
    // The lines after it check what boundary_values holds at every dof, by
    // where the dof lies, and that system_matrix is unchanged. No line reads
    // the load: where it is left out and the solve leaves system_matrix u -
    // volume_rhs at the floating-point zero on the interface rows (a direct
    // solve), the wrapper's export self-check stops. Otherwise its absence, its
    // sign and its size are judged after the level, by the audit's checks of
    // the field.
    // ── HOLE 4 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

    // served: what hole 4 left, against the input, at every dof by where it lies: inside the box, on
    // an outer edge, on the interface between its ends, or at an interface end. One rule with the
    // participant library's (openpaso_interface.held_boundary_reason), stopped under its one label: a held
    // value on the outer edges is its datum to ZERO_REL of the largest finite datum or held value compared
    // there (held_scale[0]), and one that is not finite is not. The library leaves the interface to the trace
    // check; here a held interface dof on the Dirichlet role is the partner's trace to ZERO_REL of the largest
    // finite trace or held value compared there (held_scale[1]), a scale of its own. An interface end on a
    // held edge, which on that role may carry either, enters neither scale and is compared with each at that
    // one's scale, its own two values with it.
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
      return "the dof at (" + num(support[i][0]) + ", " + num(support[i][1]) + ") is " +
             (held(i) ? "held at " + num(boundary_values.at(i), digits) +
                          (std::isfinite(boundary_values.at(i)) ? "" : " (not a finite value)")
                      : std::string("free"));
    };
    for (const auto &[i, g] : boundary_values)
    {
      const Point<2> &p = support[i];
      const bool on_trace = dirichlet && std::abs(p[AX] - in.position) <= tol;
      if (on_held(p) != on_trace)   // one datum here
        for (const double v : {g, on_trace ? partner.value(p) : outer.value(p)})
          if (std::isfinite(v))
            held_scale[on_trace] = std::max(held_scale[on_trace], std::abs(v));
    }
    for (unsigned int i = 0; i < n; ++i)
    {
      const Point<2> &p = support[i];
      // where it lies: on the interface (between its ends, or at an end, where it meets an outer edge), on an outer
      // edge (the box's edges less the interface; with no interface, the n = 1 case, every edge of the box), or
      // inside the box; an outer edge is held where the outer data hold it (on_held), natural where they say so
      const unsigned int on = edges_at(p);
      const bool on_if = in.coupled && std::abs(p[AX] - in.position) <= tol;
      const bool at_end = on_if && on != 0;
      const bool inside = !on_if && on == 0;
      const bool edge_held = on_held(p);
      const double held_value = edge_held ? outer.value(p) : 0.0;
      std::string edges;   // the outer edges it lies on, by name
      for (unsigned int e = 0; e < 4; ++e)
        if (on >> e & 1u)
          edges += std::string(edges.empty() ? "" : " and ") + EDGE[e] + (in.held[e] ? " (held)" : " (natural)");
      const double trace = on_if ? partner.value(p) : 0.0;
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
             (edge_held ? "holds it at outer.value(p) (" + num(held_value, d) + ")"
                        : std::string("leaves it free, the outer data stating it natural")));
      if (on_if && !at_end && (dirichlet ? !held_at(i, trace, true) : held(i)))
        fail("OUTER BOUNDARY: on the " + in.side + " role " + left(i, d) + " and lies on the interface between its "
             "ends; hole 4 " +
             (dirichlet ? "holds it at partner.value(p) (" + num(trace, d) + ")"
                        : std::string("leaves it free, the partner's flux being a load")));
      if (at_end && !(edge_held ? held_at(i, held_value, false) || (dirichlet && held_at(i, trace, true))
                                : dirichlet ? held_at(i, trace, true) : !held(i)))
        fail("OUTER BOUNDARY: on the " + in.side + " role " + left(i, d) + " and is an end of the interface, on "
             "the outer edge " + edges + "; hole 4 " +
             (edge_held ? "holds it at " + (dirichlet ? "partner.value(p) (" + num(trace, d) + ") or " : std::string()) +
                            "outer.value(p) (" + num(held_value, d) + ")"
                        : (dirichlet ? "holds it at partner.value(p) (" + num(trace, d) + ")" : std::string("leaves it free")) +
                            ", as every interface dof"));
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
    // they came in: the flux recovery after it reads both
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
    // ── HOLE 5 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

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

    // served: the interface functional of the outward flux, q_i = -r_i = int q phi_i ds,
    // r = system_matrix u - volume_rhs (the volume load alone, no boundary condition);
    // participant_dealii.py turns it into the density.
    r -= volume_rhs;
    std::vector<double> q(iface.size());
    for (unsigned int j = 0; j < iface.size(); ++j)
      q[j] = -r(iface[j]);
    // served: the scale of that computed residual at each interface row, (|A||u| + |volume_rhs|)_i (Higham 2002, the
    // componentwise bound for a computed residual): the wrapper tells a zero residual from a load by it
    std::vector<double> sc(iface.size());
    for (unsigned int j = 0; j < iface.size(); ++j)
    {
      sc[j] = std::abs(volume_rhs(iface[j]));
      for (auto it = system_matrix.begin(iface[j]); it != system_matrix.end(iface[j]); ++it)
        sc[j] += std::abs(it->value()) * std::abs(solution(it->column()));
    }

    std::ofstream field_file(out_field);   // the n = 1 case writes no interface file
    std::ofstream if_file;
    if (in.coupled)
      if_file.open(out_if);
    if ((in.coupled && !if_file) || !field_file)
      fail("cannot write " + out_if + " or " + out_field);
    char buf[192];
    for (unsigned int j = 0; j < iface.size(); ++j)
    {
      const Point<2> &p = support[iface[j]];
      std::snprintf(buf, sizeof buf, "%.17g %.17g %.17g %.17g %.17g\n", p[0], p[1], solution(iface[j]), q[j], sc[j]);
      if_file << buf;
    }
    for (unsigned int i = 0; i < n; ++i)
    {
      std::snprintf(buf, sizeof buf, "%.17g %.17g %.17g\n", support[i][0], support[i][1], solution(i));
      field_file << buf;
    }
    {   // served: the declared cells, each in fe's own dof order after a first line "# ..." of the unit support
        // points of that order (fe.get_unit_support_points(), fe.get_unit_face_support_points()): dealii_cells.txt,
        // per cell its rows of dealii_field.txt; dealii_interface_cells.txt, per interface face its rows of
        // dealii_interface.txt. The wrapper puts them into VTK order from those points.
      const std::string dir = out_if.substr(0, out_if.find_last_of('/') + 1);
      std::ofstream cell_file(dir + "dealii_cells.txt"), face_file;
      if (in.coupled)
        face_file.open(dir + "dealii_interface_cells.txt");
      cell_file.precision(17), face_file.precision(17);
      cell_file << '#';
      for (const Point<2> &p : fe.get_unit_support_points())
        cell_file << ' ' << p[0] << ' ' << p[1];
      face_file << '#';
      for (const Point<1> &p : fe.get_unit_face_support_points())
        face_file << ' ' << p[0];
      cell_file << '\n', face_file << '\n';
      std::vector<unsigned int> row(n);   // an interface dof's row of dealii_interface.txt
      for (unsigned int j = 0; j < iface.size(); ++j)
        row[iface[j]] = j;
      std::vector<types::global_dof_index> cd(dpc), fd(fe.n_dofs_per_face());
      for (const auto &cell : dof_handler.active_cell_iterators())
      {
        cell->get_dof_indices(cd);
        for (unsigned int i = 0; i < dpc; ++i)
          cell_file << cd[i] << (i + 1 < dpc ? ' ' : '\n');
        for (const auto &face : cell->face_iterators())
          if (face->at_boundary() && face->boundary_id() == INTERFACE_ID)
          {
            face->get_dof_indices(fd);
            for (unsigned int i = 0; i < fd.size(); ++i)
              face_file << row[fd[i]] << (i + 1 < fd.size() ? ' ' : '\n');
          }
      }
    }
    if (in.coupled)
      std::cout << "deal.II " << in.side << " side, level " << in.level << ": " << iface.size()
                << " interface nodes, max|u| = " << solution.linfty_norm() << std::endl;
    else
      std::cout << "deal.II, no interface (the n = 1 case), level " << in.level << ": max|u| = "
                << solution.linfty_norm() << std::endl;
  }
  catch (std::exception &exc)
  {
    std::cerr << "dealii_side: " << exc.what() << std::endl;
    return 1;
  }
  return 0;
}
'''


TRANSIENT_SCAFFOLD = r'''/* deal.II side of a TIME-DEPENDENT coupling run by the openPASO `couple` driver:
 * rhoc du/dt - div(k grad u) + c u = f(x, y, t) on ONE rectangle, marched over
 * the whole window t0..t_end in n_steps steps of the theta scheme, holding
 * the partner's interface trace (DIRICHLET role) or applying its outward flux
 * (NEUMANN role) at every step. participant_dealii_transient.py writes
 * dealii_input.txt, builds this file into ./build and runs
 * ./build/dealii_side_transient <input file> <interface output file>, both
 * absolute paths (the field file goes beside the interface file).
 *
 * AS SERVED IT DOES NOT COMPILE: its five holes are yours (1 mesh and
 * boundary ids, 2 coefficient and source, 3 the step's system, 4 the boundary
 * data at the new time, 5 the step's solve). The comment above each hole is
 * its contract: the names it may use, what it must leave set, and what the
 * served lines after it check. How to write it in deal.II is yours; the
 * deal.II calls, one fact each and measured on this install, are in
 * write_participant_contract's reply for this file; fill_hole(path=<this
 * file>, hole=k, code=...) fills hole k and changes nothing else. Holes
 * 3, 4 and 5 sit inside the served loop over the steps and run once per step.
 * The rest -- input, interface nodes, the field at t0, the loop and the
 * previous step's field, checks, the consistent flux recovery of every step,
 * output -- is served and runs as it stands once the holes are filled. Keep a
 * hole's own helpers inside a { } block, since the served lines after it
 * declare names of their own.
 *
 * THE STEP. With dt = (t_end - t0) / n_steps and theta from the input,
 * step n takes u^n (the field at t^n = t0 + n dt) to u^(n+1) by
 *     (M/dt + theta A) u^(n+1) = (M/dt - (1 - theta) A) u^n
 *                                + theta F^(n+1) + (1 - theta) F^n + N
 * with M the mass matrix weighted by rhoc, A the finite element matrix of
 * -div(K grad u) + c u, F^m the load vector of f at t^m, and N the Neumann
 * role's interface load. The served recovery reads the step's operator and its
 * load without N, so the flux it exports for step n is the THETA-AVERAGED
 * outward flux over that step, theta q^(n+1) + (1 - theta) q^n: the quantity a
 * Neumann partner applies unchanged.
 *
 * INPUT lines: side dirichlet|neumann; k (one number, or four: the 2x2
 * conductivity row by row); rhoc; reaction; box x0 x1 y0 y1; interface x|y
 * <position> (the line x = .. or y = ..); held (the outer edges the outer
 * data hold, by the problem file's names left, right, bottom, top, or none:
 * every other outer edge is natural; the outer edges are the box's edges less
 * the interface); mesh nx ny; degree; level; time t0
 * t_end n_steps theta; samples n m, then n lines "s v_1 .. v_m" (at s along the
 * interface, the partner's trace at t^1 .. t^m on the Dirichlet role, its
 * theta-averaged outward flux over steps 1 .. m on the Neumann role; m =
 * n_steps); initial mx my, then my lines of mx values (u at t0 on a
 * uniform grid of the box); source mx my L, then L blocks of my lines of mx
 * values (f at t^0 .. t^(L-1), L = n_steps + 1); outer mx my L, the same for
 * the outer data on the held edges.
 * THE n = 1 CASE (the wrapper's config.json declares no interface): "interface
 * none", "side none" and "samples 0 n_steps". No face carries INTERFACE_ID,
 * every edge of the box is an outer edge, held where the outer data hold it
 * at every step, nothing is recovered and no interface file is
 * written; the field and cells files are, and every other check runs as on a
 * coupled side.
 * OUTPUT: dealii_interface.txt, one line per interface node in order along it,
 * "x y u^1 .. u^N q^1 .. q^N s^1 .. s^N" (u at t^1 .. t^N; q = int q_out phi_i ds, the
 * functional of this side's theta-averaged OUTWARD flux q_out over steps 1 .. N; s = (|A||u| + |volume_rhs|) at
 * that row, the scale of the computed residual q is, per step); dealii_field.txt, "x y u" per
 * support point at t_end; dealii_steps.txt, one line per time level m = 0 .. n_steps, u at t^m at
 * every support point in the order of dealii_field.txt's rows (the time steps a transient weak form
 * is judged at); dealii_cells.txt, per cell its field rows, and
 * dealii_interface_cells.txt, per interface face its interface rows, each in
 * fe's own dof order after a first line "# ..." of its unit support points. On the console: deal.II's own version line (the
 * library's version and git revision, from its headers, through its log
 * stream), then "NDOF = <n>", "SOURCE on|off", one line per step and a closing
 * line.
 */
#include <deal.II/base/config.h>
static_assert(DEAL_II_VERSION_GTE(9, 5, 0), "this program needs deal.II 9.5 or newer, and the build found "
                                            "an older one: set DEAL_II_DIR to the tree discover names");
#include <deal.II/base/function.h>
#include <deal.II/base/logstream.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/revision.h>
#include <deal.II/base/tensor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace dealii;

struct Input
{
  bool coupled = true;            // false: "interface none", the n = 1 case
  std::string side, axis_name;
  double rhoc = 1, reaction = 0, x0 = 0, x1 = 1, y0 = 0, y1 = 1, position = 0;
  double t0 = 0, t_end = 1, theta = 0.5;
  Tensor<2, 2> K;                       // the conductivity; k times the identity when the input gives one k
  unsigned int nx = 0, ny = 0, degree = 1, level = 1, n_steps = 0, mx = 0, my = 0;
  bool held[4] = {false, false, false, false};   // the outer edges the outer data hold: left, right, bottom, top
  double solver_tol = 0;          // the solver tolerance config.json declares with its test (0: none, reported)
  bool direct = false;            // config.json declares solver_tol 0: a direct solve
  unsigned int print_digits = 0;  // the significant digits config.json declares its numbers printed with (0: none)
  std::vector<double> s;                // the partner's sample points along the interface, ascending
  std::vector<std::vector<double>> v;   // v[i][n]: its datum for step n at s[i]
  std::vector<double> u0, f, g;         // on the mx by my grid: u at t0; f and the outer value per time level
};

const char *const EDGE[4] = {"left", "right", "bottom", "top"};   // the box's edges by the problem file's names

[[noreturn]] void fail(const std::string &what)
{
  std::cerr << "dealii_side_transient: " << what << std::endl;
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
  std::string line, key, need = " side k rhoc box interface held mesh time samples initial source outer ";
  unsigned int grid[3][3] = {};         // mx, my and the time levels of initial, source, outer
  auto values = [&](std::vector<double> &into, const unsigned int k) {
    into.resize(std::size_t(grid[k][0]) * grid[k][1] * grid[k][2]);
    for (double &val : into)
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
    else if (key == "k")
    {
      // "k none": config.json's k varies (an expression, or by region), and hole 2 builds coefficient(p); in.K is
      // then not a number, so a hole that reads it yields NaN, never a k the problem did not state
      std::vector<double> k;
      std::string rest;
      std::getline(ls, rest);
      std::istringstream ks(rest);
      std::string first;
      if (std::istringstream(rest) >> first && first == "none")
        k.push_back(std::numeric_limits<double>::quiet_NaN());
      else
        for (double c; ks >> c;)
          k.push_back(c);
      if (k.size() != 1 && k.size() != 4)
        fail("the k line needs one number or four (k11 k12 k21 k22)");
      for (unsigned int i = 0; i < 4; ++i)
        in.K[i / 2][i % 2] = k.size() == 1 ? (i % 3 == 0 ? k[0] : 0.0) : k[i];
      ls.clear();
    }
    else if (key == "rhoc") ls >> in.rhoc;
    else if (key == "reaction") ls >> in.reaction;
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
    else if (key == "time") ls >> in.t0 >> in.t_end >> in.n_steps >> in.theta;
    else if (key == "samples")
    {
      unsigned int count = 0, columns = 0;
      ls >> count >> columns;
      in.s.resize(count);
      in.v.assign(count, std::vector<double>(columns));
      for (unsigned int i = 0; i < count; ++i)
      {
        file >> in.s[i];
        for (double &val : in.v[i])
          file >> val;
      }
    }
    else if (key == "initial")
    {
      ls >> grid[0][0] >> grid[0][1];
      grid[0][2] = 1;
      values(in.u0, 0);
    }
    else if (key == "source")
    {
      ls >> grid[1][0] >> grid[1][1] >> grid[1][2];
      values(in.f, 1);
    }
    else if (key == "outer")
    {
      ls >> grid[2][0] >> grid[2][1] >> grid[2][2];
      values(in.g, 2);
    }
    else
      fail("input key '" + key + "' is not one this program reads");
    if (ls.fail() || (file.fail() && !file.eof()))
      fail("input line '" + line + "' (or the values after it) did not parse");
  }
  in.mx = grid[0][0], in.my = grid[0][1];
  bool ok = need == " " && (!in.coupled || ((in.side == "dirichlet" || in.side == "neumann") && !in.s.empty())) &&
            in.n_steps > 0 &&
            in.t_end > in.t0 && in.theta >= 0 && in.theta <= 1 && in.mx >= 2 && in.my >= 2;
  for (unsigned int k = 1; k < 3; ++k)
    ok = ok && grid[k][0] == in.mx && grid[k][1] == in.my && grid[k][2] == in.n_steps + 1;
  for (const auto &row : in.v)
    ok = ok && row.size() == in.n_steps;
  if (!ok)
    fail("cannot read " + name + ": it lacks" + need + "or its side, its time line, its samples (one column per step) "
         "or its initial, source and outer grids (one grid, and one per time level t^0 .. t^n_steps) do not agree");
  std::vector<unsigned int> order(in.s.size());
  for (unsigned int i = 0; i < order.size(); ++i)
    order[i] = i;
  std::sort(order.begin(), order.end(), [&](unsigned int a, unsigned int b) { return in.s[a] < in.s[b]; });
  const auto s = in.s;
  const auto v = in.v;
  for (unsigned int i = 0; i < order.size(); ++i)
    in.s[i] = s[order[i]], in.v[i] = v[order[i]];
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

// The partner's datum for step n at s along the interface (samples_at), one step's column at a time.
double partner_at(const Input &in, const unsigned int n, const double s)
{
  return samples_at(in.s, in.degree, s, [&](unsigned int i) { return in.v[i][n]; });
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

double grid_at(const Input &in, const double *values, const Point<2> &p)
{
  return grid_lagrange(in.x0, in.x1, in.y0, in.y1, in.mx, in.my, in.degree, p,
                       [&](unsigned int i, unsigned int j) { return values[std::size_t(j) * in.mx + i]; });
}

// The source the wrapper sampled at time level m (t^m = t0 + m dt), at a point.
double source_sample(const Input &in, const unsigned int m, const Point<2> &p)
{
  return grid_at(in, &in.f[std::size_t(m) * in.mx * in.my], p);
}

// The partner's data for one step as a Function<2> of a point on the interface
// (its trace at t^(step+1) on the Dirichlet role, its theta-averaged outward
// flux over the step on the Neumann role): partner.value(p). The served loop
// sets `step` before each step's holes run.
class PartnerData : public Function<2>
{
public:
  PartnerData(const Input &in, const unsigned int along) : in(in), along(along) {}
  double value(const Point<2> &p, const unsigned int = 0) const override { return partner_at(in, step, p[along]); }
  unsigned int step = 0;

private:
  const Input &in;
  const unsigned int along;
};

// The outer data the wrapper gave for the held outer edges, at one time level, as a
// Function<2>: outer.value(p). The served loop sets `level` to the new time
// level, step + 1, before each step's holes run. The grid runs through the
// support points, so at a support point (a grid point at the coordinate
// identity) it is the grid's own value there, the wrapper's value of the data
// at that point; elsewhere the cell's Q_k Lagrange interpolant (grid_at).
class OuterData : public Function<2>
{
public:
  explicit OuterData(const Input &in)
    : in(in), tol(coord_tol(in.print_digits, std::max(in.x1 - in.x0, in.y1 - in.y0), {in.x0, in.x1, in.y0, in.y1}))
  {}
  double value(const Point<2> &p, const unsigned int = 0) const override
  {
    const double *g = &in.g[std::size_t(level) * in.mx * in.my];
    const double hx = (in.x1 - in.x0) / (in.mx - 1), hy = (in.y1 - in.y0) / (in.my - 1);
    const double i = std::round((p[0] - in.x0) / hx), j = std::round((p[1] - in.y0) / hy);
    if (i >= 0 && j >= 0 && i < in.mx && j < in.my && std::abs(in.x0 + i * hx - p[0]) <= tol &&
        std::abs(in.y0 + j * hy - p[1]) <= tol)
      return g[std::size_t(j) * in.mx + std::size_t(i)];
    return grid_at(in, g, p);
  }
  unsigned int level = 0;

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
    const double dt = (in.t_end - in.t0) / in.n_steps, theta = in.theta;
    PartnerData partner(in, AL);
    OuterData outer(in);
    // served: the outer edges (the box's edges less the interface) and the outer data. The data hold the edges
    // in.held names, at outer.value(p) at the new time; every other outer edge is natural. edges_at(p): the outer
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
    // ── HOLE 1 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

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

    FE_Q<2> fe(in.degree);
    DoFHandler<2> dof_handler(triangulation);
    dof_handler.distribute_dofs(fe);
    const MappingQ<2> mapping(1);
    const unsigned int n = dof_handler.n_dofs(), dpc = fe.n_dofs_per_cell();
    std::cout << "\nNDOF = " << n << std::endl;
    std::vector<Point<2>> support(n);
    DoFTools::map_dofs_to_support_points(mapping, dof_handler, support);
    DynamicSparsityPattern dsp(n);
    DoFTools::make_sparsity_pattern(dof_handler, dsp);
    SparsityPattern sparsity;
    sparsity.copy_from(dsp);
    SparseMatrix<double> system_matrix(sparsity);
    Vector<double> volume_rhs(n), system_rhs(n), solution(n), old_solution(n);
    std::map<types::global_dof_index, double> boundary_values;

    // HOLE 2 OF 5 -- THE COEFFICIENT AND THE SOURCE, for hole 3.
    // Uses: in.K (the conductivity the wrapper passed, a Tensor<2, 2> that is
    // k times the identity when the input gave one k, NaN where config.json's
    // k varies, "k none": build coefficient(p) from that k here) and
    // source_sample(in, m, p) (the wrapper's samples of f at time level m,
    // interpolated to a point p, where m runs from 0 to in.n_steps and time
    // level m is t0 + m dt).
    // Leaves: `coefficient`, callable with a const Point<2> p, giving the
    // conductivity at p as a Tensor<2, 2>, and `source`, callable with p and
    // a time level m, giving the value of f at p at time level m as a double.
    // Both are declared here at the level of main (inside a { } block they
    // end at its brace, and the build stops on hole 3's first use of them).
    // Hole 3 reads both.
    // The lines after it stop unless source(p, m) equals the wrapper's samples
    // at every sample point and every time level.
    // ── HOLE 2 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

    double f_max = 0, f_gap = 0;   // served: `source` is the source the wrapper passed, at every time level
    for (unsigned int m = 0; m <= in.n_steps; ++m)
      for (unsigned int j = 0; j < in.my; ++j)
        for (unsigned int i = 0; i < in.mx; ++i)
        {
          const double fij = in.f[(std::size_t(m) * in.my + j) * in.mx + i];
          const Point<2> p(in.x0 + (in.x1 - in.x0) * i / (in.mx - 1), in.y0 + (in.y1 - in.y0) * j / (in.my - 1));
          f_max = std::max(f_max, std::abs(fij)), f_gap = std::max(f_gap, std::abs(source(p, m) - fij));
        }
    if (f_gap > ZERO_REL * f_max)
      fail("SOURCE: source(p, m) differs from the wrapper's samples by up to " + num(f_gap) +
           "; one f must reach both (config source_expr or F_SRC in the wrapper)");
    std::cout << "SOURCE " << (f_max > 0 ? "on" : "off") << ": max|f| over the window = " << f_max
              << ", and source(p, m) reproduces the wrapper's samples at every time level" << std::endl;

    // served: the interface dofs in order along it; per step, flux_load_i = the integral
    // of partner.value times phi_i over the interface
    std::vector<types::global_dof_index> iface, dofs(dpc);
    for (unsigned int i = 0; i < n; ++i)
      if (in.coupled && std::abs(support[i][AX] - in.position) <= tol)
        iface.push_back(i);
    std::sort(iface.begin(), iface.end(), [&](auto a, auto b) { return support[a][AL] < support[b][AL]; });
    Vector<double> flux_load(n);
    FEFaceValues<2> fe_face(mapping, fe, QGauss<1>(fe.degree + 2),
                            update_values | update_quadrature_points | update_JxW_values);
    auto interface_integrals = [&]() {
      flux_load = 0;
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
                flux_load(dofs[i]) += partner.value(fe_face.quadrature_point(q)) * phi_ds;
              }
          }
    };

    // served: the field at t0, the wrapper's initial samples at the support points
    for (unsigned int i = 0; i < n; ++i)
      old_solution(i) = grid_at(in, in.u0.data(), support[i]);
    solution = old_solution;
    // served: THE TIME STEPS. dealii_steps.txt, beside the field file: one line per time level m = 0 .. n_steps, u
    // at t^m at every support point in the order of dealii_field.txt's rows, full precision; time level 0 is the
    // field at t0 above, time level step + 1 is written as the loop keeps each step's field
    std::ofstream steps_file(out_if.substr(0, out_if.find_last_of('/') + 1) + "dealii_steps.txt");
    if (!steps_file)
      fail("cannot write dealii_steps.txt beside " + out_if);
    auto write_step = [&](const Vector<double> &u) {
      std::string row;
      char b[32];
      for (unsigned int i = 0; i < n; ++i)
        std::snprintf(b, sizeof b, "%.17g ", u(i)), row += b;
      if (!row.empty())
        row.back() = '\n';
      steps_file << row;
    };
    write_step(old_solution);
    std::vector<std::vector<double>> u_out(iface.size(), std::vector<double>(in.n_steps)), q_out = u_out,
                                     s_out = u_out;
    auto held = [&](types::global_dof_index i) { return boundary_values.count(i) > 0; };
    double held_scale[2] = {0, 0};   // the floors' scales, the outer edges' and the interface's: set at each step
    auto held_at = [&](types::global_dof_index i, const double v, const bool on_trace) {
      double scale = held_scale[on_trace];   // that piece's, with this dof's own two values
      for (const double x : {held(i) ? boundary_values.at(i) : 0.0, v})
        scale = std::isfinite(x) ? std::max(scale, std::abs(x)) : scale;
      return held(i) && std::isfinite(boundary_values.at(i)) &&
             std::abs(boundary_values.at(i) - v) <= ZERO_REL * scale;
    };
    auto left = [&](types::global_dof_index i, const int digits) {   // the dof, and what hole 4 left on it
      return "the dof at (" + num(support[i][0]) + ", " + num(support[i][1]) + ") is " +
             (held(i) ? "held at " + num(boundary_values.at(i), digits) +
                          (std::isfinite(boundary_values.at(i)) ? "" : " (not a finite value)")
                      : std::string("free"));
    };

    for (unsigned int step = 0; step < in.n_steps; ++step)
    {
      // served: this step takes old_solution (u at time level step) to solution (u at
      // time level step + 1); partner and outer read this step's data
      const double t_new = in.t0 + (step + 1) * dt;
      const std::string at = "step " + std::to_string(step + 1) + " of " + std::to_string(in.n_steps);
      partner.step = step;
      outer.level = step + 1;
      system_matrix = 0;
      volume_rhs = 0;
      boundary_values.clear();

      // HOLE 3 OF 5 -- THE STEP'S SYSTEM, WITH NO BOUNDARY CONDITION IN IT.
      // Uses: dof_handler (FE_Q of degree in.degree on the mesh), fe, mapping,
      // dpc (the dofs of one cell), dofs (declared above: room for one cell's dpc
      // dof indices), n, dt, theta, step, in.rhoc, in.reaction
      // (c below), old_solution (u^n, the field at time level n = step), and
      // coefficient and source from hole 2.
      // Leaves: `system_matrix` (built on sparsity, zero on entry at every
      // step) holding the step's operator M/dt + theta A, and `volume_rhs` (zero
      // on entry at every step) holding the step's load
      // (M/dt - (1 - theta) A) u^n + theta F^(n+1) + (1 - theta) F^n, with M
      // the mass matrix weighted by in.rhoc, A the finite element matrix of
      // -div(K grad u) + c u, and F^m the load vector of f at time level m.
      // Neither carries a boundary value, a constraint or the interface load:
      // the consistent flux recovery reads system_matrix u - volume_rhs on the
      // interface rows, and a row a boundary condition emptied has lost the
      // flux it carried.
      // The lines after it stop when system_matrix is zero or volume_rhs is
      // not finite, and when the entries of system_matrix do not sum to
      // (rhoc/dt + theta c) times the area of the box (its test functions sum
      // to one, and their gradients to zero, for any rule summed over all its
      // points). The step's load depends on the quadrature, and no number
      // judges it here.
      // ── HOLE 3 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
      //    above asks for, in place of these two lines. ──

      if (system_matrix.frobenius_norm() == 0 || !std::isfinite(volume_rhs.l2_norm()))
        fail("STEP SYSTEM: at " + at + " system_matrix is zero or volume_rhs is not finite: hole 3 assembled nothing");
      {
        // served: the test functions sum to one and their gradients to zero, so the entries of
        // M/dt + theta A sum to (rhoc/dt + theta c) times the area of the box, for any rule summed over all
        // its points (its weights then sum to each cell's measure). The step's load depends on the
        // quadrature of f and of u^n, and no number judges it here.
        double m_sum = 0, m_abs = 0;
        for (auto it = system_matrix.begin(); it != system_matrix.end(); ++it)
          m_sum += it->value(), m_abs += std::abs(it->value());
        const double m_want = (in.rhoc / dt + theta * in.reaction) * (in.x1 - in.x0) * (in.y1 - in.y0);
        if (std::abs(m_sum - m_want) > gam(system_matrix.n_nonzero_elements() + n) * m_abs)
          fail("STEP SYSTEM: at " + at + " the entries of system_matrix sum to " + num(m_sum) + ", and those of "
               "M/dt + theta A sum to (rhoc/dt + theta c) times the area of the box, " + num(m_want) +
               (m_want != 0 ? ", so system_matrix is " + num(m_sum / m_want) + " times that" : "") +
               ": its test functions sum to one and their gradients to zero, for any rule summed over all its points");
      }
      interface_integrals();   // served: this step's flux_load
      system_rhs = volume_rhs;
      const double matrix_size = system_matrix.frobenius_norm();   // served: hole 4 leaves system_matrix as it is

      // HOLE 4 OF 5 -- THE BOUNDARY DATA AT THE NEW TIME.
      // Uses: support (the support point of each dof), n, dirichlet (the role),
      // on_held (true at a point of an outer edge the outer data hold), AX and
      // AL (the coordinates the interface fixes and runs along), in.position,
      // lo and hi (the interface ends), tol,
      // INTERFACE_ID, outer (the outer data on the held edges at the new time
      // t^(n+1), a Function<2>), partner (the partner's data for this step
      // along the interface, a Function<2>: its trace at t^(n+1) on the
      // Dirichlet role, its theta-averaged outward flux over the step on the
      // Neumann role) and flux_load (per dof, the integral of that data times
      // phi_i over the interface faces).
      // Leaves: `boundary_values` (dof to value, empty on entry at every step)
      // holding exactly the held dofs at the new time, all of them on the
      // boundary: every dof inside the box stays free. Every outer edge the
      // outer data hold is held at outer.value of each dof's support point,
      // and every outer edge they state natural is free. On the Dirichlet
      // role every interface dof is
      // held at partner.value of its support point, on the Neumann role none
      // is. An interface end that lies on a held edge is held too: on the
      // Dirichlet role at outer.value or at partner.value of its support
      // point, on the Neumann role at outer.value. That partner value is the
      // partner's own value at its end: outer.value when the partner holds its
      // end too, the value its solve left there when it does not, and the
      // wrapper's starting value on a coupling's first iteration. The lines
      // after it accept either, so they cannot see a partner end left free.
      // Held at outer.value, the end does not depend on the partner. On
      // the Neumann role system_rhs (equal to volume_rhs on entry) also
      // carries the partner's flux as a load with its sign unchanged, the
      // partner's outward flux being this side's inward one: system_rhs minus
      // volume_rhs equals flux_load on the interface dofs. system_matrix stays
      // as hole 3 left it. With no interface (in.coupled false, the n = 1 case)
      // every edge of the box is an outer edge, held where the outer data hold it.
      // The lines after it check what boundary_values holds at every dof, by
      // where the dof lies, and that system_matrix is unchanged. No line reads
      // the load: where it is left out and the solve leaves system_matrix u -
      // volume_rhs at the floating-point zero on the interface rows (a direct
      // solve), the wrapper's export self-check stops. Otherwise its absence, its
      // sign and its size are judged after the level, by the audit's checks of
      // the field.
      // ── HOLE 4 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
      //    above asks for, in place of these two lines. ──

      // served: what hole 4 left at this step, against the input, at every dof by where it lies: inside
      // the box, on an outer edge, on the interface between its ends, or at an interface end. One rule with
      // the participant library's (openpaso_interface.held_boundary_reason), stopped under its one label:
      // a held value on the outer edges is its datum to ZERO_REL of the largest finite datum or held value
      // compared there at this step (held_scale[0]), and one that is not finite is not. The library leaves
      // the interface to the trace check; here a held interface dof on the Dirichlet role is the partner's
      // trace to ZERO_REL of the largest finite trace or held value compared there at this step
      // (held_scale[1]), a scale of its own. An interface end on a held edge, which on that role may carry
      // either, enters neither scale and is compared with each at that one's scale, its own two values with it.
      held_scale[0] = held_scale[1] = 0;
      for (const auto &[i, g] : boundary_values)
      {
        const Point<2> &p = support[i];
        const bool on_trace = dirichlet && std::abs(p[AX] - in.position) <= tol;
        if (on_held(p) != on_trace)   // one datum here
          for (const double v : {g, on_trace ? partner.value(p) : outer.value(p)})
            if (std::isfinite(v))
              held_scale[on_trace] = std::max(held_scale[on_trace], std::abs(v));
      }
      for (unsigned int i = 0; i < n; ++i)
      {
        const Point<2> &p = support[i];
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
        const double trace = on_if ? partner.value(p) : 0.0;
        const double held_value = edge_held ? outer.value(p) : 0.0;
        // the digits the held value and the data it is compared with here are printed with (0: none compared)
        const int d = !held(i)                         ? 0
                      : edge_held && on_if && dirichlet ? digits_apart(boundary_values.at(i), {trace, held_value})
                      : edge_held                      ? digits_apart(boundary_values.at(i), {held_value})
                      : on_if && dirichlet             ? digits_apart(boundary_values.at(i), {trace})
                                                       : 0;
        if (inside && held(i))
          fail("OUTER BOUNDARY: at " + at + " " + left(i, d) + " and lies inside the box; hole 4 holds boundary dofs "
               "only and leaves every dof inside the box free");
        if (!on_if && on != 0 && (edge_held ? !held_at(i, held_value, false) : held(i)))
          fail("OUTER BOUNDARY: at " + at + " " + left(i, d) + " and lies on the outer edge " + edges + "; hole 4 " +
               (edge_held ? "holds it at outer.value(p), " + num(held_value, d) + " at the new time t = " + num(t_new)
                          : std::string("leaves it free, the outer data stating it natural")));
        if (on_if && !at_end && (dirichlet ? !held_at(i, trace, true) : held(i)))
          fail("OUTER BOUNDARY: at " + at + ", on the " + in.side + " role " + left(i, d) + " and lies on the interface "
               "between its ends; hole 4 " +
               (dirichlet ? "holds it at partner.value(p), the partner's trace at the new time (" + num(trace, d) + ")"
                          : std::string("leaves it free, the partner's flux being a load")));
        if (at_end &&
            !(edge_held ? held_at(i, held_value, false) || (dirichlet && held_at(i, trace, true))
                        : dirichlet ? held_at(i, trace, true) : !held(i)))
          fail("OUTER BOUNDARY: at " + at + ", on the " + in.side + " role " + left(i, d) + " and is an end of the "
               "interface, on the outer edge " + edges + "; hole 4 " +
               (edge_held ? "holds it at " + (dirichlet ? "partner.value(p) (" + num(trace, d) + ") or " : std::string()) +
                              "outer.value(p) (" + num(held_value, d) + ")"
                          : (dirichlet ? "holds it at partner.value(p) (" + num(trace, d) + ")"
                                       : std::string("leaves it free")) + ", as every interface dof"));
      }
      if (std::abs(system_matrix.frobenius_norm() - matrix_size) > ZERO_REL * matrix_size)
        fail("MATRIX: at " + at + " hole 4 changed system_matrix (the root of the sum of its squared entries went "
             "from " + num(matrix_size) + " to " + num(system_matrix.frobenius_norm()) + "); hole 4 leaves it as hole 3 "
             "left it and holds dofs in boundary_values alone");

      // served: the step's system hole 5 answers for, as holes 3 and 4 left it
      const Vector<double> rhs_before_solve(system_rhs);

      // HOLE 5 OF 5 -- THE STEP'S SOLVE.
      // Uses: system_matrix and system_rhs as holes 3 and 4 left them,
      // boundary_values, sparsity and n.
      // Leaves: `solution` (length n, holding the last step's field on entry)
      // equal to boundary_values on every held dof and satisfying
      // system_matrix solution = system_rhs, to round-off, on every other row.
      // system_matrix and volume_rhs leave this hole as they came in: the flux
      // recovery after it reads both (r = system_matrix u - volume_rhs).
      // system_rhs is not read after it: the lines after it judge solution
      // against rhs_before_solve, the copy taken above.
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
      // ── HOLE 5 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
      //    above asks for, in place of these two lines. ──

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
          fail("SOLVE: at " + at + " a held row of system_matrix has no off-diagonal entries left: the boundary values "
               "went into system_matrix itself. Apply them to a copy: a SparseMatrix<double> built on `sparsity` (or "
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
        fail("SOLVE: at " + at + " every dof is held: boundary_values holds all " + std::to_string(n) + " of them, " +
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
        fail("SOLVE: at " + at + " `solution` misses boundary_values by " + num(kept) + " and leaves system_matrix u - system_rhs at " +
             num(r_free) + " on the free dofs, system_rhs as holes 3 and 4 left it: backward error " + num(eta) +
             " on the free rows and " + num(eta_h) + " on the held dofs (2-norm), above the declared solver_tol " +
             num(in.solver_tol) + ", or not finite: it does not solve this system");
      // A DIRECT SOLVE IMPOSES THE HELD VALUES (served): a held value is set outright, condensed out and distributed,
      // or read off its own row emptied to the diagonal (d u_i = d g_i, one division), so a direct solve that imposes
      // it leaves |u_i - g_i| within the unit round-off of g_i, whatever the factorisation of the free rows, whose
      // backward error carries that factorisation's growth and is reported, not judged. Held dofs judged at ZERO_REL.
      if (in.direct && eta_h > ZERO_REL)
        fail("SOLVE: at " + at + " `solution` misses boundary_values by " + num(kept) + " on the held dofs (backward error " +
             num(eta_h) + " there, 2-norm), above the floating-point zero " + num(ZERO_REL) + ": with a direct "
             "solve (config.json declares solver_tol 0) a held value is imposed, not solved for, and `solution` "
             "leaves hole 5 equal to boundary_values on every held dof: it does not solve this system");
      std::cout << at << ", t = " << t_new << ": max|u| = " << solution.linfty_norm() << ", residual of the solve: backward error " << num(eta) << " (2-norm) on the " << n_free
                << " free rows, " << num(eta_h) << " on the " << n - n_free << " held dofs"
                << (n_free ? "" : "; every dof is held, and nothing was solved") << std::endl;

      // served: the functional of this step's outward flux, q_i = -r_i = int q phi_i ds with
      // r = system_matrix u - volume_rhs (the step's load without the interface term): the
      // theta-averaged flux over the step. participant_dealii_transient.py turns it into the density.
      r -= volume_rhs;
      std::vector<double> q(iface.size());
      for (unsigned int j = 0; j < iface.size(); ++j)
        q[j] = -r(iface[j]);
      for (unsigned int j = 0; j < iface.size(); ++j)
        u_out[j][step] = solution(iface[j]), q_out[j][step] = q[j];
      // served: the scale of that computed residual at each interface row, (|A||u| + |volume_rhs|)_i (Higham 2002, the
      // componentwise bound for a computed residual): the wrapper tells a zero residual from a load by it
      for (unsigned int j = 0; j < iface.size(); ++j)
      {
        s_out[j][step] = std::abs(volume_rhs(iface[j]));
        for (auto it = system_matrix.begin(iface[j]); it != system_matrix.end(iface[j]); ++it)
          s_out[j][step] += std::abs(it->value()) * std::abs(solution(it->column()));
      }
      old_solution = solution;   // served: the previous step's field, kept for the next step
      write_step(solution);      // served: the field at time level step + 1 (THE TIME STEPS)
    }

    std::ofstream field_file(out_field);   // the n = 1 case writes no interface file
    std::ofstream if_file;
    if (in.coupled)
      if_file.open(out_if);
    if ((in.coupled && !if_file) || !field_file)
      fail("cannot write " + out_if + " or " + out_field);
    char buf[32];
    for (unsigned int j = 0; j < iface.size(); ++j)
    {
      std::string row;
      const Point<2> &p = support[iface[j]];
      for (const double x : {p[0], p[1]})
        std::snprintf(buf, sizeof buf, "%.17g ", x), row += buf;
      for (const auto *col : {&u_out[j], &q_out[j], &s_out[j]})
        for (const double x : *col)
          std::snprintf(buf, sizeof buf, "%.17g ", x), row += buf;
      row.back() = '\n';
      if_file << row;
    }
    char line[128];
    for (unsigned int i = 0; i < n; ++i)
    {
      std::snprintf(line, sizeof line, "%.17g %.17g %.17g\n", support[i][0], support[i][1], solution(i));
      field_file << line;
    }
    {   // served: the declared cells, each in fe's own dof order after a first line "# ..." of the unit support
        // points of that order (fe.get_unit_support_points(), fe.get_unit_face_support_points()): dealii_cells.txt,
        // per cell its rows of dealii_field.txt; dealii_interface_cells.txt, per interface face its rows of
        // dealii_interface.txt. The wrapper puts them into VTK order from those points.
      const std::string dir = out_if.substr(0, out_if.find_last_of('/') + 1);
      std::ofstream cell_file(dir + "dealii_cells.txt"), face_file;
      if (in.coupled)
        face_file.open(dir + "dealii_interface_cells.txt");
      cell_file.precision(17), face_file.precision(17);
      cell_file << '#';
      for (const Point<2> &p : fe.get_unit_support_points())
        cell_file << ' ' << p[0] << ' ' << p[1];
      face_file << '#';
      for (const Point<1> &p : fe.get_unit_face_support_points())
        face_file << ' ' << p[0];
      cell_file << '\n', face_file << '\n';
      std::vector<unsigned int> row(n);   // an interface dof's row of dealii_interface.txt
      for (unsigned int j = 0; j < iface.size(); ++j)
        row[iface[j]] = j;
      std::vector<types::global_dof_index> cd(dpc), fd(fe.n_dofs_per_face());
      for (const auto &cell : dof_handler.active_cell_iterators())
      {
        cell->get_dof_indices(cd);
        for (unsigned int i = 0; i < dpc; ++i)
          cell_file << cd[i] << (i + 1 < dpc ? ' ' : '\n');
        for (const auto &face : cell->face_iterators())
          if (face->at_boundary() && face->boundary_id() == INTERFACE_ID)
          {
            face->get_dof_indices(fd);
            for (unsigned int i = 0; i < fd.size(); ++i)
              face_file << row[fd[i]] << (i + 1 < fd.size() ? ' ' : '\n');
          }
      }
    }
    if (in.coupled)
      std::cout << "deal.II " << in.side << " side, level " << in.level << ": " << iface.size() << " interface nodes, "
                << in.n_steps << " steps, max|u(t_end)| = " << solution.linfty_norm() << std::endl;
    else
      std::cout << "deal.II, no interface (the n = 1 case), level " << in.level << ": " << in.n_steps
                << " steps, max|u(t_end)| = " << solution.linfty_norm() << std::endl;
  }
  catch (std::exception &exc)
  {
    std::cerr << "dealii_side_transient: " << exc.what() << std::endl;
    return 1;
  }
  return 0;
}
'''


ELASTIC_SCAFFOLD = r'''/* deal.II side of a coupling run by the openPASO `couple` driver: plane-strain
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
    // ── HOLE 1 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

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
    // ── HOLE 2 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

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
    // ── HOLE 3 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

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
    // ── HOLE 4 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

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
    // ── HOLE 5 OF 5 IS YOURS AND IS NOT SERVED HERE: write the code the comment
    //    above asks for, in place of these two lines. ──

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
'''
