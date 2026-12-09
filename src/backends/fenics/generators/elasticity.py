"""Linear elasticity generators for FEniCSx/dolfinx.

Variants: 2d, 3d, plate_hole, thick_beam
"""


KNOWLEDGE = {
    # ─────────────────────────────────────────────────────────────────
    # _SERVING_STATUS (added 2026-08-03)
    # This dict is SHADOWED and is NOT what an agent receives.
    # fenics/backend.py:get_knowledge() returns
    # src/tools/deep_knowledge.py::_FENICS_KNOWLEDGE['linear_elasticity'] for this
    # physics and never falls through to here. Editing the pitfalls
    # below changes nothing an agent can see. The claims here were NOT
    # re-verified in the 2026-08-03 execution pass for exactly that
    # reason — treat them as unverified history, and make corrections
    # in deep_knowledge.py instead.
    # ─────────────────────────────────────────────────────────────────
    "description": "Linear elasticity with Lame parameters, solved with FEniCSx/dolfinx",
    "weak_form": "inner(sigma(u), epsilon(v)) * dx = dot(f, v) * dx",
    "function_space": "Vector Lagrange order 1, shape=(gdim,)",
    "solver": {"ksp_type": "cg", "pc_type": "gamg"},
    "pitfalls": [
        "[Syntax] Vector function space for elasticity in dolfinx "
        "is created with ('Lagrange', 1, (gdim,)) — the trailing "
        "shape tuple marks it as a vector-valued FE. Passing a "
        "plain ('Lagrange', 1) gives a SCALAR space and the "
        "weak form inner(sigma(u), epsilon(v)) fails at form "
        "construction time when ufl.sym(ufl.grad(u)) is called "
        "on the scalar trial function. Signal: ufl.sym raises "
        "ValueError 'Symmetric part of tensor with rank != 2 is "
        "undefined.' inside the form definition, before "
        "dolfinx.fem.form / assemble is reached. "
        "(Verified empirically: current dolfinx prints no "
        "'Invalid ranks' or 'expected rank 1 trial "
        "function'.)",
        "[Syntax] Dirichlet BC value for a vector-valued elasticity "
        "space must be np.array([0.0]*gdim, dtype=default_scalar_type) "
        "— not scalar 0. Signal: 'Rank mismatch between Constant "
        "and function space in DirichletBC', a RuntimeError from "
        "dolfinx, on every scalar form of the value — plain 0.0, "
        "default_scalar_type(0.0), np.array(0.0) and "
        "fem.Constant(msh, default_scalar_type(0.0)) all give it. "
        "A one-element array on a 2-component space is a different "
        "complaint: 'Creating a DirichletBC using a Constant is not "
        "supported when the Constant size is not equal to the block "
        "size'. An integer 0 does not reach either check and raises "
        "NotImplementedError instead. There is no ValueError 'could not broadcast input array from shape () into shape (gdim,)': numpy is never reached, "
        "no ValueError is raised at any of these calls, and numpy "
        "holds that text only as the format string 'could not "
        "broadcast %s from shape %S into shape %S' with the words "
        "'input array' substituted in. (Re-measured by execution on "
        "dolfinx 0.10.0 / numpy 1.26.4.)",
        "[Physics] Plane strain vs plane stress: adjust the Lame "
        "lambda accordingly. Plane stress uses lambda_star = "
        "2*lambda*mu/(lambda+2*mu); using plane strain lambda for "
        "a thin plate gives a stiffness ~30% too high (Poisson "
        "contraction is suppressed). Signal: the dolfinx "
        "VectorFunctionSpace tip deflection of the plane_strain "
        "Function differs from the analytic plane_stress reference "
        "by a factor (1-nu) at nu=0.3.",
        "[API] XDMFFile requires the Function degree to match "
        "the underlying mesh degree. A P2 Function on a P1 mesh "
        "(the common case) cannot be written directly — interpolate "
        "to a matching-degree space, or use VTKFile / VTXWriter. "
        "Signal: XDMFFile.write_function raises RuntimeError "
        "'Degree of output Function must be same as mesh degree. "
        "Maybe the Function needs to be interpolated?'. "
        "(Verified empirically: there is no 'XDMF mesh "
        "must be P1' in current dolfinx.)",
        "[Integration] For imported CAD geometry (IGES/STEP): use "
        "gmsh.model.getEntities() and getBoundingBox() to identify "
        "surface tags for physical group assignment. There is no "
        "automatic surface-to-BC mapping. Signal: dolfinx.io.gmsh "
        "(the module is `gmsh` on dolfinx 0.10, `gmshio` up to 0.9) "
        "reads the mesh but mesh.topology.dim returns 3 with no "
        "tagged facets; subsequent locate_dofs_topological on a "
        "facet tag returns an empty array.",
        "[Numerical] Coordinate-dependent surface tractions (e.g., "
        "torsion loads) require computing the scaling factor from "
        "a surface integral: q = M / integral(|r| ds) where r is "
        "the position relative to the axis. Naively applying q = "
        "M/A (uniform) gives a uniform shear that violates "
        "moment-vs-arm balance. Signal: a dolfinx ds-integrated "
        "reaction moment of the resulting Function differs from "
        "applied M by 20-40% on a thick beam with torsion BC.",
        "[Syntax] Mesh element order (gmsh Tet10) and FE "
        "polynomial degree (P2) are independent. A P2 space on a "
        "Tet10 mesh gives true isoparametric elements; a P1 space "
        "on Tet10 uses curved geometry but linear interpolation. "
        "Mismatched expectations are a common subtle bug. Signal: "
        "the assembled L2 error (dolfinx.fem.assemble_scalar"
        "(dolfinx.fem.form(ufl.inner(u_h-u_exact, u_h-u_exact)"
        "*ufl.dx))) against a manufactured solution shows slope "
        "1 across mesh refinements where slope 2 is expected, "
        "because dolfinx.fem.functionspace was called with "
        "('Lagrange', 1) while the user thought ('Lagrange', 2) "
        "was active. (Note: dolfin's ufl.errornorm "
        "helper does not exist in dolfinx — assemble the inner-"
        "product form manually as shown.)",
        "[Numerical] Near-incompressible (nu > 0.49) requires a "
        "mixed-formulation (Taylor-Hood or three-field) to avoid "
        "volumetric locking. Pure displacement P1 or P2 at "
        "nu=0.4999 has displacement underestimated by orders of "
        "magnitude. Signal: the dolfinx VectorFunctionSpace tip "
        "deflection at nu=0.4999 is 1e-3 of the true value; "
        "switching to a Taylor_Hood mixed_P2_P1 MixedElement "
        "recovers the analytic deflection to within 1%.",
        "[API] dolfinx.fem.FunctionSpace rejects element family "
        "names other than the registered basix families. Passing "
        "an arbitrary string like 'P1' or 'CG' that was valid in "
        "old DOLFIN raises ValueError. Signal: "
        "dolfinx.fem.functionspace((mesh, ('CG', 1))) raises "
        "ValueError 'Unknown element family CG' — the basix-era "
        "name is 'Lagrange', not 'CG' or 'P1'.",
    ],
    "materials": {
        "E": {"range": [1.0, 1e12], "unit": "Pa"},
        "nu": {"range": [0.0, 0.499], "unit": "dimensionless"},
    },
}

VARIANTS = ["2d", "3d", "plate_hole", "thick_beam"]


from ..._placeholders import as_float, setting, value as _v


def generate(variant: str, params: dict) -> str:
    """Dispatch to the appropriate elasticity variant."""
    generators = {
        "2d": _elasticity_2d,
        "3d": _elasticity_3d,
        "plate_hole": _elasticity_plate_hole,
        "thick_beam": _elasticity_thick_beam,
    }
    gen = generators.get(variant)
    if not gen:
        raise ValueError(f"Unknown elasticity variant: {variant!r}. Available: {list(generators)}")
    return gen(params)


def _elasticity_2d(params: dict) -> str:
    """FORMAT TEMPLATE: generates a runnable FEniCSx script.

    All parameter defaults are placeholders. The user/agent must set values
    appropriate to the specific problem being solved.
    """
    E = _v(params, "E")
    nu = _v(params, "nu")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the rectangle [0,lx] x [0,ly]
    u_left_x, u_left_y = _v(params, "u_left_x"), _v(params, "u_left_y")   # the support: the left edge's displacement
    nx, ny = _v(params, "nx"), _v(params, "ny")
    degree = _v(params, "degree")
    fx, fy = _v(params, "fx"), _v(params, "fy")          # the body force
    return f'''\
"""Linear elasticity — 2D (plane stress) — FEniCSx/dolfinx"""
from mpi4py import MPI
from dolfinx import mesh, fem, io, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import ufl
import numpy as np

# Domain dimensions — set for your problem
Lx, Ly = {lx}, {ly}
domain = mesh.create_rectangle(
    MPI.COMM_WORLD, [[0, 0], [Lx, Ly]], [{nx}, {ny}], mesh.CellType.triangle
)
V = fem.functionspace(domain, ("Lagrange", {degree}, (2,)))  # vector

# Material
E_val = {E}
nu_val = {nu}
mu = E_val / (2 * (1 + nu_val))
lmbda = E_val * nu_val / ((1 + nu_val) * (1 - 2 * nu_val))

def epsilon(u):
    return ufl.sym(ufl.grad(u))

def sigma(u):
    return lmbda * ufl.nabla_div(u) * ufl.Identity(len(u)) + 2 * mu * epsilon(u)

# The support: the left edge (x = 0), its displacement given
def left_boundary(x):
    return np.isclose(x[0], 0.0)

tdim = domain.topology.dim
fdim = tdim - 1
left_facets = mesh.locate_entities_boundary(domain, fdim, left_boundary)
dofs = fem.locate_dofs_topological(V, fdim, left_facets)
bc = fem.dirichletbc(np.array([{u_left_x}, {u_left_y}], dtype=default_scalar_type), dofs, V)

# Traction on right edge (x=Lx)
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)

# Body force — set direction and magnitude for your problem
f = fem.Constant(domain, default_scalar_type(({fx}, {fy})))

a = ufl.inner(sigma(u), epsilon(v)) * ufl.dx
L = ufl.dot(f, v) * ufl.dx

problem = LinearProblem(a, L, bcs=[bc], petsc_options_prefix="solve", petsc_options={{"ksp_type": "cg", "pc_type": "gamg"}})
uh = problem.solve()
uh.name = "displacement"

from dolfinx.io import XDMFFile
with XDMFFile(domain.comm, "result.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)

u_array = uh.x.array.reshape(-1, 2)
print(f"Elasticity solved: max |u_y| = {{np.abs(u_array[:, 1]).max():.6e}}")
print(f"DOFs: {{V.dofmap.index_map.size_global * 2}}")
'''


def _elasticity_3d(params: dict) -> str:
    """FORMAT TEMPLATE: generates a runnable FEniCSx script.

    All parameter defaults are placeholders. The user/agent must set values
    appropriate to the specific problem being solved.
    """
    E = _v(params, "E")
    nu = _v(params, "nu")
    lx, ly, lz = _v(params, "lx"), _v(params, "ly"), _v(params, "lz")   # the box [0,lx] x [0,ly] x [0,lz]
    u_left_x, u_left_y, u_left_z = _v(params, "u_left_x"), _v(params, "u_left_y"), _v(params, "u_left_z")   # the support: the left face's displacement
    nx, ny, nz = _v(params, "nx"), _v(params, "ny"), _v(params, "nz")
    degree = _v(params, "degree")
    fx, fy, fz = _v(params, "fx"), _v(params, "fy"), _v(params, "fz")   # the body force
    return f'''\
"""Linear elasticity — 3D — FEniCSx/dolfinx"""
from mpi4py import MPI
from dolfinx import mesh, fem, io, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import ufl
import numpy as np

Lx, Ly, Lz = {lx}, {ly}, {lz}
domain = mesh.create_box(
    MPI.COMM_WORLD, [[0, 0, 0], [Lx, Ly, Lz]], [{nx}, {ny}, {nz}], mesh.CellType.tetrahedron
)
V = fem.functionspace(domain, ("Lagrange", {degree}, (3,)))

E_val = {E}
nu_val = {nu}
mu = E_val / (2 * (1 + nu_val))
lmbda = E_val * nu_val / ((1 + nu_val) * (1 - 2 * nu_val))

def epsilon(u):
    return ufl.sym(ufl.grad(u))

def sigma(u):
    return lmbda * ufl.nabla_div(u) * ufl.Identity(3) + 2 * mu * epsilon(u)

def left_boundary(x):
    return np.isclose(x[0], 0.0)

tdim = domain.topology.dim
fdim = tdim - 1
left_facets = mesh.locate_entities_boundary(domain, fdim, left_boundary)
dofs = fem.locate_dofs_topological(V, fdim, left_facets)
bc = fem.dirichletbc(np.array([{u_left_x}, {u_left_y}, {u_left_z}], dtype=default_scalar_type), dofs, V)

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
f = fem.Constant(domain, default_scalar_type(({fx}, {fy}, {fz})))

a = ufl.inner(sigma(u), epsilon(v)) * ufl.dx
L = ufl.dot(f, v) * ufl.dx

problem = LinearProblem(a, L, bcs=[bc], petsc_options_prefix="solve", petsc_options={{"ksp_type": "cg", "pc_type": "gamg"}})
uh = problem.solve()
uh.name = "displacement"

from dolfinx.io import XDMFFile
with XDMFFile(domain.comm, "result.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)

u_array = uh.x.array.reshape(-1, 3)
print(f"Elasticity 3D solved: max |u_z| = {{np.abs(u_array[:, 2]).max():.6e}}")
print(f"DOFs: {{V.dofmap.index_map.size_global * 3}}")
'''


def _elasticity_plate_hole(params: dict) -> str:
    """FORMAT TEMPLATE: generates a runnable FEniCSx script. Requires Gmsh.

    All parameter defaults are placeholders. The user/agent must set values
    appropriate to the specific problem being solved.
    """
    E = _v(params, "E")
    nu = _v(params, "nu")
    mesh_size = _v(params, "mesh_size")
    min_mesh_factor = _v(params, "min_mesh_factor")      # smallest element size / mesh_size
    radius = _v(params, "radius")
    # the plate [x0, x0 + width] x [y0, y0 + height] around the hole at the origin
    x0, y0, width, height = _v(params, "x0"), _v(params, "y0"), _v(params, "width"), _v(params, "height")
    u_left_x, u_left_y = _v(params, "u_left_x"), _v(params, "u_left_y")   # the support: the left edge's displacement
    degree = _v(params, "degree")
    tx, ty = _v(params, "tx"), _v(params, "ty")          # the traction on the right edge
    return f'''\
"""Linear elasticity: plate with circular hole — FEniCSx + Gmsh
Tension loading on left/right edges.
"""
from mpi4py import MPI
from dolfinx import mesh, fem, io, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import ufl
import numpy as np

# Generate plate with hole using Gmsh
import gmsh
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.model.add("plate-hole")
rect = gmsh.model.occ.addRectangle({x0}, {y0}, 0, {width}, {height})
hole = gmsh.model.occ.addDisk(0, 0, 0, {radius}, {radius})
gmsh.model.occ.cut([(2, rect)], [(2, hole)])
gmsh.model.occ.synchronize()
surfaces = gmsh.model.getEntities(2)
gmsh.model.addPhysicalGroup(2, [s[1] for s in surfaces], tag=1)
curves = gmsh.model.getEntities(1)
for i, c in enumerate(curves):
    gmsh.model.addPhysicalGroup(1, [c[1]], tag=i+1)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", {mesh_size})
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", {mesh_size} * {min_mesh_factor})
gmsh.model.mesh.generate(2)
gmsh.write("plate_hole.msh")
gmsh.finalize()

from dolfinx.io.gmsh import read_from_msh
mesh_data = read_from_msh("plate_hole.msh", MPI.COMM_WORLD, gdim=2)
domain = mesh_data.mesh
gdim = domain.geometry.dim
V = fem.functionspace(domain, ("Lagrange", {degree}, (gdim,)))

# Material
E_val, nu_val = {E}, {nu}
mu = E_val / (2 * (1 + nu_val))
lmbda = E_val * nu_val / ((1 + nu_val) * (1 - 2 * nu_val))

def epsilon(u):
    return ufl.sym(ufl.grad(u))
def sigma(u):
    return lmbda * ufl.nabla_div(u) * ufl.Identity(gdim) + 2 * mu * epsilon(u)

# BCs: the support on the left edge (its displacement given), tension on right
tdim = domain.topology.dim
fdim = tdim - 1
domain.topology.create_connectivity(fdim, tdim)

def left(x):
    return np.isclose(x[0], {as_float(x0)})
def right(x):
    return np.isclose(x[0], {as_float(x0 + width)})

left_facets = mesh.locate_entities_boundary(domain, fdim, left)
left_dofs = fem.locate_dofs_topological(V, fdim, left_facets)
bc = fem.dirichletbc(np.array([{u_left_x}, {u_left_y}], dtype=default_scalar_type), left_dofs, V)

# Traction on right edge
right_facets = mesh.locate_entities_boundary(domain, fdim, right)
right_mt = mesh.meshtags(domain, fdim, right_facets, np.full(len(right_facets), 1, dtype=np.int32))
ds = ufl.Measure("ds", domain=domain, subdomain_data=right_mt)
traction = fem.Constant(domain, default_scalar_type(({tx}, {ty})))

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
a = ufl.inner(sigma(u), epsilon(v)) * ufl.dx
L = ufl.dot(traction, v) * ds(1)

problem = LinearProblem(a, L, bcs=[bc],
    petsc_options_prefix="elast", petsc_options={{"ksp_type": "cg", "pc_type": "gamg"}})
uh = problem.solve()
uh.name = "displacement"

from dolfinx.io import XDMFFile
with XDMFFile(domain.comm, "result.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)

u_arr = uh.x.array.reshape(-1, gdim)
print(f"Plate with hole: max |u| = {{np.linalg.norm(u_arr, axis=1).max():.6e}}")
print(f"DOFs: {{V.dofmap.index_map.size_global * gdim}}")
'''


def _elasticity_thick_beam(params: dict) -> str:
    """FORMAT TEMPLATE: generates a runnable FEniCSx script.

    All parameter defaults are placeholders. The user/agent must set values
    appropriate to the specific problem being solved.
    """
    E = _v(params, "E")
    nu = _v(params, "nu")
    lx = _v(params, "lx")
    ly = _v(params, "ly")
    u_left_x, u_left_y = _v(params, "u_left_x"), _v(params, "u_left_y")   # the support: the left edge's displacement
    nx = _v(params, "nx")
    ny = _v(params, "ny")
    degree = _v(params, "degree")
    fx, fy = _v(params, "fx"), _v(params, "fy")          # the body force
    return f'''\
"""Linear elasticity on {lx}x{ly} domain — FEniCSx/dolfinx"""
from mpi4py import MPI
from dolfinx import mesh, fem, io, default_scalar_type
from dolfinx.fem.petsc import LinearProblem
import ufl
import numpy as np

Lx, Ly = {lx}, {ly}
domain = mesh.create_rectangle(
    MPI.COMM_WORLD, [[0, 0], [Lx, Ly]], [{nx}, {ny}], mesh.CellType.triangle
)
V = fem.functionspace(domain, ("Lagrange", {degree}, (2,)))

E_val = {E}
nu_val = {nu}
mu = E_val / (2 * (1 + nu_val))
lmbda = E_val * nu_val / ((1 + nu_val) * (1 - 2 * nu_val))

def epsilon(u):
    return ufl.sym(ufl.grad(u))

def sigma(u):
    return lmbda * ufl.nabla_div(u) * ufl.Identity(len(u)) + 2 * mu * epsilon(u)

def left_boundary(x):
    return np.isclose(x[0], 0.0)

tdim = domain.topology.dim
fdim = tdim - 1
left_facets = mesh.locate_entities_boundary(domain, fdim, left_boundary)
dofs = fem.locate_dofs_topological(V, fdim, left_facets)
bc = fem.dirichletbc(np.array([{u_left_x}, {u_left_y}], dtype=default_scalar_type), dofs, V)

u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
f = fem.Constant(domain, default_scalar_type(({fx}, {fy})))

a = ufl.inner(sigma(u), epsilon(v)) * ufl.dx
L = ufl.dot(f, v) * ufl.dx

problem = LinearProblem(a, L, bcs=[bc], petsc_options_prefix="solve",
    petsc_options={{"ksp_type": "cg", "pc_type": "gamg"}})
uh = problem.solve()
uh.name = "displacement"

from dolfinx.io import XDMFFile
with XDMFFile(domain.comm, "result.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(uh)

u_array = uh.x.array.reshape(-1, 2)
print(f"Elasticity solved: max |u_y| = {{np.abs(u_array[:, 1]).max():.6e}}")
print(f"DOFs: {{V.dofmap.index_map.size_global * 2}}")
'''
