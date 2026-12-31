"""End-to-end cantilever: materials, sections, a Gmsh mesh and a frame check.

A slender steel cantilever (L = 2 m, h = 0.1 m, thickness 0.05 m, tip load
1000 N) is solved with a 2D Euler-Bernoulli frame, with the section from
`sections`, and in plane stress: a Q4 mesh is read from an ASCII Gmsh v2.2
file, refined by `mesh_refine` and raised to Q8.  The Q8 tip deflection is compared with the
independent Timoshenko closed form; refinement must reduce its error.

    python3 complete_pipeline.py [OUTPUT.vtu]
"""

import math
from pathlib import Path
import sys
import tempfile

import catory

LENGTH, HEIGHT, THICKNESS = 2.0, 0.1, 0.05
LOAD = 1000.0


def require(condition, message):
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def write_q4_gmsh(path, nx, ny):
    """Write a structured Q4 cantilever to an ASCII Gmsh v2.2 file."""
    lines = [
        "$MeshFormat", "2.2 0 8", "$EndMeshFormat",
        "$PhysicalNames", "3", '2 1 "body"', '1 2 "left"', '1 3 "right"',
        "$EndPhysicalNames", "$Nodes",
    ]
    nodes = [(LENGTH * i / nx, HEIGHT * j / ny)
             for j in range(ny + 1) for i in range(nx + 1)]
    lines.append(str(len(nodes)))
    lines.extend(f"{node} {x!r} {y!r} 0.0"
                 for node, (x, y) in enumerate(nodes, 1))
    lines.append("$EndNodes")
    elements = []
    for j in range(ny):
        for i in range(nx):
            n0 = j * (nx + 1) + i
            elements.append(
                (3, 1, (n0 + 1, n0 + 2, n0 + nx + 3, n0 + nx + 2)))
    for j in range(ny):
        elements.append((1, 2, (j * (nx + 1) + 1, (j + 1) * (nx + 1) + 1)))
        elements.append((1, 3, (j * (nx + 1) + nx + 1,
                                (j + 1) * (nx + 1) + nx + 1)))
    lines.extend(["$Elements", str(len(elements))])
    lines.extend(f"{element} {kind} 2 {physical} 1 {' '.join(map(str, conn))}"
                 for element, (kind, physical, conn) in enumerate(elements, 1))
    lines.append("$EndElements")
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")


def solve_q8(q4_mesh, young, poisson):
    mesh = catory.q4_to_q8(q4_mesh)
    fixed = {(node, axis): 0.0
             for node, (x, _) in enumerate(mesh.points)
             if abs(x) < 1e-12 for axis in ("x", "y")}
    tip_node = min(
        (node for node, (x, _) in enumerate(mesh.points)
         if abs(x - LENGTH) < 1e-12),
        key=lambda node: abs(mesh.points[node][1] - HEIGHT / 2.0))
    result = catory.solve_q8(
        mesh, young_Pa=young, poisson=poisson, thickness_m=THICKNESS,
        fixed_dofs=fixed, nodal_forces={(tip_node, "y"): -LOAD})
    return mesh, result, tip_node


material = catory.STEEL_S355
E, nu = material.young_Pa, material.poisson
area_reference = THICKNESS * HEIGHT
inertia_reference = THICKNESS * HEIGHT ** 3 / 12.0
shear_reference = E / (2.0 * (1.0 + nu))
section = catory.rectangle_section(width_m=THICKNESS, height_m=HEIGHT)

# Elastic conversion is exact Fraction algebra rounded once; 1e-12 is the
# module's own consistency tolerance.
require(math.isclose(material.shear_modulus_Pa, shear_reference, rel_tol=1e-12),
        "STEEL_S355 shear modulus disagrees with E / (2 (1 + nu))")
# Rectangle section properties are exact rationals rounded once; 1e-12
# absorbs binary64 rounding of the independent closed forms.
require(math.isclose(section.area_m2, area_reference, rel_tol=1e-12),
        "rectangle section area disagrees with b h")
require(math.isclose(section.iy_m4, inertia_reference, rel_tol=1e-12),
        "rectangle section Iy disagrees with b h^3 / 12")

segments = 8
nodes = [(LENGTH * i / segments, 0.0) for i in range(segments + 1)]
members = [
    catory.FrameMember2D(i, i + 1, E, section.area_m2, section.iy_m4)
    for i in range(segments)]
frame = catory.solve_frame_2d(
    nodes, members, fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
    nodal_forces={(segments, "y"): -LOAD})
# Deflections are positive downwards, along the load.
frame_tip = -frame.displacements[segments][1]
euler = LOAD * LENGTH ** 3 / (3.0 * E * inertia_reference)
# Cubic Hermite frame elements are nodally exact for a tip load; 1e-10 is
# the frame solver's own residual contract.
frame_error = abs(frame_tip / euler - 1.0)
require(frame_error <= 1e-10, "frame tip deflection misses Euler-Bernoulli")

shear = LOAD * LENGTH / ((5.0 / 6.0) * shear_reference * area_reference)
timoshenko = euler + shear

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "cantilever.msh"
    write_q4_gmsh(path, 4, 1)
    imported = catory.read_gmsh_q4(path)

coarse_mesh = imported.mesh
left_nodes = {node for node, (x, _) in enumerate(coarse_mesh.points)
              if abs(x) < 1e-12}
right_nodes = {node for node, (x, _) in enumerate(coarse_mesh.points)
               if abs(x - LENGTH) < 1e-12}
require(set(imported.boundary_node_groups["left"]) == left_nodes,
        "Gmsh left boundary group mismatch")
require(set(imported.boundary_node_groups["right"]) == right_nodes,
        "Gmsh right boundary group mismatch")
require(tuple(imported.cell_groups["body"]) == tuple(range(len(coarse_mesh.cells))),
        "Gmsh body cell group mismatch")

coarse_q8, coarse_result, coarse_tip_node = solve_q8(coarse_mesh, E, nu)
fine_q4 = catory.refine_q4(coarse_mesh, 1)
fine_q8, fine_result, fine_tip_node = solve_q8(fine_q4, E, nu)
coarse_tip = -coarse_result.displacements[coarse_tip_node][1]
fine_tip = -fine_result.displacements[fine_tip_node][1]
coarse_error = abs(coarse_tip / timoshenko - 1.0)
fine_error = abs(fine_tip / timoshenko - 1.0)

# One refined mesh has 0.69% error against Timoshenko; 1% tolerates the
# clamped-end and point-load 2D effects that remain at this mesh size.
for name, result in (("coarse", coarse_result), ("fine", fine_result)):
    require(result.relative_residual <= 1e-10,
            f"{name} Q8 solve missed its residual contract")
# Four elements along the span give 2.9%; 5% still refuses a wrong tip.
require(coarse_error <= 5e-2, "coarse Q8 tip misses Timoshenko by more than 5%")
require(fine_error <= 1e-2, "fine Q8 tip misses Timoshenko by more than 1%")
require(fine_error < coarse_error,
        "refinement did not reduce the Q8 tip-deflection error")

print(f"STEEL_S355, rectangle {THICKNESS} x {HEIGHT} m, "
      f"L = {LENGTH} m, P = {LOAD} N")
print(f"Frame2d tip deflection: {frame_tip:.6e} m "
      f"(Euler-Bernoulli {euler:.6e} m, rel error {frame_error:.3e})")
print(f"Q8 coarse mesh ({len(coarse_mesh.cells)} Q4 cells, "
      f"{len(coarse_q8.points)} Q8 nodes): tip {coarse_tip:.6e} m, "
      f"rel error vs Timoshenko {coarse_error:.3e}")
print(f"Q8 refined mesh ({len(fine_q4.cells)} Q4 cells, "
      f"{len(fine_q8.points)} Q8 nodes): tip {fine_tip:.6e} m, "
      f"rel error vs Timoshenko {fine_error:.3e}")
print(f"Q8 convergence: error reduced by {coarse_error / fine_error:.2f}x; "
      f"all checks passed")

if len(sys.argv) > 1:
    fine_result.write_vtu(fine_q8, sys.argv[1])
