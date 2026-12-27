"""Two-material plate imported from a Gmsh .msh fixture.

The plate is 2 m long and 1 m high, made of two 1 m layers along x (stiff:
E = 200 GPa, soft: E = 100 GPa, nu = 0 for both, thickness 1 m). The left edge
is fixed in x, one node is held in y and a uniform traction of 100 MPa pulls
the right edge.  In this plane-stress uniaxial case the exact displacement is
piecewise linear, u_x = sigma x / E in each layer, with the same stress sigma
across the interface.

    python3 gmsh_plate.py [OUTPUT.vtu]
"""

import sys
from pathlib import Path

import catory

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "data" / "series_2d_v41.msh"
STRESS = 100e6
E_STIFF, E_SOFT = 200e9, 100e9

mesh, groups = catory.read_gmsh(FIXTURE)
stiff = catory.Material(young=E_STIFF, poisson=0.0)
soft = catory.Material(young=E_SOFT, poisson=0.0)
model = catory.PlaneModel(mesh, young=E_STIFF, poisson=0.0, thickness=1.0)
model.assign_material(groups["stiff"], stiff)
model.assign_material(groups["soft"], soft)
model.fix("left", ux=0.0)
model.fix(0, uy=0.0)
model.traction("right", tx=STRESS)
result = model.solve()

right = max(x for x, _ in mesh.points)
tip = max(u[0] for u in result.displacement)
exact = STRESS * (1.0 / E_STIFF + (right - 1.0) / E_SOFT)
interface = max(u[0] for (x, _), u in zip(mesh.points, result.displacement)
                if abs(x - 1.0) <= 1e-12)
print(f"interface u_x {interface:.9e} m (exact {STRESS / E_STIFF:.9e} m)")
print(f"tip u_x {tip:.9e} m (exact {exact:.9e} m)")
print(f"mean sigma_xx {sum(s[0] for s in result.stress) / len(result.stress):.9e} Pa "
      f"(exact {STRESS:.9e} Pa)")
result.write_vtu(sys.argv[1] if len(sys.argv) > 1 else "gmsh_plate.vtu")
