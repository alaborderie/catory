"""Steel bar 1 m x 0.1 m x 0.1 m in uniaxial tension, exact solution u_x = sigma L / E.

    python3 solid_tension.py [OUTPUT.vtu]
"""

import sys

import catory

mesh = catory.box(length=1.0, width=0.1, height=0.1, nx=10, ny=2, nz=2)
model = catory.SolidModel(mesh, young=210e9, poisson=0.3)
# Symmetry planes: each face only blocks its own normal displacement.
model.fix("xmin", ux=0.0)
model.fix("ymin", uy=0.0)
model.fix("zmin", uz=0.0)
model.traction("xmax", tx=100e6)
result = model.solve()

print(f"elongation {max(u[0] for u in result.displacement):.6e} m "
      f"(exact {100e6 * 1.0 / 210e9:.6e} m)")
print(f"von Mises {min(result.von_mises):.4e} .. {max(result.von_mises):.4e} Pa")
result.write_vtu(sys.argv[1] if len(sys.argv) > 1 else "solid_tension.vtu")
