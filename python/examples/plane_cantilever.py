"""Steel cantilever in plane stress, loaded by a shear traction at its free end.

    python3 plane_cantilever.py [OUTPUT.vtu]
"""

import sys

import catory

mesh = catory.rectangle(length=1.0, height=0.1, nx=80, ny=8)
model = catory.PlaneModel(mesh, young=210e9, poisson=0.3, thickness=0.01)
model.clamp("xmin")
model.traction("xmax", ty=-1e6)  # Pa: 1 kN over 0.1 m x 0.01 m
result = model.solve()

tip = min(u[1] for u in result.displacement)
# Slender beam estimate P L^3 / (3 E I). T3 elements are stiff in bending, so the
# mesh result stays below it; refine to approach it.
beam = -1000.0 * 1.0**3 / (3 * 210e9 * 0.01 * 0.1**3 / 12)
print(f"tip deflection {tip:.4e} m (beam theory {beam:.4e} m)")
print(f"max von Mises {max(result.von_mises):.3e} Pa")
result.write_vtu(sys.argv[1] if len(sys.argv) > 1 else "plane_cantilever.vtu")
