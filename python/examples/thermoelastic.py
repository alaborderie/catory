"""Steady conduction then plane-stress T3 thermoelasticity on the same mesh.

A plate is held at 70 degC on xmin (no flux elsewhere, so T is uniform), with
its x displacement prevented on xmin and xmax and one node held in y.  With
reference 20 degC = 293.15 K, the exact plane-stress solution is
u = (0, (1 + nu) alpha DeltaT y) and sigma_xx = -E alpha DeltaT, sigma_yy = 0.

    python3 thermoelastic.py [OUTPUT.vtu]
"""

import sys

import catory

length, height, thickness = 0.4, 0.2, 0.01
young, poisson = 210e9, 0.3
alpha = 12e-6
reference_k, delta = 293.15, 50.0

mesh = catory.rectangle(length=length, height=height, nx=16, ny=8)

thermal_model = catory.ThermalModel(
    mesh, conductivity=50.0, thickness=thickness, temperature_unit="degC")
thermal_model.temperature("xmin", 70.0)  # 20 degC + 50 K
thermal = thermal_model.solve()

plane = catory.PlaneModel(mesh, young=young, poisson=poisson, thickness=thickness)
plane.fix("xmin", ux=0.0)
plane.fix("xmax", ux=0.0)
origin_node = next(n for n, (x, y) in enumerate(mesh.points)
                   if abs(x) < 1e-12 and abs(y) < 1e-12)
plane.fix(origin_node, uy=0.0)
plane.thermal_expansion(thermal, alpha=alpha, reference=reference_k, unit="K")
result = plane.solve()

top = max(y for _, y in mesh.points)
lateral = max(u[1] for (x, y), u in zip(mesh.points, result.displacement)
              if abs(y - top) < 1e-12)
exact_lateral = (1.0 + poisson) * alpha * delta * height
mean_sxx = sum(s[0] for s in result.stress) / len(result.stress)
exact_sxx = -young * alpha * delta

print(f"temperature {min(thermal.temperature):.3f} .. "
      f"{max(thermal.temperature):.3f} {thermal.temperature_unit}")
print(f"lateral expansion {lateral:.9e} m (exact {exact_lateral:.9e} m)")
print(f"mean sigma_xx {mean_sxx:.9e} Pa (exact {exact_sxx:.9e} Pa)")
result.write_vtu(sys.argv[1] if len(sys.argv) > 1 else "thermoelastic.vtu")
