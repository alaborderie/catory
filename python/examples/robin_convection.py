"""A wall held at 100 degC on the left loses heat to air at 20 degC.

    python3 robin_convection.py [OUTPUT.vtu]
"""

import sys

import catory

length, height, thickness = 0.2, 0.1, 0.01
k, h = 5.0, 25.0
held, ambient = 100.0, 20.0
mesh = catory.rectangle(length, height, nx=8, ny=4)
model = catory.ThermalModel(mesh, k, thickness=thickness, temperature_unit="degC")
model.temperature("xmin", held)
model.convection("xmax", h, ambient)
result = model.solve()

# Conduction and film resistances in series, per unit area.
q_out = (held - ambient) / (length / k + 1 / h)
error = max(abs(t - (held - q_out * x / k))
            for (x, _), t in zip(mesh.points, result.temperature))
print(f"temperature {min(result.temperature):.3f} .. {max(result.temperature):.3f} degC")
print(f"maximum nodal error {error:.3g} K")
print(f"convection into wall {result.convection.heat_W:.6g} W "
      f"(exact {-q_out * height * thickness:.6g} W)")
print(f"reaction {result.energy['reaction_W']:.6g} W, "
      f"imbalance {result.energy['imbalance_W']:.3g} W")
result.write_vtu(sys.argv[1] if len(sys.argv) > 1 else "robin_convection.vtu")
