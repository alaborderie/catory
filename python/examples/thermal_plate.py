"""Plate held at 100 degC on the left, heated by 2000 W/m2 on the right.

Exact solution: T = 100 + 40 x, qx = -2000 W/m2.

    python3 thermal_plate.py [OUTPUT.vtu]
"""

import sys

import catory

mesh = catory.rectangle(length=0.2, height=0.1, nx=8, ny=4)
model = catory.ThermalModel(mesh, conductivity=50.0, thickness=0.01, temperature_unit="degC")
model.temperature("xmin", 100.0)
model.flux("xmax", 2000.0)  # positive enters the body
result = model.solve()

print(f"temperature {min(result.temperature):.3f} .. {max(result.temperature):.3f} degC")
print(f"heat removed by the held edge {-sum(result.reaction):.3f} W")
result.write_vtu(sys.argv[1] if len(sys.argv) > 1 else "thermal_plate.vtu")
