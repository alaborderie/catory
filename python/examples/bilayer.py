"""Coupled two-layer thermoelastic plate with reusable materials and cell groups.

The plate is 0.4 m long and 0.2 m high, with two 0.1 m horizontal layers
(bottom: k = 10, E = 210 GPa, nu = 0.30, alpha = 12e-6; top: k = 30,
E = 70 GPa, nu = 0.33, alpha = 24e-6), thickness 0.01 m.  Temperatures are
100 degC at the bottom and 20 degC at the top, reference 20 degC, with an
upward flux of 6000 W/m2.  The analytic end tractions are applied edge by edge
with each layer's own stress values, and the three rigid motions are removed
by ux = uy = 0 at (0, 0) and uy = uy_exact at (L, 0).

The same scenario function is called again with substituted materials (the two
Material objects swapped), without rewriting the mesh, groups, supports or
loading.

    python3 bilayer.py [OUTPUT.vtu]
"""

import math
import sys

import catory

LENGTH, HEIGHT, LAYER_HEIGHT, THICKNESS = 0.4, 0.2, 0.1, 0.01
T_BOTTOM, T_TOP, REFERENCE, FLUX = 100.0, 20.0, 20.0, 6000.0


def exact_reference(materials):
    """Pure arithmetic reference for the two equal layers (no solver code)."""
    r0 = LAYER_HEIGHT / materials[0].conductivity
    r1 = LAYER_HEIGHT / materials[1].conductivity
    flux_y = (T_BOTTOM - T_TOP) / (r0 + r1)
    t_mid = T_BOTTOM - flux_y * r0
    bounds = (0.0, LAYER_HEIGHT, HEIGHT)
    temps = (T_BOTTOM, t_mid, T_TOP)
    layers, m0, m1, m2, n0, n1 = [], 0.0, 0.0, 0.0, 0.0, 0.0
    for i, material in enumerate(materials):
        y0, y1 = bounds[i], bounds[i + 1]
        slope = (temps[i + 1] - temps[i]) / LAYER_HEIGHT
        c0 = (temps[i] - REFERENCE) - slope * y0
        i1 = (y1 * y1 - y0 * y0) / 2.0
        i2 = (y1 ** 3 - y0 ** 3) / 3.0
        m0 += material.young * (y1 - y0)
        m1 += material.young * i1
        m2 += material.young * i2
        n0 += material.young * material.alpha * (c0 * (y1 - y0) + slope * i1)
        n1 += material.young * material.alpha * (c0 * i1 + slope * i2)
        layers.append({"y0": y0, "y1": y1, "slope": slope, "c0": c0})
    det = m0 * m2 - m1 * m1
    a = (n0 * m2 - n1 * m1) / det
    b = (m0 * n1 - m1 * n0) / det
    for layer, material in zip(layers, materials):
        y0, y1 = layer["y0"], layer["y1"]

        def sigma(y, material=material, layer=layer):
            thermal = material.alpha * (layer["c0"] + layer["slope"] * y)
            return material.young * ((a + b * y) - thermal)

        layer["sigma_y0"] = sigma(y0)
        layer["sigma_y1"] = sigma(y1)
    return {"flux_y": flux_y, "t_mid": t_mid, "strain_a": a,
            "strain_b": b, "layers": layers,
            "uy_at_L0": -0.5 * b * LENGTH * LENGTH}


def node_at(mesh, x, y):
    matches = [n for n, (px, py) in enumerate(mesh.points)
               if abs(px - x) <= 1e-12 and abs(py - y) <= 1e-12]
    if len(matches) != 1:
        raise RuntimeError(f"expected one node at {(x, y)}, found {matches}")
    return matches[0]


def end_loads(mesh, reference):
    """Edge-by-edge consistent nodal forces of the analytical end tractions."""
    forces = {}
    for side, sign in (("xmin", -1.0), ("xmax", 1.0)):
        for facet in mesh.group(side):
            a, b = sorted(facet, key=lambda node: mesh.points[node][1])
            ya, yb = mesh.points[a][1], mesh.points[b][1]
            mid = 0.5 * (ya + yb)
            index = 0 if mid < LAYER_HEIGHT else 1
            layer = reference["layers"][index]
            l = layer["sigma_y0"] + (
                (layer["sigma_y1"] - layer["sigma_y0"])
                * (ya - layer["y0"]) / (layer["y1"] - layer["y0"]))
            h = layer["sigma_y0"] + (
                (layer["sigma_y1"] - layer["sigma_y0"])
                * (yb - layer["y0"]) / (layer["y1"] - layer["y0"]))
            d = yb - ya
            fa = sign * THICKNESS * d * (2.0 * l + h) / 6.0
            fb = sign * THICKNESS * d * (l + 2.0 * h) / 6.0
            forces[(a, 0)] = forces.get((a, 0), 0.0) + fa
            forces[(b, 0)] = forces.get((b, 0), 0.0) + fb
    return forces


def run_scenario(mesh, lower, upper, materials):
    """Solve the fixed bilayer scenario for the given lower/upper materials."""
    reference = exact_reference(materials)

    heat = catory.ThermalModel(
        mesh, materials[0].conductivity, thickness=THICKNESS,
        temperature_unit="degC")
    heat.assign_material(lower, materials[0])
    heat.assign_material(upper, materials[1])
    heat.temperature("ymin", T_BOTTOM)
    heat.temperature("ymax", T_TOP)
    heat.flux("ymin", FLUX)
    field = heat.solve()

    plane = catory.PlaneModel(
        mesh, materials[0].young, materials[0].poisson, THICKNESS)
    plane.assign_material(lower, materials[0])
    plane.assign_material(upper, materials[1])
    origin = node_at(mesh, 0.0, 0.0)
    right = node_at(mesh, LENGTH, 0.0)
    plane.fix(origin, ux=0.0, uy=0.0)
    plane.fix(right, uy=reference["uy_at_L0"])
    for (node, axis), value in end_loads(mesh, reference).items():
        plane.force(node, fx=value)
    plane.thermal_expansion(field, reference=REFERENCE, unit="degC")
    result = plane.solve()
    return reference, field, result


def near_interface_stress(mesh, stress):
    """Mean sigma_xx on the closest element row below and above y = 0.1 m."""
    dy = HEIGHT / len(mesh.group("xmin"))
    lower, upper = [], []
    for cell, (sxx, _, _) in zip(mesh.cells, stress):
        ys = [mesh.points[n][1] for n in cell]
        if min(ys) >= LAYER_HEIGHT - dy - 1e-12 and max(ys) <= LAYER_HEIGHT + 1e-12:
            lower.append(sxx)
        elif min(ys) >= LAYER_HEIGHT - 1e-12 and max(ys) <= LAYER_HEIGHT + dy + 1e-12:
            upper.append(sxx)
    return math.fsum(lower) / len(lower), math.fsum(upper) / len(upper)


def main():
    mesh = catory.rectangle(LENGTH, HEIGHT, nx=32, ny=16)
    lower_cells = [i for i, cell in enumerate(mesh.cells)
                   if math.fsum(mesh.points[n][1] for n in cell) / 3.0 < LAYER_HEIGHT]
    lower = mesh.cell_group(lower_cells)
    upper = mesh.cell_group(i for i in range(len(mesh.cells))
                           if i not in set(lower_cells))
    lower_material = catory.Material(
        conductivity=10.0, young=210e9, poisson=0.30, alpha=12e-6)
    upper_material = catory.Material(
        conductivity=30.0, young=70e9, poisson=0.33, alpha=24e-6)

    baseline = (lower_material, upper_material)
    swapped = (upper_material, lower_material)
    for label, materials, expected_interface in (
            ("baseline", baseline, 40.0), ("substituted", swapped, 80.0)):
        reference, field, result = run_scenario(
            mesh, lower, upper, materials)
        interface = [t for (_, y), t in zip(mesh.points, field.temperature)
                     if abs(y - LAYER_HEIGHT) <= 1e-12]
        mean_interface = math.fsum(interface) / len(interface)
        lower_near, upper_near = near_interface_stress(mesh, result.stress)
        print(f"{label}: interface {mean_interface:.6f} degC "
              f"(exact {expected_interface:.6f})")
        print(f"  flux ({field.flux[0][0]:.6e}, {field.flux[0][1]:.6e}) W/m2 "
              f"(exact {reference['flux_y']:.6f}), "
              f"energy imbalance {field.energy['imbalance_W']:.3e} W")
        print(f"  sigma_xx near interface {lower_near / 1e6:.6f} / "
              f"{upper_near / 1e6:.6f} MPa "
              f"(analytic limits {reference['layers'][0]['sigma_y1'] / 1e6:.6f} / "
              f"{reference['layers'][1]['sigma_y0'] / 1e6:.6f})")
        if label == "baseline" and len(sys.argv) > 1:
            result.write_vtu(sys.argv[1])


if __name__ == "__main__":
    main()
