"""Independent analytical oracles for thermoelastic plane stress T3.

Standard library only, no finite-element code borrowed from Catory.  The
functions work on duck-typed meshes (``points``, ``cells``, ``boundaries``,
``nodes()``, ``group()``) and on the public result fields.

Conventions:
* plane stress, isotropic single material, thickness ``t``;
* ``sigma = D (epsilon - alpha * (T - reference) * I)``;
* temperatures may be K or degC, and differences are always in kelvin;
* ``result.reaction`` is ``K u - f``, i.e. the support force on the body.
"""

import math

KELVIN_OFFSET = 273.15

# Dunavant 6-point rule, exact for polynomials of degree 4.  The squared error
# of a quadratic exact displacement against a linear T3 field is degree 4.
def _orbit(a, w):
    b = 1.0 - 2.0 * a
    return [((b, a, a), w), ((a, b, a), w), ((a, a, b), w)]


QUADRATURE = (
    _orbit(0.445948490915965, 0.223381589678011)
    + _orbit(0.091576213509771, 0.109951743655322)
)


def to_kelvin(value, unit):
    """Convert an absolute temperature or a temperature reference to kelvin."""
    value = float(value)
    if unit == "K":
        return value
    if unit == "degC":
        return value + KELVIN_OFFSET
    raise ValueError(f"temperature unit must be 'K' or 'degC', got {unit!r}")


def temperature_deltas(temperatures, result_unit, reference, reference_unit="K"):
    """Return ``T_i - reference`` in kelvin, converting the field if needed."""
    if result_unit not in ("K", "degC"):
        raise ValueError(f"result temperature_unit must be 'K' or 'degC', got {result_unit!r}")
    if reference_unit not in ("K", "degC"):
        raise ValueError(f"reference unit must be 'K' or 'degC', got {reference_unit!r}")
    if result_unit == reference_unit:
        ref = float(reference)
        return [float(t) - ref for t in temperatures]
    ref_k = to_kelvin(reference, reference_unit)
    return [to_kelvin(t, result_unit) - ref_k for t in temperatures]


def plane_stress_matrix(young, poisson):
    """3x3 plane-stress stiffness matrix for (exx, eyy, gxy)."""
    c = young / (1.0 - poisson * poisson)
    shear = young / (2.0 * (1.0 + poisson))
    return ((c, c * poisson, 0.0),
            (c * poisson, c, 0.0),
            (0.0, 0.0, shear))


def element_geometry(points, cell):
    """Return ``(area, gradients)``; gradients are [(dN/dx, dN/dy), ...]."""
    (x1, y1), (x2, y2), (x3, y3) = (points[n] for n in cell)
    det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    if det == 0.0:
        raise ValueError("degenerate triangle")
    gradients = (
        ((y2 - y3) / det, (x3 - x2) / det),
        ((y3 - y1) / det, (x1 - x3) / det),
        ((y1 - y2) / det, (x2 - x1) / det),
    )
    return abs(det) / 2.0, gradients


def thermal_nodal_forces(mesh, delta_t, thickness, young, poisson, alpha):
    """Consistent nodal forces ``integral B^T D alpha DeltaT I dA``.

    ``delta_t`` is per node, in kelvin.  The T3 temperature is linear on each
    triangle, so its integral is the mean of the three nodal values.
    """
    if len(delta_t) != len(mesh.points):
        raise ValueError("temperature field does not match the mesh")
    terms = [[[], []] for _ in mesh.points]
    coefficient = alpha * young / (1.0 - poisson)
    for cell in mesh.cells:
        area, gradients = element_geometry(mesh.points, cell)
        mean_delta = math.fsum(delta_t[n] for n in cell) / 3.0
        factor = area * thickness * coefficient * mean_delta
        for node, (gx, gy) in zip(cell, gradients):
            terms[node][0].append(factor * gx)
            terms[node][1].append(factor * gy)
    return [(math.fsum(fx), math.fsum(fy)) for fx, fy in terms]


def element_strain(mesh, cell, displacement):
    """Return ``(area, gradients, exx, eyy, gxy)`` from nodal displacements."""
    area, gradients = element_geometry(mesh.points, cell)
    ux = [displacement[n][0] for n in cell]
    uy = [displacement[n][1] for n in cell]
    exx = math.fsum(g[0] * u for g, u in zip(gradients, ux))
    eyy = math.fsum(g[1] * u for g, u in zip(gradients, uy))
    gxy = math.fsum(g[1] * a + g[0] * b for g, a, b in zip(gradients, ux, uy))
    return area, gradients, exx, eyy, gxy


def postprocess_thermal_stress(mesh, displacement, delta_t, young, poisson, alpha):
    """Plane-stress tensor ``(sxx, syy, sxy)`` per element, including thermal strain.

    The element temperature is the mean of its three nodal values (centroid).
    """
    matrix = plane_stress_matrix(young, poisson)
    stresses = []
    for cell in mesh.cells:
        _, _, exx, eyy, gxy = element_strain(mesh, cell, displacement)
        thermal = alpha * math.fsum(delta_t[n] for n in cell) / 3.0
        elastic = (exx - thermal, eyy - thermal, gxy)
        stresses.append(tuple(
            math.fsum(matrix[row][col] * elastic[col] for col in range(3))
            for row in range(3)))
    return stresses


def stress_l2_norm(mesh, stresses):
    """Frobenius L2 norm of an element-constant stress field, in Pa m."""
    terms = []
    for cell, (sxx, syy, sxy) in zip(mesh.cells, stresses):
        area, _ = element_geometry(mesh.points, cell)
        terms.append(area * (sxx * sxx + syy * syy + 2.0 * sxy * sxy))
    return math.sqrt(math.fsum(terms))


# --- Closed-form thermoelastic fields ------------------------------------

def linear_temperature(x, y, base, gx, gy):
    return base + gx * x + gy * y


def uniform_free_displacement(x, y, alpha, delta):
    """Stress-free uniform expansion, rigid motion fixed at the origin."""
    return alpha * delta * x, alpha * delta * y


def uniaxial_prevented_displacement(x, y, poisson, alpha, delta):
    """Expansion prevented along x only; free lateral expansion along y."""
    del x
    return 0.0, (1.0 + poisson) * alpha * delta * y


def uniaxial_prevented_stress(young, alpha, delta):
    return -young * alpha * delta, 0.0, 0.0


def biaxial_prevented_stress(young, poisson, alpha, delta):
    pressure = young * alpha * delta / (1.0 - poisson)
    return -pressure, -pressure, 0.0


def linear_gradient_displacement(x, y, alpha, gx, gy, delta_origin=0.0):
    """Stress-free displacement for DeltaT = delta_origin + gx*x + gy*y."""
    ux = alpha * (
        delta_origin * x
        + 0.5 * gx * x * x
        + gy * x * y
        - 0.5 * gx * y * y
    )
    uy = alpha * (
        delta_origin * y
        + gx * x * y
        + 0.5 * gy * y * y
        - 0.5 * gy * x * x
    )
    return ux, uy


# --- Reactions, balances and errors --------------------------------------

_SIDE_NORMALS = {
    "xmin": (-1.0, 0.0),
    "xmax": (1.0, 0.0),
    "ymin": (0.0, -1.0),
    "ymax": (0.0, 1.0),
}


def side_normal(side):
    """Unit outward normal of one of the rectangle boundary groups."""
    return _SIDE_NORMALS[side]


def face_normal_resultant(mesh, reaction, side):
    """Normal component of the sum of reactions over all nodes of one face.

    For the diagonal thermal stress states used here, the tangential reaction
    of an adjacent face is orthogonal to this face normal and does not enter.
    """
    nx, ny = _SIDE_NORMALS[side]
    return math.fsum(reaction[n][0] * nx + reaction[n][1] * ny
                     for n in mesh.nodes(side))


def _outward_normal(points, cells, facet):
    a, b = points[facet[0]], points[facet[1]]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    nx, ny = dy / length, -dx / length
    for cell in cells:
        if facet[0] in cell and facet[1] in cell:
            third = next(n for n in cell if n not in facet)
            cx, cy = points[third]
            if nx * (cx - a[0]) + ny * (cy - a[1]) > 0.0:
                nx, ny = -nx, -ny
            return nx, ny
    raise ValueError("boundary facet not found in any cell")


def expected_boundary_nodal_reactions(mesh, stress, thickness):
    """Nodal boundary reactions of a constant stress state, per node.

    Each boundary edge of length L and outward normal n carries the traction
    ``sigma n``; its consistent nodal share is ``t L sigma n / 2`` at each end.
    Summing all boundary edges gives the exact support reaction vector, corners
    included, for the (sxx, syy, sxy) tensor supplied.
    """
    sxx, syy, sxy = stress
    terms = [[[], []] for _ in mesh.points]
    seen = set()
    for facets in mesh.boundaries.values():
        for facet in facets:
            key = tuple(sorted(facet))
            if key in seen:
                continue
            seen.add(key)
            a, b = (mesh.points[n] for n in facet)
            length = math.hypot(b[0] - a[0], b[1] - a[1])
            nx, ny = _outward_normal(mesh.points, mesh.cells, facet)
            share = 0.5 * thickness * length
            fx = share * (sxx * nx + sxy * ny)
            fy = share * (sxy * nx + syy * ny)
            for node in facet:
                terms[node][0].append(fx)
                terms[node][1].append(fy)
    return [(math.fsum(fx), math.fsum(fy)) for fx, fy in terms]


def force_moment_totals(mesh, reaction, extra_forces=None):
    """Resultant and moment about the origin of reactions and extra forces."""
    fx_terms = [[r[0]] for r in reaction]
    fy_terms = [[r[1]] for r in reaction]
    items = () if extra_forces is None else (
        extra_forces.items() if hasattr(extra_forces, "items") else extra_forces)
    for (node, axis), value in items:
        (fx_terms if axis == 0 else fy_terms)[node].append(value)
    fx = [math.fsum(terms) for terms in fx_terms]
    fy = [math.fsum(terms) for terms in fy_terms]
    moment = math.fsum(
        x * fy[n] - y * fx[n]
        for n, (x, y) in enumerate(mesh.points))
    return {"sum_fx_N": math.fsum(fx), "sum_fy_N": math.fsum(fy),
            "sum_mz_Nm": moment}


def displacement_l2_error(mesh, displacement, exact_displacement):
    """Integrals of |u_h - u|^2 and |u|^2, with 6-point triangle quadrature."""
    error_terms = []
    norm_terms = []
    for cell in mesh.cells:
        area, _ = element_geometry(mesh.points, cell)
        points = [mesh.points[n] for n in cell]
        u = [displacement[n] for n in cell]
        for bary, weight in QUADRATURE:
            x = math.fsum(b * p[0] for b, p in zip(bary, points))
            y = math.fsum(b * p[1] for b, p in zip(bary, points))
            ux = math.fsum(b * value[0] for b, value in zip(bary, u))
            uy = math.fsum(b * value[1] for b, value in zip(bary, u))
            ex, ey = exact_displacement(x, y)
            w = weight * area
            error_terms.append(w * ((ux - ex) ** 2 + (uy - ey) ** 2))
            norm_terms.append(w * (ex * ex + ey * ey))
    error = math.sqrt(math.fsum(error_terms))
    norm = math.sqrt(math.fsum(norm_terms))
    return error, norm, (error / norm if norm else math.inf)


# --- Future multilayer analytical reference --------------------------------
# Kept here, without any multi-material model API.  Each layer is
# (thickness_m, conductivity_W_mK, young_Pa, poisson, alpha_per_K), ordered
# from y = 0 to y = H.  Temperatures and reference are in the same unit; use
# to_kelvin() before calling to work in K.  The exact solution is a plane-stress
# strip with a piecewise-linear steady temperature T(y), sigma_yy = sigma_xy = 0,
# and self-equilibrated end tractions tx = +-sigma_xx(y) on x = 0 and x = L.

def multilayer_plane_stress_reference(layers, length, T_bottom, T_top, reference):
    if not layers:
        raise ValueError("at least one layer is required")
    if length <= 0:
        raise ValueError("length must be positive")
    y = 0.0
    bounds = [0.0]
    resistances = []
    for thickness, conductivity, young, poisson, alpha in layers:
        if thickness <= 0 or conductivity <= 0 or young <= 0:
            raise ValueError("layer thickness, conductivity and Young modulus must be positive")
        if not -1.0 < poisson < 0.5:
            raise ValueError("layer Poisson ratio must lie in (-1, 0.5)")
        y += thickness
        bounds.append(y)
        resistances.append(thickness / conductivity)
    total_resistance = math.fsum(resistances)
    flux_y = (T_bottom - T_top) / total_resistance

    interfaces = [T_bottom]
    current = T_bottom
    for thickness, conductivity, *_ in layers:
        current -= flux_y * thickness / conductivity
        interfaces.append(current)
    interfaces[-1] = T_top

    records = []
    M0_terms, M1_terms, M2_terms = [], [], []
    N0_terms, N1_terms = [], []
    for index, (thickness, conductivity, young, poisson, alpha) in enumerate(layers):
        y0, y1 = bounds[index], bounds[index + 1]
        T0, T1 = interfaces[index], interfaces[index + 1]
        slope = (T1 - T0) / thickness
        c0 = (T0 - reference) - slope * y0
        c1 = slope
        I1 = (y1 * y1 - y0 * y0) / 2.0
        I2 = (y1 ** 3 - y0 ** 3) / 3.0
        M0_terms.append(young * thickness)
        M1_terms.append(young * I1)
        M2_terms.append(young * I2)
        N0_terms.append(young * alpha * (c0 * thickness + c1 * I1))
        N1_terms.append(young * alpha * (c0 * I1 + c1 * I2))
        records.append({
            "index": index, "y0_m": y0, "y1_m": y1,
            "T0": T0, "T1": T1, "temperature_slope_per_m": slope,
            "conductivity_W_mK": conductivity, "young_Pa": young,
            "poisson": poisson, "alpha_per_K": alpha,
            "temperature_intercept": c0,
        })
    M0, M1, M2 = map(math.fsum, (M0_terms, M1_terms, M2_terms))
    N0, N1 = math.fsum(N0_terms), math.fsum(N1_terms)
    determinant = M0 * M2 - M1 * M1
    if determinant <= 0.0:
        raise ValueError("singular multilayer section")
    A = (N0 * M2 - N1 * M1) / determinant
    B = (M0 * N1 - M1 * N0) / determinant

    uy_at_y0 = 0.0
    for record in records:
        y0, y1 = record["y0_m"], record["y1_m"]
        thickness = y1 - y0
        I1 = (y1 * y1 - y0 * y0) / 2.0
        young = record["young_Pa"]
        poisson = record["poisson"]
        alpha = record["alpha_per_K"]
        c0 = record["temperature_intercept"]
        c1 = record["temperature_slope_per_m"]
        sig_const = young * (A - alpha * c0)
        sig_slope = young * (B - alpha * c1)
        eyy_const = -poisson * A + (1.0 + poisson) * alpha * c0
        eyy_slope = -poisson * B + (1.0 + poisson) * alpha * c1
        record.update({
            "sigma_xx_const_Pa": sig_const,
            "sigma_xx_slope_Pa_per_m": sig_slope,
            "sigma_xx_y0_Pa": sig_const + sig_slope * y0,
            "sigma_xx_y1_Pa": sig_const + sig_slope * y1,
            "eyy_const": eyy_const,
            "eyy_slope_per_m": eyy_slope,
            "uy_at_y0_m": uy_at_y0,
        })
        uy_at_y0 += eyy_const * thickness + eyy_slope * I1
    return {
        "length_m": length, "height_m": bounds[-1],
        "T_bottom": T_bottom, "T_top": T_top, "reference": reference,
        "y_interfaces_m": bounds, "T_interfaces": interfaces,
        "heat_flux_W_m2": (0.0, flux_y),
        "strain_axial_at_y0": A, "strain_gradient_per_m": B,
        "layers": records,
    }


def _multilayer_layer(reference, y):
    height = reference["height_m"]
    if y < -1e-12 * max(1.0, height) or y > height * (1.0 + 1e-12) + 1e-12:
        raise ValueError("y outside the multilayer strip")
    for layer in reference["layers"]:
        if y <= layer["y1_m"] + 1e-12 * max(1.0, height):
            return layer
    return reference["layers"][-1]


def multilayer_temperature(reference, y):
    layer = _multilayer_layer(reference, y)
    return layer["T0"] + layer["temperature_slope_per_m"] * (y - layer["y0_m"])


def multilayer_stress(reference, y):
    layer = _multilayer_layer(reference, y)
    sxx = layer["sigma_xx_const_Pa"] + layer["sigma_xx_slope_Pa_per_m"] * y
    return sxx, 0.0, 0.0


def multilayer_displacement(reference, x, y):
    layer = _multilayer_layer(reference, y)
    A = reference["strain_axial_at_y0"]
    B = reference["strain_gradient_per_m"]
    d = y - layer["y0_m"]
    ux = (A + B * y) * x
    integral = (layer["eyy_const"] * d
                + 0.5 * layer["eyy_slope_per_m"] * (y * y - layer["y0_m"] ** 2))
    uy = layer["uy_at_y0_m"] - 0.5 * B * x * x + integral
    return ux, uy
