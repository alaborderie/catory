"""Read-time checks for constant-strain linear simplices, O(cells + nodes + loads).

Only the final state is reconstructed. This does not certify uniqueness, replay
CG, or detect changes below the rounding envelope (especially for nearly rigid
motion or cancellation of thermal and mechanical stress). Wide exponents extend
range, not mantissa precision. Geometry and traction shares must still be valid
solver inputs. Slender bending can amplify |K||u| / ||f||, so the rounding
floor allows 1e-12 of the absolute formation scale even when the relative
residual is large. The relative allowance is capped at 1e-8 of the free RHS.
No stiffness matrix is built. For intermediate 2D steps the Dirichlet trial
energy gives a necessary reaction bound, insufficient to certify the full
history. Mixed or variable drives, applied forces and thermal loads skip it;
extreme levers widen its solver margin, and a zero final fraction lacks a final
lever state.
"""

import math
import sys
from collections import defaultdict

from .errors import OutputError

_STRESS_REL = 1e-9
_COMPONENTS = {2: ((0, 2), (2, 1)), 3: ((0, 3, 5), (3, 1, 4), (5, 4, 2))}


class _Wide:
    """Normalized binary64 mantissa with an unbounded base-two exponent."""

    __slots__ = ("m", "e")

    def __init__(self, value, exponent=0):
        self.m, shift = math.frexp(value)
        self.e = shift + exponent if value else 0

    def __abs__(self):
        return self if self.m >= 0 else _Wide(-self.m, self.e)

    def __neg__(self):
        return _Wide(-self.m, self.e)

    def __mul__(self, other):
        if not self.m or not other:
            return _ZERO
        if isinstance(other, _Wide):
            return _Wide(self.m * other.m, self.e + other.e)
        m, e = math.frexp(other)
        return _Wide(self.m * m, self.e + e)

    def __sub__(self, other):
        return _sum((self, -other))

    def __lt__(self, other):
        # Only magnitudes are compared.
        if not self.m or not other.m:
            return self.m < other.m
        return (self.e, self.m) < (other.e, other.m)


_ZERO = _Wide(0)


def _wide_add(a, b):
    if not a.m:
        return b
    if not b.m:
        return a
    if a.e < b.e:
        a, b = b, a
    return _Wide(a.m + math.ldexp(b.m, b.e - a.e), a.e)


def _sum(values):
    terms = [v for v in values if v.m]
    if not terms:
        return _ZERO
    high = max(v.e for v in terms)
    low = min(v.e for v in terms)
    if high - low > 1000:
        # Keep small terms even if much larger ones subsequently cancel.
        total = sum(int(math.ldexp(v.m, 53)) << (v.e - low) for v in terms)
        shift = max(0, total.bit_length() - 54)
        return _Wide(total / (1 << shift), low + shift - 53)
    return _Wide(math.fsum(math.ldexp(v.m, v.e - high) for v in terms), high)


def _norm(values):
    square = _sum(v * v for v in values)
    return _Wide(math.sqrt(math.ldexp(square.m, square.e % 2)), square.e // 2)


def _check_data(model, result, fraction):
    if not result.residual >= 0:
        raise OutputError(f"unacceptable linear residual {result.residual!r}")
    driven = [[], []]
    for (node, axis), value in model._fixed.items():
        if fraction == 1.0:
            want = _Wide(value)
        else:
            product = value * fraction
            want = _Wide(product) if math.isfinite(product) else _Wide(value) * fraction
        got = _Wide(result.displacement[node][axis])
        if abs(got - want) > max(abs(got), abs(want)) * 1e-12:
            raise OutputError(f"wrong prescribed displacement at node {node}, axis {axis}")
        if value and model.mesh.dim == 2:
            driven[axis].append(_Wide(result.reaction[node][axis]))
    if result.fraction_history:
        final = result.fraction_history[-1]
        if final.accepted_residual_norm != result.residual:
            raise OutputError("final linear fraction disagrees with solver residual")
        if model.mesh.dim == 2:
            for name, terms in zip(("sum_rx_N", "sum_fy_N"), driven):
                if not terms:
                    for step, record in enumerate(result.fraction_history, 1):
                        if getattr(record, name) != 0.0:
                            raise OutputError(f"linear fraction {step}: nonzero undriven {name}")
                    continue
                got = _Wide(getattr(final, name))
                want = _sum(terms)
                scale = max(abs(got), abs(want), _sum(map(abs, terms)), _Wide(1e-300))
                if abs(got - want) > scale * 1e-8:
                    raise OutputError(f"wrong final linear fraction {name}")


def _cross(a, b):
    return tuple(a[i] * b[j] - a[j] * b[i] for i, j in ((1, 2), (2, 0), (0, 1)))


def _geometry(mesh, cell, index):
    origin = mesh.points[cell[0]]
    edges = [tuple(x - y for x, y in zip(mesh.points[n], origin)) for n in cell[1:]]
    size = max(abs(x) for edge in edges for x in edge)
    if not 0 < size < math.inf:
        raise OutputError(f"degenerate linear element {index}")
    edges = [tuple(x / size for x in edge) for edge in edges]
    d = mesh.dim
    if d == 2:
        (x, y), (u, v) = edges
        faces = [(v, -u), (-y, x)]
        det = x * v - y * u
    else:
        faces = [_cross(edges[i], edges[j]) for i, j in ((1, 2), (2, 0), (0, 1))]
        det = (edges[0][0] * faces[0][0] + edges[0][1] * faces[0][1]
               + edges[0][2] * faces[0][2])
    vertices = [(0,) * d] + edges
    longest = max(math.dist(a, b) for i, a in enumerate(vertices) for b in vertices[:i])
    if abs(det) <= 1e-10 * longest ** d:
        raise OutputError(f"degenerate linear element {index}")
    gradients = [tuple(x / det for x in face) for face in faces]
    if d == 2:
        gradients.insert(0, ((y - v) / det, (u - x) / det))
    else:
        gradients.insert(0, tuple(-sum(row) for row in zip(*gradients)))
    return size, gradients, abs(det) / math.factorial(d)


def _thermal(model, index, cell, material, young, nu):
    if model._thermal is None:
        return _ZERO, _ZERO
    alpha, reference, field = model._thermal[:3]
    explicit = model._thermal[3] if len(model._thermal) > 3 else {}
    if index in explicit:
        alpha = explicit[index]
    elif material is not None and material.alpha is not None:
        alpha = material.alpha
    # Thermal eigenstrain is independent of the mechanical load fraction.
    delta = _sum(_Wide(value) for n in cell for value in (field[n], -reference))
    factor = 1 / (1 - (2 if getattr(model, "plane_strain", False) else model.mesh.dim - 1) * nu)
    temp_mag = _sum(_Wide(abs(value)) for n in cell for value in (field[n], reference))
    thermal_noise = temp_mag * (16 * sys.float_info.epsilon / len(cell)) * abs(alpha) * young * factor
    return delta * (1 / len(cell)) * alpha * young * factor, thermal_noise


def _stress(model, result, index, cell, size, gradients):
    """Return component error bounds and absolute stress formation scales.

    For each D row, sum absolute products before cancellation, including
    thermal stress only on the diagonal. Allow 1e-9 of that scale for printed
    stress and arithmetic. Perturbing every nodal u by 1e-12 max|u| changes
    D B u by at most that perturbation times the absolute row sum of D B,
    bounded here by |D| |B| (including corner zero). The same absolute
    products applied to |u| give a force noise scale for global closure.
    """
    d = model.mesh.dim
    plane_strain = getattr(model, "plane_strain", False)
    material = model._materials.get(index)
    properties = material or model
    young, nu = properties.young, properties.poisson
    if not young > 0 or not -1.0 < nu < 0.5:
        raise OutputError(f"invalid linear elastic material in element {index}")
    if d == 2 and not model.thickness > 0:
        raise OutputError(f"invalid plane thickness {model.thickness!r}")
    thermal, thermal_noise = _thermal(model, index, cell, material, young, nu)
    m, e = math.frexp(size)
    modulus = _Wide(young) * _Wide(1 / m, -e)
    mu = 0.5 / (1 + nu)
    lam = nu / ((1 + nu) * (1 - (2 if plane_strain else d - 1) * nu))
    u = [tuple(map(_Wide, result.displacement[n])) for n in cell]
    umax = max(abs(x) for row in u for x in row)
    du = [tuple(x - y for x, y in zip(row, u[0])) for row in u[1:]]
    u_p = [tuple(x if (n, a) in model._fixed else _ZERO for a, x in enumerate(row))
           for n, row in zip(cell, u)]
    du_p = [tuple(x - y for x, y in zip(row, u_p[0])) for row in u_p[1:]]
    bounds, noise, sigma_p = [], [], []
    pairs = [(a, a) for a in range(d)] + ([(0, 1)] if d == 2 else [(0, 1), (1, 2), (2, 0)])
    if plane_strain:
        pairs.append((2, 2))
    for k, (a, b) in enumerate(pairs):
        if a == b:
            row = [(j, j, lam + 2 * mu if j == a else lam) for j in range(d)]
            offset = thermal
        else:
            row = [(a, b, mu), (b, a, mu)]
            offset = _ZERO
        coefficients = [(i, j, modulus * factor * g[axis])
                        for i, g in enumerate(gradients)
                        for j, axis, factor in row if factor and g[axis]]
        products = [du[i-1][j] * c for i, j, c in coefficients if i]
        want = _sum(products + [-offset])
        sigma_p.append(_sum([du_p[i-1][j] * c for i, j, c in coefficients if i] + [-offset]))
        got = _Wide(result.stress_zz[index] if plane_strain and k == 3 else result.stress[index][k])
        formation = _sum([abs(x) for x in products] + [abs(offset)])
        sensitivity = _sum(abs(c) for _, _, c in coefficients) * umax
        temp_error = thermal_noise if a == b else _ZERO
        bound = _sum((max(abs(got), abs(want), formation) * _STRESS_REL,
                      sensitivity * 1e-12, temp_error))
        if abs(got - want) > bound:
            raise OutputError(f"linear stress mismatch in element {index}, component {k}")
        bounds.append(bound)
        noise.append(_sum([abs(u[i][j] * c) for i, j, c in coefficients]
                          + [abs(offset), temp_error]))
    return bounds, noise, sigma_p


def _check_vm(result, index, d, plane_strain=False):
    stress = result.stress[index]
    if plane_strain:
        stress = (*stress[:2], result.stress_zz[index], stress[2])
        d = 3
    scale = max(map(abs, stress))
    vm = result.von_mises[index]
    if scale:
        x, y, z = [v / scale for v in stress[:d]] + ([0] if d == 2 else [])
        square = ((x-y)**2 + (y-z)**2 + (z-x)**2) / 2
        square += 3 * sum((v / scale)**2 for v in stress[d:])
        want = _Wide(scale) * math.sqrt(square)
    else:
        want = _ZERO
    if abs(_Wide(vm) - want) > max(_Wide(scale), _Wide(vm), want) * _STRESS_REL:
        raise OutputError(f"wrong von Mises stress in element {index}")


def _strain_energy(model, result, index, volume, bounds):
    """3D complementary energy and its uncertainty from stress rounding."""
    properties = model._materials.get(index) or model
    nu = properties.poisson
    m, e = math.frexp(properties.young)
    weight = volume * _Wide(1 / m, -e)
    x, y, shear = map(_Wide, result.stress[index])
    z = _Wide(result.stress_zz[index])
    trace = _sum((x, y, z))
    differences = (x - y, y - z, z - x)
    vm2 = _sum((_sum(v * v for v in differences) * .5, shear * shear * 3))
    energy = weight * _sum((vm2 * ((1 + nu) / 3), trace * trace * ((1 - 2 * nu) / 6)))
    s_max = max(map(abs, (x, y, z, shear)))
    b_max = max(bounds)
    margin = weight * _sum((s_max * b_max * 9, b_max * b_max * 4.5))
    return energy, margin


def _assemble(model, result):
    mesh = model.mesh
    d = mesh.dim
    plane_strain = getattr(model, "plane_strain", False)
    if plane_strain:
        if result.stress_zz is None or len(result.stress_zz) != len(mesh.cells):
            raise OutputError("wrong plane strain stress_zz count")
        if result.elastic_energy is None:
            raise OutputError("missing plane strain elastic energy")
        energy = energy_margin = _ZERO
    rows = _COMPONENTS[d]
    count = d * len(mesh.points)
    internal = [_ZERO] * count
    scale_terms = [_ZERO] * count
    rounding_terms = [_ZERO] * count
    noise_terms = [_ZERO] * count
    ref_terms = [_ZERO] * count
    for index, cell in enumerate(mesh.cells):
        size, gradients, volume = _geometry(mesh, cell, index)
        bounds, noise, sigma_p = _stress(model, result, index, cell, size, gradients)
        _check_vm(result, index, d, plane_strain)
        geom = _Wide(volume) * size * (model.thickness if d == 2 else size)
        if plane_strain:
            element, margin = _strain_energy(model, result, index, geom * size, bounds)
            energy = _wide_add(energy, element)
            energy_margin = _wide_add(energy_margin, margin)
        stress = result.stress[index]
        for node, gradient in zip(cell, gradients):
            for axis, row in enumerate(rows):
                dof = node * d + axis
                free = (node, axis) not in model._fixed
                for g, k in zip(gradient, row):
                    if g:
                        weight = geom * g
                        force = weight * stress[k]
                        internal[dof] = _wide_add(internal[dof], force)
                        scale_terms[dof] = _wide_add(scale_terms[dof], abs(force))
                        magnitude = abs(weight)
                        rounding_terms[dof] = _wide_add(rounding_terms[dof], magnitude * bounds[k])
                        noise_terms[dof] = _wide_add(noise_terms[dof], magnitude * noise[k])
                        if free:
                            # -B^T sigma_p contributes thermal load minus K_fp u_p.
                            ref_terms[dof] = _wide_add(ref_terms[dof], -(weight * sigma_p[k]))
    if plane_strain:
        reported = _Wide(result.elastic_energy)
        if abs(energy - reported) > _sum((max(energy, reported) * 1e-8, energy_margin)):
            raise OutputError("wrong plane strain elastic energy")
    return internal, scale_terms, rounding_terms, noise_terms, ref_terms


def _components(model, links=None):
    """Only free DOFs couple cells after elimination of prescribed values."""
    d = model.mesh.dim
    parent = list(range(d * len(model.mesh.points)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if links is None:
        for cell in model.mesh.cells:
            free = [node * d + axis for node in cell for axis in range(d)
                    if (node, axis) not in model._fixed]
            if free:
                first = root(free[0])
                for i in free[1:]:
                    parent[root(i)] = first
    else:
        for i, j in links:
            parent[root(j)] = root(i)

    groups = defaultdict(list)
    for i in range(len(parent)):
        if divmod(i, d) not in model._fixed:
            groups[root(i)].append(i)
    return groups.values()


def _coupled_components(model):
    """Resolve cancellations in free off-diagonal entries before linking DOFs."""
    d = model.mesh.dim
    plane_strain = getattr(model, "plane_strain", False)
    pairs = {}
    for index, cell in enumerate(model.mesh.cells):
        size, gradients, volume = _geometry(model.mesh, cell, index)
        material = model._materials.get(index)
        properties = material or model
        nu = properties.poisson
        mu = 0.5 / (1 + nu)
        lam = nu / ((1 + nu) * (1 - (2 if plane_strain else d - 1) * nu))
        geom_k = _Wide(properties.young) * (model.thickness if d == 2 else size) * volume
        free = [(node * d + a, a, g) for node, g in zip(cell, gradients)
                for a in range(d) if (node, a) not in model._fixed]
        for i, a, gi in free:
            for j, b, gj in free:
                if i >= j:
                    continue
                if a == b:
                    terms = [geom_k * (lam + 2 * mu if c == a else mu) * gi[c] * gj[c]
                             for c in range(d)]
                else:
                    terms = [geom_k * lam * gi[a] * gj[b], geom_k * mu * gi[b] * gj[a]]
                total, magnitude = pairs.get((i, j), (_ZERO, _ZERO))
                for term in terms:
                    total = _wide_add(total, term)
                    magnitude = _wide_add(magnitude, abs(term))
                pairs[i, j] = total, magnitude

    links = (pair for pair, (total, magnitude) in pairs.items()
             if abs(total) > magnitude * 1e-14)
    return _components(model, links)


def _balance(model, result, fraction):
    internal, scales, rounding, noise_terms, ref_terms = _assemble(model, result)
    loads = defaultdict(list)
    for load in model._loads:
        for node, axis, value in model._nodal_forces(load):
            loads[node, axis].append(_Wide(value))
    d = model.mesh.dim
    totals = defaultdict(list)
    for node, point in enumerate(model.mesh.points):
        for axis in range(d):
            i = node * d + axis
            external = _sum(loads.get((node, axis), ())) * fraction
            want = internal[i] - external
            scale = _wide_add(scales[i], abs(external))
            noise = _wide_add(noise_terms[i], abs(external))
            got = _Wide(result.reaction[node][axis])
            limit = _sum((max(abs(got), abs(want), scale) * 1e-8, rounding[i]))
            if abs(got - want) > limit:
                raise OutputError(f"wrong linear reaction at node {node}, axis {axis}")
            if (node, axis) in model._fixed:
                p = _wide_add(got, external)
            else:
                internal[i], noise_terms[i] = want, noise
                ref_terms[i] = _wide_add(ref_terms[i], external)
                p = external
            totals[f"sum_f{'xyz'[axis]}_N"].append((p, noise))
            # x cross p, with each signed product kept wide until summation.
            for j, x in enumerate(point):
                if j != axis:
                    arm = x if (axis - j) % 3 == 1 else -x
                    name = f"sum_m{'xyz'[3-j-axis]}_Nm"
                    totals[name].append((p * arm, noise * abs(arm)))

    large_residual = result.residual > 1e-8 * (1 + 1e-12)
    explained = False
    for component in _components(model):
        expected = _norm(internal[i] for i in component)
        printed = _norm(_Wide(result.reaction[i // d][i % d]) for i in component)
        imbalance = max(expected, printed)
        ref_norm = _norm(ref_terms[i] for i in component)
        solver_floor = _norm(noise_terms[i] for i in component) * 1e-12
        rounding_norm = _norm(rounding[i] for i in component)
        floor = _sum((solver_floor, rounding_norm))
        relative = ref_norm * min(2.0 * result.residual, 1e-8)
        if large_residual and not (floor < ref_norm * result.residual):
            explained = True
        if imbalance > _sum((relative, floor)):
            node = component[0] // d
            raise OutputError(f"free DOFs out of equilibrium in component containing node {node}")
    if large_residual and not explained:
        # A small independent RHS can be hidden by larger loads in the same cell.
        for component in _coupled_components(model):
            ref_norm = _norm(ref_terms[i] for i in component)
            floor = _sum((_norm(noise_terms[i] for i in component) * 1e-12,
                          _norm(rounding[i] for i in component)))
            if not (floor < ref_norm * result.residual):
                break
        else:
            raise OutputError("large linear residual exceeds rounding floor")

    for name, entries in totals.items():
        computed = _sum(p for p, _ in entries)
        size = _sum(abs(p) for p, _ in entries)
        margin = _sum(n for _, n in entries) * 1e-11
        if abs(computed) > _sum((size * 1e-6, margin)):
            raise OutputError(f"linear equilibrium does not close for {name}")
        reported = _Wide(result.equilibrium[name])
        if abs(reported - computed) > _sum((max(abs(reported), abs(computed), size) * 1e-7, margin)):
            raise OutputError(f"inconsistent linear equilibrium {name}")
    return ref_terms, noise_terms


def _check_drive_envelope(model, result, history, ref_terms, noise_terms, final_fraction):
    if len(history) < 2 or model._thermal is not None or model._loads:
        return
    drivers = {(axis, value) for (_, axis), value in model._fixed.items() if value}
    if len(drivers) != 1:
        return
    axis, value = drivers.pop()
    terms = []
    # Set free displacements to zero. This trial field bounds the minimum
    # energy a*R/2 by C*a^2/2. Gradient and area size factors cancel in 2D.
    for index, cell in enumerate(model.mesh.cells):
        moving = [bool(model._fixed.get((node, axis))) for node in cell]
        if all(moving) or not any(moving):
            continue
        _, gradients, volume = _geometry(model.mesh, cell, index)
        # Two moving vertices give the negative gradient of the stationary one.
        g = gradients[moving.index(sum(moving) == 1)]
        properties = model._materials.get(index) or model
        nu = properties.poisson
        if getattr(model, "plane_strain", False):
            longitudinal = (1 - nu) / ((1 + nu) * (1 - 2 * nu))
        else:
            longitudinal = 1 / ((1 + nu) * (1 - nu))
        w = _Wide(properties.young) * model.thickness * volume
        terms.append(w * longitudinal * g[axis] * g[axis])
        terms.append(w * (0.5 / (1 + nu)) * g[1 - axis] * g[1 - axis])
    stiffness = _sum(terms)
    if not stiffness.m:
        return
    a_final = value * final_fraction
    have_lever = final_fraction != 0.0 and math.isfinite(a_final) and abs(a_final) >= sys.float_info.min
    if have_lever:
        # Free displacements per unit drive amplify residuals in the reaction.
        m_a, e_a = math.frexp(abs(a_final))
        inv_a = _Wide(1.0 / m_a, -e_a)
        dofs = range(2 * len(model.mesh.points))
        free_u = [_Wide(result.displacement[i // 2][i % 2]) for i in dofs
                  if divmod(i, 2) not in model._fixed]
        free_ref = [ref_terms[i] for i in dofs if divmod(i, 2) not in model._fixed]
        psi_norm = _norm(free_u) * inv_a
        ref_norm = _norm(free_ref)
        noise_lever = _sum(abs(_Wide(result.displacement[i // 2][i % 2])) * noise_terms[i]
                           for i in dofs) * inv_a
    for i, record in enumerate(history[:-1], 1):
        r = (record.sum_rx_N, record.sum_fy_N)[axis]
        if record.fraction == 0.0:
            if r != 0.0:
                raise OutputError(f"linear fraction {i}: nonzero reaction at zero drive")
            continue
        a = value * record.fraction
        if not math.isfinite(a) or abs(a) < sys.float_info.min:
            continue
        bound = stiffness * abs(a)
        margin = max(bound * 1e-6, _Wide(sys.float_info.min))
        if have_lever:
            step_scale = abs(record.fraction / final_fraction)
            if not (math.isfinite(record.accepted_residual_norm)
                    and record.accepted_residual_norm >= 0.0):
                raise OutputError(
                    f"linear fraction {i}: unacceptable residual {record.accepted_residual_norm!r}")
            # Larger accepted residuals must already be covered by formation noise.
            cap_res = min(record.accepted_residual_norm, 1e-8)
            solver_margin = _sum((ref_norm * psi_norm * cap_res, noise_lever * 1e-12)) * step_scale
            margin = _sum((margin, solver_margin))
        magnitude = abs(_Wide(r))
        if magnitude > _wide_add(bound, margin) or ((r < 0) != (a < 0) and magnitude > margin):
            raise OutputError(f"linear fraction {i}: reaction exceeds energy envelope")


def _verify(model, result):
    fraction = 1.0 if model._fractions is None else model._fractions[-1]
    _check_data(model, result, fraction)
    ref_terms, noise_terms = _balance(model, result, fraction)
    if model.mesh.dim == 2:
        _check_drive_envelope(model, result, result.fraction_history, ref_terms, noise_terms, fraction)


def verify_plane_linear(model, result):
    _verify(model, result)


def verify_solid_linear(model, result):
    _verify(model, result)
