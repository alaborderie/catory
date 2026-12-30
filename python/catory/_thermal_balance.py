"""Independent steady heat balance evaluated directly on T3/T4 output fields."""

import math
import sys
from collections import defaultdict
from fractions import Fraction
from itertools import combinations

from .errors import OutputError


_ROUND = 64 * sys.float_info.epsilon
_ACCEPT = 1e-6
_SOLVER_ACCEPT = 1e-8


def _exact_sum(values):
    """Retry a reusable sequence exactly if partial sums exceed binary64."""
    try:
        return math.fsum(values)
    except OverflowError:
        return float(sum(map(Fraction, values), Fraction()))


def _product(*factors, exponent=0):
    """Combine dimensional factors before rounding to the physical f64 range."""
    value = 1.0
    for factor in factors:
        mantissa, shift = math.frexp(factor)
        value *= mantissa
        exponent += shift
    return math.ldexp(value, exponent)


def _check(label, got, expected, floor=0.0, relative=1e-8):
    tolerance = relative * max(abs(got), abs(expected)) + floor
    if not (math.isfinite(tolerance) and abs(got - expected) <= tolerance):
        raise OutputError(f"thermal {label} {got!r} disagrees with expected {expected!r}")


def _cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def _edges(points, nodes):
    origin = points[nodes[0]]
    edges = [tuple(x - y for x, y in zip(points[i], origin)) for i in nodes[1:]]
    size = max(abs(x) for edge in edges for x in edge)
    if not (0 < size < math.inf):
        raise OutputError(f"invalid thermal geometry at nodes {nodes}")
    return size, [tuple(x / size for x in edge) for edge in edges]


def _simplex(points, nodes):
    size, edges = _edges(points, nodes)
    d = len(edges)
    if d == 2:
        (a, b), (c, e) = edges
        cofactors = [(e, -c), (-b, a)]
    else:
        a, b, c = edges
        cofactors = [_cross(b, c), _cross(c, a), _cross(a, b)]
    det = math.fsum(x*y for x, y in zip(edges[0], cofactors[0]))
    if not det:
        raise OutputError(f"degenerate thermal element at nodes {nodes}")
    gradients = [tuple(x / det for x in row) for row in cofactors]
    gradients.insert(0, tuple(-math.fsum(col) for col in zip(*gradients)))
    return size, abs(det) / math.factorial(d), gradients, abs(det)


def _facet(points, nodes):
    size, edges = _edges(points, nodes)
    if len(nodes) == 2:
        return math.hypot(*edges[0]), size
    return math.hypot(*_cross(*edges)) / 2, size, size


def _exact_gradient_grid(points, nodes, det):
    # Sufficient, not necessary. Normalized coordinates on the 2^-10 grid
    # yield 2x2 minors with at most 22 bits, and determinants with at most
    # 34 bits. Division by a power of two preserves exactness. Even summing
    # three gradients at the origin leaves <= 24 bits per numerator, so
    # all products and their sum fit binary64, also for a fused multiply-add.
    if math.frexp(det)[0] != 0.5:
        return False
    _, edges = _edges(points, nodes)
    return all((x * 1024).is_integer() for edge in edges for x in edge)


def _couplings(model, geometry, thickness):
    terms = defaultdict(list)
    scales = defaultdict(list)
    possible_edges = set()
    for e, nodes in enumerate(model.mesh.cells):
        size, measure, gradients, det = geometry[e]
        k = model._materials.get(e, model).conductivity
        factors = (k, thickness, measure) + (size,) * (model.mesh.dim - 2)
        norms = [math.hypot(*g) for g in gradients]
        exact_grid = None
        for a, b in combinations(range(len(nodes)), 2):
            i, j = nodes[a], nodes[b]
            edge = min(i, j), max(i, j)
            products = [x * y for x, y in zip(gradients[a], gradients[b])]
            dot = math.fsum(products)
            if dot:
                possible_edges.add(edge)
            elif any(products):
                if exact_grid is None:
                    exact_grid = _exact_gradient_grid(model.mesh.points, nodes, det)
                if not exact_grid:
                    possible_edges.add(edge)
            terms[edge].append(_product(*factors, dot))
            scales[edge].append(_product(*factors, norms[a] * norms[b]))

    # Keep all mesh edges for part-level noise bounds; keep edges with any
    # possibly nonzero element dot product for CG merged-component bounds
    # (isolating proven zeros while preserving uncertain or inter-element
    # cancellations); keep only assembled nonzero entries for free-row coupling
    # and RHS.
    coupled = {}
    for edge, values in terms.items():
        entry = _exact_sum(values)
        if abs(entry) > 1e-14 * math.fsum(scales[edge]):
            coupled[edge] = entry
    return list(terms), possible_edges, coupled


def _references(count, edges, films, fixed, *, cross_fixed):
    neighbours = [[] for _ in range(count)]
    ambient = defaultdict(list)
    for i, j in edges:
        neighbours[i].append(j)
        neighbours[j].append(i)
    for nodes, _, air in films:
        for i, j in combinations(nodes, 2):
            neighbours[i].append(j)
            neighbours[j].append(i)
        for i in nodes:
            ambient[i].append(air)

    component = [None] * count
    reference = [0.0] * count
    span = [(0.0, 0)] * count
    for root in range(count):
        if component[root] is not None or (not cross_fixed and root in fixed):
            continue
        members = [root]
        component[root] = root
        bounds = []
        for i in members:
            bounds.extend(ambient.get(i, ()))
            if i in fixed:
                bounds.append(fixed[i])
            for j in neighbours[i]:
                if not cross_fixed and j in fixed:
                    bounds.append(fixed[j])
                elif component[j] is None:
                    component[j] = root
                    members.append(j)
        if bounds:
            low, high = min(bounds), max(bounds)
            # Symmetric bounds can cancel in the shift but still cause roundoff.
            ref = max(map(abs, bounds)) if cross_fixed else 0.5 * low + 0.5 * high
            width = high - low
            # Keep an exponent if subtraction overflows. Do not halve
            # ordinary widths, which can include subnormals.
            width = (width, 0) if math.isfinite(width) else (high * 0.5 - low * 0.5, 1)
            for i in members:
                reference[i] = ref
                span[i] = width
    return component, reference, span


def _gradient(values, weights, ref, max_weight, det):
    # Blood solves for T - ref. Even a printed zero can carry offset error.
    exponent = math.frexp(max(ref, *map(abs, values)))[1]
    scaled = [math.ldexp(t, -exponent) for t in values]
    offset = math.ldexp(ref, -exponent)
    active = [(t, w) for t, w in zip(scaled, weights) if w]
    candidates = []
    for reference, _ in active:
        terms = [(t - reference) * w for t, w in active]
        candidates.append((math.fsum(map(abs, terms)), math.fsum(terms)))
    gradient = min(candidates)[1]
    # Weight cancellation can round a coefficient to zero. A nearly singular
    # determinant also amplifies relative error in the whole gradient.
    noise = _ROUND * (math.fsum(max(abs(t), offset) * abs(w) for t, w in active)
                      + max_weight * (max(scaled) - min(scaled))
                      + abs(gradient) * max(0.0, 1 / det - 1))
    return gradient, noise, exponent


class _Rows:
    """Local residual terms, rounding allowances and reduced free right-hand side."""

    def __init__(self, count, fixed):
        self.fixed = fixed
        self.terms = [[] for _ in range(count)]
        self.noise = [[] for _ in range(count)]
        self.rhs = [[] for _ in range(count)]
        self.fixed_coupling = [[] for _ in range(count)]

    def finalize_references(self, edges, maybe_coupled, couplings, films):
        count = len(self.terms)
        self.component, self.reference, _ = _references(
            count, couplings, films, self.fixed, cross_fixed=False)
        # Blood can retain tiny or cancelled couplings discarded by _couplings
        # and shift the merged free component by a single midpoint. Exclude
        # only proven zeros; ambiguous cancellations stay connected and film
        # edges are added independently by _references.
        self.merged_component, _, self.merged_span = _references(
            count, maybe_coupled, films, self.fixed, cross_fixed=False)
        _, self.noise_reference, _ = _references(
            count, edges, films, self.fixed, cross_fixed=True)
        for (i, j), entry in couplings.items():
            if i in self.fixed:
                i, j = j, i
            if i not in self.fixed and j in self.fixed:
                self.rhs[i].append(-entry * (self.fixed[j] - self.reference[i]))
                self.fixed_coupling[i].append(abs(entry))

    def add(self, i, term, rhs, noise=0.0):
        self.terms[i].append(term)
        self.rhs[i].append(rhs)
        self.noise[i].append(noise + _ROUND * abs(term))

    def check(self, reaction, reported_residual):
        components = defaultdict(list)
        merged_terms = defaultdict(list)
        for i, terms in enumerate(self.terms):
            weak = _exact_sum(terms)
            floor = math.fsum(self.noise[i])
            _check(f"reaction at node {i}", reaction[i], weak, floor)
            if i not in self.fixed:
                node_rhs = _exact_sum(self.rhs[i])
                # Scale before multiplying or taking norms: a finite tolerance
                # does not require the unscaled product to fit binary64.
                width, power = self.merged_span[i]
                shift_rhs = math.fsum(_product(_SOLVER_ACCEPT, width, value, exponent=power)
                                      for value in self.fixed_coupling[i])
                merged_terms[self.merged_component[i]].append(
                    _SOLVER_ACCEPT * abs(node_rhs) + shift_rhs)
                components[self.component[i]].append((
                    node_rhs, max(0.0, abs(weak) - floor),
                    max(0.0, abs(reaction[i]) - floor), floor))
        merged_rhs = {m: math.hypot(*terms) for m, terms in merged_terms.items()}
        max_allowed = _ACCEPT
        unbounded = False
        for root, rows in components.items():
            rhs, weak, reported, floor_norm = (math.hypot(*column) for column in zip(*rows))
            solver_allowance = merged_rhs[self.merged_component[root]]
            local = _ACCEPT * rhs if math.isfinite(rhs) else math.hypot(
                *(_ACCEPT * row[0] for row in rows))
            limit = local + solver_allowance
            if not math.isfinite(limit) or max(weak, reported) > limit:
                raise OutputError(f"excessive thermal free residual in component of node {root}")
            # A ratio of two rounding errors need not be small, even for
            # a field that passes the independent physical check above.
            if floor_norm > 0.0 and rhs <= floor_norm:
                unbounded = True
            elif rhs > 0.0:
                max_allowed = max(max_allowed, floor_norm / rhs)
        if not unbounded and not (0.0 <= reported_residual <= max_allowed):
            raise OutputError(f"invalid thermal solver residual {reported_residual!r}")


def _element(model, result, rows, e, nodes, thickness, density, geometry):
    d = model.mesh.dim
    size, measure, gradients, det = geometry
    k = model._materials.get(e, model).conductivity
    power = _product(density, thickness, measure, *([size] * d))
    temperatures = [result.temperature[i] for i in nodes]
    ref = max(rows.noise_reference[i] for i in nodes)
    max_weight = max(abs(w) for g in gradients for w in g)
    # The normalized gradients consume two powers of length in the weak form.
    factors = (k, thickness, measure) + (size,) * (d - 2)
    length, shift = math.frexp(size)
    for axis, weights in enumerate(zip(*gradients)):
        gradient, noise, exponent = _gradient(temperatures, weights, ref, max_weight, det)
        flux = _product(-k, gradient, 1 / length, exponent=exponent - shift)
        floor = _product(k, noise, 1 / length, exponent=exponent - shift)
        _check(f"Fourier flux at element {e}, axis {axis}", result.flux[e][axis], flux, floor)
        for i, w in zip(nodes, weights):
            term = _product(*factors, w, gradient, exponent=exponent)
            error = _product(*factors, abs(w) * noise + _ROUND * max_weight * abs(gradient),
                             exponent=exponent)
            rows.add(i, term, 0.0, error)
    for i in nodes:
        rows.add(i, -power / (d + 1), power / (d + 1))
    return power


def _film(model, result, rows, nodes, thickness, h, ambient):
    d = len(nodes)
    factors = (h, thickness, *_facet(model.mesh.points, nodes))
    values = [result.temperature[i] for i in nodes]
    ref = next((rows.reference[i] for i in nodes if i not in rows.fixed), 0.0)
    magnitude = max(abs(ambient), abs(ref), *map(abs, values))
    exponent = math.frexp(magnitude)[1]
    air = math.ldexp(ambient, -exponent)
    excess = [math.ldexp(t, -exponent) - air for t in values]
    total = math.fsum(excess)
    noise_scale = max(magnitude, *(rows.noise_reference[i] for i in nodes))
    noise = _product(*factors, _ROUND, noise_scale)
    air_rel = ambient - ref
    fixed_rel = [rows.fixed[i] - ref for i in nodes if i in rows.fixed]
    rhs_mag = max(abs(air_rel), *(map(abs, fixed_rel) if fixed_rel else (0.0,)))
    rhs_exp = math.frexp(rhs_mag)[1]
    air_rhs = math.ldexp(air_rel, -rhs_exp)
    fixed_rhs = math.fsum(math.ldexp(v, -rhs_exp) for v in fixed_rel)
    for i, delta in zip(nodes, excess):
        term = _product(*factors, 1 / (d * (d + 1)), total + delta, exponent=exponent)
        rhs = 0.0
        if i not in rows.fixed:
            rhs = _product(*factors, 1 / d, air_rhs - fixed_rhs / (d + 1), exponent=rhs_exp)
            rows.fixed_coupling[i].append(_product(*factors, 1 / d))
        rows.add(i, term, rhs, noise / d)
    return _product(*factors, -1 / d, total, exponent=exponent), noise


def _verify(model, result):
    if not (math.isfinite(result.residual) and result.residual >= 0.0):
        raise OutputError(f"invalid thermal solver residual {result.residual!r}")
    for i, value in model._temperatures.items():
        if result.temperature[i] != value:
            raise OutputError(f"thermal prescribed temperature at node {i} "
                              f"{result.temperature[i]!r} disagrees with expected {value!r}")

    sources, fluxes, films = defaultdict(list), defaultdict(list), []
    for statement in model._heat:
        kind, *args = statement.split()
        if kind == "source":
            sources[int(args[0]) - 1].append(float(args[1]))
        else:
            nodes = tuple(sorted(int(x) - 1 for x in args[:model.mesh.dim]))
            if kind == "flux":
                fluxes[nodes].append(float(args[-1]))
            else:
                films.append((nodes, float(args[-2]), float(args[-1])))

    mesh = model.mesh
    thickness = model.thickness if mesh.dim == 2 else 1.0
    rows = _Rows(len(mesh.points), model._temperatures)
    geometry = [_simplex(mesh.points, nodes) for nodes in mesh.cells]
    edges, maybe_coupled, couplings = _couplings(model, geometry, thickness)
    rows.finalize_references(edges, maybe_coupled, couplings, films)
    generation = [_element(model, result, rows, e, nodes, thickness,
                           _exact_sum(sources.get(e, ())), geometry[e])
                  for e, nodes in enumerate(mesh.cells)]
    neumann = []
    for nodes, densities in fluxes.items():
        power = _product(_exact_sum(densities), thickness, *_facet(mesh.points, nodes))
        neumann.append(power)
        for i in nodes:
            rows.add(i, -power / mesh.dim, power / mesh.dim)
    convection, errors = [], []
    for nodes, h, ambient in films:
        power, error = _film(model, result, rows, nodes, thickness, h, ambient)
        convection.append(power)
        errors.append(error)

    energy = result.energy
    reactions = [result.reaction[i] for i in model._temperatures]
    # Scale before summing magnitudes so cancelling powers can exceed the
    # binary64 range in absolute sum without overflowing the tolerance.
    source_error, flux_error, reaction_error = (
        math.fsum(_ROUND * abs(v) for v in terms) for terms in (generation, neumann, reactions))
    _check("source_W", energy["source_W"], _exact_sum(generation), source_error)
    if model._convection_facets:
        _check("neumann_flux_W", result.convection.neumann_flux_W, _exact_sum(neumann),
               flux_error)
        _check("convection heat_W", result.convection.heat_W, _exact_sum(convection),
               math.fsum(errors))
    _check("boundary_flux_W", energy["boundary_flux_W"], _exact_sum(neumann + convection),
           flux_error + math.fsum(errors))
    _check("reaction_W", energy["reaction_W"], _exact_sum(reactions), reaction_error)
    rows.check(result.reaction, result.residual)
    allowance = math.fsum(_ACCEPT * abs(v) for terms in (generation, neumann, reactions, convection)
                          for v in terms)
    noise = math.fsum(math.fsum(row) for row in rows.noise)
    if abs(energy["imbalance_W"]) > allowance + noise:
        raise OutputError(f"open thermal energy balance: {energy['imbalance_W']!r} W")


def verify_steady_thermal(model, result):
    try:
        _verify(model, result)
    except ArithmeticError as exc:
        raise OutputError(f"thermal balance outside numeric range: {exc}") from exc
