"""Model-aware physical verification of transient thermal results.

Checks every time step of a `ThermalTransientResult` against the defining
`ThermalModel` without building dense matrices (O(N + E + F) per step):
- prescribed Dirichlet temperatures (tight ULP tolerance, even at 1e9 K);
- element Fourier heat flux q = -k grad T;
- global source_W, neumann_flux_W, convection.heat_W, storage_W, reaction_W;
- per-node weak-form equilibrium with consistent heat capacity matrix M and
  history T^{k-1}, on both prescribed (reaction) and free (residual) nodes.

Temperature differences are used throughout so large common offsets (e.g. 1e9 K)
and stiff small time steps (M/dt >> K) stay well scaled. Sources and fluxes on
the same element or facet are summed exactly before computing scales, matching
the Blood solver. Any non-finite scale or tolerance raises `OutputError`.
"""

import math
import sys

from .errors import OutputError

_EPS = sys.float_info.epsilon
_DIRICHLET_REL = 16.0 * _EPS
_FLUX_REL = 1e-5
_POWER_REL = 1e-5
_NODAL_REL = 1e-5
_GLOBAL_SOLVER_REL = 5e-8
_PRINT_NOISE = 256.0 * _EPS


def _safe_fsum(values):
    try:
        total = math.fsum(values)
    except (OverflowError, ValueError) as exc:
        raise OutputError("transient balance sum overflows or is undefined in f64") from exc
    if not math.isfinite(total):
        raise OutputError("transient balance sum is not finite")
    return total


def _safe_l2(values):
    top = 0.0
    for x in values:
        ax = abs(x)
        if not math.isfinite(ax):
            raise OutputError("transient balance norm is not finite")
        if ax > top:
            top = ax
    if top == 0.0:
        return 0.0
    scale = math.ldexp(1.0, min(1022, -math.frexp(top)[1]))
    s2 = _safe_fsum((x * scale) ** 2 for x in values)
    out = math.sqrt(s2) / scale
    if not math.isfinite(out):
        raise OutputError("transient balance norm overflows f64")
    return out


def _check_close(got, want, tol, message):
    if not (math.isfinite(got) and math.isfinite(want) and math.isfinite(tol)):
        raise OutputError(f"{message} (non-finite balance term or tolerance)")
    if abs(got - want) > tol:
        raise OutputError(message)


def _simplex_geometry(points, cell, dim, thickness):
    """Returns (volume, grad_N_list, grad_norm_max) for a T3 or T4 simplex."""
    p0 = points[cell[0]]
    edges = [[points[cell[i + 1]][a] - p0[a] for a in range(dim)] for i in range(dim)]
    size = max(abs(v) for row in edges for v in row)
    if not (size > 0.0 and math.isfinite(size)):
        raise OutputError(f"degenerate simplex {cell!r} while verifying transient balance")
    e = [[v / size for v in row] for row in edges]
    if dim == 2:
        e0 = (e[0][0], e[0][1], 0.0)
        e1 = (e[1][0], e[1][1], 0.0)
        e2 = (0.0, 0.0, 1.0)
    else:
        e0 = (e[0][0], e[0][1], e[0][2])
        e1 = (e[1][0], e[1][1], e[1][2])
        e2 = (e[2][0], e[2][1], e[2][2])

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0])

    faces = (cross(e1, e2), cross(e2, e0), cross(e0, e1))
    det = e0[0] * faces[0][0] + e0[1] * faces[0][1] + e0[2] * faces[0][2]
    if det == 0.0 or not math.isfinite(det):
        raise OutputError(f"degenerate simplex {cell!r} while verifying transient balance")
    measure = abs(det) / (2.0 if dim == 2 else 6.0)
    volume = measure * (size * size * thickness if dim == 2 else size * size * size)
    if not (volume > 0.0 and math.isfinite(volume)):
        raise OutputError(f"non-finite simplex volume for {cell!r}")
    grads = [[0.0] * dim for _ in range(dim + 1)]
    for i in range(dim):
        for a in range(dim):
            g_ia = faces[i][a] / (det * size)
            if not math.isfinite(g_ia):
                raise OutputError(f"non-finite shape gradient for {cell!r}")
            grads[i + 1][a] = g_ia
            grads[0][a] -= g_ia
    grad_max = max(math.hypot(*g) for g in grads)
    if not math.isfinite(grad_max):
        raise OutputError(f"non-finite shape gradient norm for {cell!r}")
    return volume, grads, grad_max


def _parse_model_loads(model, volumes, thickness):
    """Parses model._heat, summing same-element/same-facet densities first."""
    mesh = model.mesh
    dim = mesh.dim
    corners = dim + 1
    n_nodes = len(mesh.points)
    nodal_terms = [[] for _ in range(n_nodes)]
    source_by_elem = {}
    flux_by_facet = {}
    films = []

    for line in model._heat:
        parts = line.split()
        kind = parts[0]
        if kind == "source":
            elem = int(parts[1]) - 1
            source_by_elem.setdefault(elem, []).append(float(parts[2]))
        elif kind == "flux":
            nodes = tuple(sorted(int(v) - 1 for v in parts[1:1 + dim]))
            flux_by_facet.setdefault(nodes, []).append(float(parts[1 + dim]))
        elif kind == "convection":
            nodes = tuple(sorted(int(v) - 1 for v in parts[1:1 + dim]))
            h = float(parts[1 + dim])
            ambient = float(parts[2 + dim])
            conductance = h * mesh.measure(nodes) * thickness
            if not math.isfinite(conductance):
                raise OutputError("convection conductance overflows f64 during verification")
            films.append((nodes, conductance, ambient))

    source_terms = []
    for elem, densities in source_by_elem.items():
        net_q = _safe_fsum(densities)
        if net_q == 0.0:
            continue
        share = net_q * volumes[elem] / corners
        if not math.isfinite(share):
            raise OutputError(f"source power on element {elem} overflows f64")
        for node in mesh.cells[elem]:
            nodal_terms[node].append(share)
            source_terms.append(share)

    neumann_terms = []
    for nodes, densities in flux_by_facet.items():
        net_q = _safe_fsum(densities)
        if net_q == 0.0:
            continue
        area = mesh.measure(nodes) * thickness
        share = net_q * area / dim
        if not math.isfinite(share):
            raise OutputError(f"flux power on facet {nodes!r} overflows f64")
        for node in nodes:
            nodal_terms[node].append(share)
            neumann_terms.append(share)

    return nodal_terms, source_terms, neumann_terms, films


def _element_grad_t(cell, grads, temps, dim):
    """Computes grad T on a simplex from differences to the best reference corner."""
    corners = dim + 1
    grad_t = [0.0] * dim
    grad_terms = [0.0] * dim
    for a in range(dim):
        best_sum = 0.0
        best_size = math.inf
        for r in range(corners):
            if grads[r][a] == 0.0:
                continue
            tr = temps[cell[r]]
            s = 0.0
            mag = 0.0
            for i in range(corners):
                g = grads[i][a]
                if g == 0.0:
                    continue
                term = (temps[cell[i]] - tr) * g
                s += term
                mag += abs(term)
            if mag < best_size:
                best_size = mag
                best_sum = s
        grad_t[a] = best_sum
        grad_terms[a] = best_size
    return grad_t, grad_terms


def _free_groups(cells, free_nodes):
    """Topological free-node components after eliminating prescribed nodes.

    All mass, conduction and Robin couplings are local to a simplex, so
    Dirichlet separators split independent components cleanly. Rare exact
    numerical cancellation of an off-diagonal entry (M/dt + K_cond + K_R == 0)
    can split a component further in the solver; keeping the topological union
    here is strictly conservative against false rejections.
    """
    parent = {node: node for node in free_nodes}
    sizes = dict.fromkeys(free_nodes, 1)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for cell in cells:
        a = None
        for node in cell:
            if node not in parent:
                continue
            b = root(node)
            if a is None:
                a = b
            elif a != b:
                if sizes[a] < sizes[b]:
                    a, b = b, a
                parent[b] = a
                sizes[a] += sizes[b]
    groups = {}
    for i in free_nodes:
        groups.setdefault(root(i), []).append(i)
    return tuple(groups.values())


def verify_transient(model, result):
    """Verifies physical consistency of every step of `result` against `model`."""
    mesh = model.mesh
    dim = mesh.dim
    corners = dim + 1
    n_nodes = len(mesh.points)
    thickness = 1.0 if dim == 3 else model.thickness
    dt = result.dt_s

    if model._capacity is None or len(model._initial_temperatures) != n_nodes:
        raise OutputError("cannot verify transient balance: incomplete transient model definition")

    geoms = [_simplex_geometry(mesh.points, cell, dim, thickness) for cell in mesh.cells]
    volumes = [g[0] for g in geoms]
    k_elems = [
        model._materials[e].conductivity if e in model._materials else model.conductivity
        for e in range(len(mesh.cells))
    ]
    cv_elems = [
        model._cell_capacity[e] if e in model._cell_capacity else model._capacity
        for e in range(len(mesh.cells))
    ]
    nodal_load_terms, source_terms, neumann_terms, films = _parse_model_loads(
        model, volumes, thickness)
    expected_source = _safe_fsum(source_terms)
    source_scale = _safe_fsum(abs(x) for x in source_terms)
    expected_neumann = _safe_fsum(neumann_terms)
    neumann_scale = _safe_fsum(abs(x) for x in neumann_terms)
    nodal_load_abs = [_safe_fsum(abs(x) for x in terms) for terms in nodal_load_terms]

    prev_t = [model._initial_temperatures[i] for i in range(n_nodes)]
    fixed_map = model._temperatures
    free_nodes = [i for i in range(n_nodes) if i not in fixed_map]
    groups = _free_groups(mesh.cells, free_nodes)
    mass_denom = float(corners * (corners + 1))
    robin_denom = float(dim * (dim + 1))

    for step in result.steps:
        temps = step.temperature
        reactions = step.reaction
        fluxes = step.flux
        energy = step.energy
        sid = step.step

        # 1. Prescribed Dirichlet temperatures (tight ULP tolerance).
        for node, target in fixed_map.items():
            tol = _DIRICHLET_REL * max(abs(target), abs(temps[node]), 1.0)
            _check_close(
                temps[node], target, tol,
                f"step {sid}: prescribed temperature at node {node} is "
                f"{temps[node]!r}, expected {target!r}")

        # 2. Global source_W and neumann_flux_W.
        s_tol = _POWER_REL * max(abs(expected_source), abs(energy["source_W"]), source_scale, 1e-300)
        _check_close(
            energy["source_W"], expected_source, s_tol,
            f"step {sid}: source_W {energy['source_W']!r} disagrees with "
            f"model sources {expected_source!r}")
        if step.convection is not None:
            got_n = step.convection.neumann_flux_W
            n_tol = _POWER_REL * max(abs(expected_neumann), abs(got_n), neumann_scale, 1e-300)
            _check_close(
                got_n, expected_neumann, n_tol,
                f"step {sid}: neumann_flux_W {got_n!r} disagrees with "
                f"model fluxes {expected_neumann!r}")
        else:
            got_b = energy["boundary_flux_W"]
            b_tol = _POWER_REL * max(abs(expected_neumann), abs(got_b), neumann_scale, 1e-300)
            _check_close(
                got_b, expected_neumann, b_tol,
                f"step {sid}: boundary_flux_W {got_b!r} disagrees with "
                f"model fluxes {expected_neumann!r}")

        # 3. Element Fourier flux, conduction, and consistent mass storage.
        nodal_terms = [[-x for x in nodal_load_terms[i]] for i in range(n_nodes)]
        nodal_scale = list(nodal_load_abs)
        nodal_noise = [0.0] * n_nodes
        # Incremental effective RHS on free DOFs: F_f - K_cond T_init +
        # K_R (T_amb - T_init) - (M_fp / dt) (T_p^k - T_p^{k-1}), where
        # T_init uses T_p^k on prescribed nodes and T_f^{k-1} on free nodes.
        initial = [fixed_map.get(i, prev_t[i]) for i in range(n_nodes)]
        rhs = [terms.copy() for terms in nodal_load_terms]
        storage_terms = []
        storage_scale_terms = []
        storage_noise_terms = []

        for e, cell in enumerate(mesh.cells):
            vol, grads, grad_max = geoms[e]
            ke = k_elems[e]
            cve = cv_elems[e]
            grad_t, grad_terms = _element_grad_t(cell, grads, temps, dim)
            max_t_cell = max(max(abs(temps[i]), abs(prev_t[i])) for i in cell)

            # Fourier law q = -k grad T.
            q_got = fluxes[e]
            for a in range(dim):
                q_want = -ke * grad_t[a]
                q_tol = (_FLUX_REL * max(abs(q_want), abs(q_got[a]), ke * grad_terms[a])
                         + _PRINT_NOISE * ke * grad_max * max_t_cell)
                _check_close(
                    q_got[a], q_want, q_tol,
                    f"step {sid}: element {e} flux component {a} is {q_got[a]!r}, "
                    f"expected {q_want!r} from Fourier law")

            # Conduction nodal vector K_cond^(e) T^k.
            cond_noise_e = vol * ke * grad_max * grad_max * max_t_cell
            for local_i, node in enumerate(cell):
                g_i = grads[local_i]
                c_val = vol * ke * sum(g_i[a] * grad_t[a] for a in range(dim))
                nodal_terms[node].append(c_val)
                nodal_scale[node] += abs(c_val) + vol * ke * sum(
                    abs(g_i[a]) * grad_terms[a] for a in range(dim))
                nodal_noise[node] += cond_noise_e

            # Consistent mass storage (M^(e) / dt) (T^k - T^{k-1}).
            dts = [temps[i] - prev_t[i] for i in cell]
            sum_dt = _safe_fsum(dts)
            m_rate = cve * vol / dt
            if not math.isfinite(m_rate):
                raise OutputError(f"step {sid}: element {e} mass rate cv*V/dt overflows f64")
            m_off = m_rate / mass_denom
            grad0, _ = _element_grad_t(cell, grads, initial, dim)
            fixed_mass = m_off * _safe_fsum(
                initial[i] - prev_t[i] for i in cell if i in fixed_map)
            m_noise_e = (m_rate / corners) * max_t_cell
            storage_terms.append((m_rate / corners) * sum_dt)
            storage_scale_terms.append((m_rate / corners) * sum(abs(x) for x in dts))
            storage_noise_terms.append(m_rate * max_t_cell)
            for local_i, node in enumerate(cell):
                m_val = m_off * (sum_dt + dts[local_i])
                if node not in fixed_map:
                    rhs[node].append(-fixed_mass)
                    rhs[node].append(-vol * ke * _safe_fsum(
                        grads[local_i][a] * grad0[a] for a in range(dim)))
                nodal_terms[node].append(m_val)
                nodal_scale[node] += m_off * (sum(abs(x) for x in dts) + abs(dts[local_i]))
                nodal_noise[node] += m_noise_e

        # 4. Robin convection facets.
        conv_terms = []
        conv_scale_terms = []
        conv_noise_terms = []
        for f_nodes, conductance, ambient in films:
            excess = [temps[i] - ambient for i in f_nodes]
            sum_ex = _safe_fsum(excess)
            max_t_f = max(abs(ambient), max(abs(temps[i]) for i in f_nodes))
            conv_terms.append(-(conductance / dim) * sum_ex)
            conv_scale_terms.append((conductance / dim) * sum(abs(x) for x in excess))
            conv_noise_terms.append(conductance * max_t_f)
            r_off = conductance / robin_denom
            prev_ex = _safe_fsum(initial[i] - ambient for i in f_nodes)
            r_noise = (conductance / dim) * max_t_f
            for local_i, node in enumerate(f_nodes):
                if node not in fixed_map:
                    rhs[node].append(-r_off * (prev_ex + (initial[node] - ambient)))
                r_val = r_off * (sum_ex + excess[local_i])
                nodal_terms[node].append(r_val)
                nodal_scale[node] += r_off * (sum(abs(x) for x in excess) + abs(excess[local_i]))
                nodal_noise[node] += r_noise

        if step.convection is not None:
            expected_conv = _safe_fsum(conv_terms)
            conv_scale = max(abs(expected_conv), abs(step.convection.heat_W),
                             _safe_fsum(conv_scale_terms))
            conv_tol = _POWER_REL * conv_scale + _PRINT_NOISE * _safe_fsum(conv_noise_terms)
            _check_close(
                step.convection.heat_W, expected_conv, conv_tol,
                f"step {sid}: convection heat_W {step.convection.heat_W!r} disagrees "
                f"with temperatures {expected_conv!r}")

        # 5. Global storage_W.
        expected_storage = _safe_fsum(storage_terms)
        storage_scale = max(abs(expected_storage), abs(energy["storage_W"]),
                            _safe_fsum(storage_scale_terms))
        storage_tol = _POWER_REL * storage_scale + _PRINT_NOISE * _safe_fsum(storage_noise_terms)
        _check_close(
            energy["storage_W"], expected_storage, storage_tol,
            f"step {sid}: storage_W {energy['storage_W']!r} disagrees with "
            f"consistent storage {expected_storage!r}")

        # 6. Local nodal weak-form equilibrium and nodal reactions.
        # Per-component incremental RHS norm matches fem.solve_with's stopping
        # criterion (ACCEPT = 1e-8) for both large dt (R1) and contrasted
        # disconnected or Dirichlet-separated components (R2), while keeping
        # local_tol strict on printed-vs-recomputed reactions.
        free_floor = [0.0] * n_nodes
        for group in groups:
            floor = _GLOBAL_SOLVER_REL * _safe_l2([_safe_fsum(rhs[n]) for n in group])
            for n in group:
                free_floor[n] = floor
        support_terms = []
        support_scale = 0.0
        support_noise = 0.0
        for node in range(n_nodes):
            expected_r = _safe_fsum(nodal_terms[node])
            got_r = reactions[node]
            scale = max(nodal_scale[node], abs(expected_r), abs(got_r))
            local_tol = _NODAL_REL * scale + _PRINT_NOISE * nodal_noise[node]
            if node in fixed_map:
                _check_close(
                    got_r, expected_r, local_tol,
                    f"step {sid}: prescribed node {node} reaction {got_r!r} "
                    f"disagrees with weak-form balance {expected_r!r}")
                support_terms.extend(nodal_terms[node])
                support_scale += scale
                support_noise += nodal_noise[node]
            else:
                free_tol = local_tol + free_floor[node]
                _check_close(
                    expected_r, 0.0, free_tol,
                    f"step {sid}: free node {node} violates local transient "
                    f"balance (residual {expected_r!r}, tol {free_tol!r})")
                _check_close(
                    got_r, expected_r, local_tol,
                    f"step {sid}: free node {node} reported residual {got_r!r} "
                    f"disagrees with weak-form residual {expected_r!r}")

        # 7. Global reaction_W against prescribed supports.
        expected_reaction = _safe_fsum(support_terms)
        r_tol = (_POWER_REL * max(abs(expected_reaction), abs(energy["reaction_W"]), support_scale)
                 + _PRINT_NOISE * support_noise)
        _check_close(
            energy["reaction_W"], expected_reaction, r_tol,
            f"step {sid}: reaction_W {energy['reaction_W']!r} disagrees with "
            f"prescribed support balance {expected_reaction!r}")

        prev_t = temps
