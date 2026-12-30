"""Exact reaction enclosure and coarse-field energy witness for the refined fan."""

from fractions import Fraction
from functools import lru_cache
from math import isfinite, isqrt, lcm


SCALE_DEN = 81920
EC = 30_000_000_000
NU = Fraction(1, 5)
T_NET = Fraction(49, 500)
ES = 210_000_000_000
AS = Fraction(3, 10000)
EA = 63_000_000
FY = 500_000_000
U = Fraction(1, 25000)
SHEAR_STIFFNESS = 2_450_000_000
LOT4_LOWER_N = Fraction(1460565, 100)
LOT4_UPPER_N = Fraction(1466505, 100)
D = 1 << 25
MICRO = 10**6
LOT6_LO_N = Fraction(14701740163, 10**6)
LOT6_HI_N = Fraction(14701740164, 10**6)
LOT6_RAW_STDOUT_SHA256 = "867398978527185a533c0727c3d308e6ede43f0799e64cc9670c03e1c5d3a086"
WITNESS_UPPER_TARGET_N = Fraction(14668460957, 10**6)


def _check_mesh(X, Y, P, T):
    if (X, Y, len(P), len(T)) != (65536, 12288, 9032, 17676):
        raise ValueError("unexpected fan dimensions")
    if any(type(c) is not int for p in P for c in p):
        raise TypeError("integer coordinates required")
    if any(type(i) is not int or not 0 <= i < len(P) for t in T for i in t):
        raise ValueError("invalid triangle index")


def _det(P, triangle):
    a, b, c = triangle
    (x, y), (r, s), (h, k) = P[a], P[b], P[c]
    det = (r - x) * (k - y) - (s - y) * (h - x)
    if det <= 0:
        raise ValueError("nonpositive triangle determinant")
    return det


def _driven(X, Y, x, y):
    return x == X and 3 * y >= 2 * Y


def _free_dofs(X, Y, P):
    for i, (x, y) in enumerate(P):
        if x != 0 and not _driven(X, Y, x, y):
            yield i, 0
        if (x, y) != (0, 0):
            yield i, 1


@lru_cache(maxsize=1)
def _paths(P, T):
    sides = {}
    adj = [[] for _ in T]
    incident = [[] for _ in P]
    det = []
    for i, (a, b, c) in enumerate(T):
        det.append(_det(P, T[i]))
        for m, n in ((a, b), (b, c), (c, a)):
            if (m, n) in sides:
                raise ValueError("duplicate directed edge")
            incident[m].append(i)
            if (n, m) in sides:
                j = sides[n, m]
                adj[i].append(j)
                adj[j].append(i)
            sides[m, n] = i

    origin = P.index((0, 0))
    root = min((m for m, n in sides if n == origin and P[m][0] == 0
                and P[m][1] > 0), key=lambda m: P[m][1], default=None)
    if root is None or (origin, root) in sides:
        raise ValueError("missing root edge")
    start = sides[root, origin]
    parent = [-2] * len(T)
    parent[start] = -1
    queue = [start]
    for i in queue:
        for j in adj[i]:
            if parent[j] == -2:
                parent[j] = i
                queue.append(j)
    if len(queue) != len(T):
        raise ValueError("disconnected triangle graph")

    def path_cost(j, x, y):
        cost = 0
        while j != -1:
            d2 = max((P[v][0] - x)**2 + (P[v][1] - y)**2 for v in T[j])
            term = (16 * d2 + det[j] - 1) // det[j]
            assert term * det[j] >= 16 * d2
            cost += term
            j = parent[j]
        return cost

    weights = []
    for n, (x, y) in enumerate(P):
        best = min(path_cost(i, x, y) for i in incident[n])
        num = best * MICRO**2
        den = SHEAR_STIFFNESS
        k = isqrt((num + den - 1) // den)
        if k * k * den < num:
            k += 1
        assert k * k * den >= num
        weights.append(k)
    return start, tuple(weights)


def compute_path_weights(X, Y, P, T):
    """Bound each free displacement by its nodal weight times the energy norm."""
    _check_mesh(X, Y, P, T)
    start, weights = _paths(tuple(map(tuple, P)), tuple(map(tuple, T)))
    free = list(_free_dofs(X, Y, P))
    if len(free) != 17993:
        raise ValueError("unexpected count of free components")
    return dict(start_triangle=start, free_dofs=len(free), weights_micro=weights,
                max_weight_micro=max(weights),
                sum_weight_micro=sum(weights[i] for i, _ in free))


def _scalar(value):
    if type(value) not in (str, int, float, Fraction):
        raise TypeError("expected a displacement scalar")
    if isinstance(value, float) and not isfinite(value):
        raise ValueError("nonfinite displacement")
    try:
        return Fraction(value)
    except ZeroDivisionError as exc:
        raise ValueError("invalid displacement") from exc


def _field(P, u, v):
    if any(isinstance(z, (str, bytes)) or len(z) != len(P) for z in (u, v)):
        raise ValueError("expected one displacement pair per node")
    return list(map(_scalar, u)), list(map(_scalar, v))


def _bar_segments(Y, P):
    bar = sorted((i for i, (_, y) in enumerate(P) if 2*y == Y),
                 key=lambda i: P[i][0])
    if len(bar) != 143:
        raise ValueError("expected 142 bar segments")
    for a, b in zip(bar, bar[1:]):
        length = P[b][0] - P[a][0]
        if length <= 0 or D % length:
            raise ValueError("invalid bar segment length")
        yield a, b, length


def _integer_forces(Y, P, T, u, v):
    """Apply D times the physical stiffness matrix to an integer field."""
    fx, fy = [0] * len(P), [0] * len(P)
    for t in T:
        det = _det(P, t)
        if D % det:
            raise ValueError("unexpected determinant divisor")
        a, b, c = t
        (xa, ya), (xb, yb), (xc, yc) = P[a], P[b], P[c]
        dx = (yb - yc, yc - ya, ya - yb)
        dy = (xc - xb, xa - xc, xb - xa)
        ex = ey = g = 0
        for i, h, k in zip(t, dx, dy):
            ex += u[i] * h
            ey += v[i] * k
            g += u[i] * k + v[i] * h
        factor = 61_250_000 * (D // det)
        for i, h, k in zip(t, dx, dy):
            fx[i] += factor * ((25 * ex + 5 * ey) * h + 10 * g * k)
            fy[i] += factor * ((25 * ey + 5 * ex) * k + 10 * g * h)

    for a, b, length in _bar_segments(Y, P):
        strain = SCALE_DEN * (D // length) * (u[b] - u[a])
        fx[a] -= EA * strain
        fx[b] += EA * strain

    moment = sum(x * fy[i] - y * fx[i] for i, (x, y) in enumerate(P))
    if sum(fx) or sum(fy) or moment:
        raise ArithmeticError("global equilibrium failed")
    return fx, fy


def assemble_refined_exact(X, Y, P, T, u, v):
    """Return ideal nodal forces, work and bar stresses for any trial field."""
    _check_mesh(X, Y, P, T)
    u, v = _field(P, u, v)
    W = lcm(*(z.denominator for field in (u, v) for z in field))
    u, v = ([z.numerator * (W // z.denominator) for z in field] for field in (u, v))
    fx, fy = _integer_forces(Y, P, T, u, v)
    stresses = [Fraction(ES * SCALE_DEN * (u[b] - u[a]), length * W)
                for a, b, length in _bar_segments(Y, P)]
    work = sum(fx[i]*u[i] + fy[i]*v[i] for i in range(len(P)))
    driven = sum(fx[i] for i, (x, y) in enumerate(P) if _driven(X, Y, x, y))
    return dict(Fx=[Fraction(f, D * W) for f in fx],
                Fy=[Fraction(f, D * W) for f in fy],
                work=Fraction(work, D * W**2), driven_x=Fraction(driven, D * W),
                sigma_s=stresses, max_abs_steel_stress_Pa=max(map(abs, stresses)))


def evaluate_decision(lo, hi, L=LOT4_LOWER_N, H=LOT4_UPPER_N):
    """Apply the Lot 4 conformity and one-percent tests independently."""
    if any(type(x) not in (int, Fraction) for x in (lo, hi, L, H)):
        raise TypeError("exact interval endpoints required")
    if lo > hi or not 0 < L <= H:
        raise ValueError("invalid intervals")
    conformity = "contradiction" if hi < L else "undecided" if lo < L else "pass"
    if 100*lo >= 99*H and 100*hi <= 101*L:
        accuracy = "pass"
    elif 100*hi < 99*L or 100*lo > 101*H:
        accuracy = "fail"
    else:
        accuracy = "undecided"
    if conformity == "contradiction":
        verdict = "contradiction"
    elif conformity == accuracy == "pass":
        verdict = "conditional_pass"
    elif accuracy == "fail":
        verdict = "fail"
    else:
        verdict = "undecided"
    return dict(conformity=conformity, accuracy=accuracy, verdict=verdict)


def _outward(value, upper):
    scaled = value * MICRO
    units = -(-scaled // 1) if upper else scaled // 1
    whole, part = divmod(abs(units), MICRO)
    return f"{'-' if units < 0 else ''}{whole}.{part:06d}"


def enclose_raw_displacements(X, Y, P, T, raw_u, raw_v, *, weights_micro=None):
    """Enclose the signed discrete reaction using a kinematically admissible field."""
    _check_mesh(X, Y, P, T)
    u, v = _field(P, raw_u, raw_v)
    adjusted = False
    for i, (x, y) in enumerate(P):
        if x == 0 and u[i] != 0:
            raise ValueError("shifted horizontal support")
        if (x, y) == (0, 0) and v[i] != 0:
            raise ValueError("shifted vertical support")
        if _driven(X, Y, x, y):
            if u[i] not in (U, Fraction(float(U))):
                raise ValueError("unexpected driven displacement")
            adjusted |= u[i] != U
            u[i] = U

    certified = compute_path_weights(X, Y, P, T)["weights_micro"]
    if weights_micro is None:
        weights_micro = certified
    else:
        weights_micro = tuple(weights_micro)
        if len(weights_micro) != len(P) or any(
            type(w) is not int or w < minimum
            for w, minimum in zip(weights_micro, certified)
        ):
            raise ValueError("uncertified path weights")

    result = assemble_refined_exact(X, Y, P, T, u, v)
    forces = result["Fx"], result["Fy"]
    work = result["work"]
    err = peak = Fraction(0)
    for i, component in _free_dofs(X, Y, P):
        residual = abs(forces[component][i])
        peak = max(peak, residual)
        err += Fraction(weights_micro[i], MICRO) * residual
    Q, B = work / U, err**2 / U
    lo, hi = Q - B, Q
    stress = result["max_abs_steel_stress_Pa"]
    return dict(Q=Q, B=B, lo=lo, hi=hi,
                lo_outward=_outward(lo, False), hi_outward=_outward(hi, True),
                driven_x_ideal=result["driven_x"], work_J=work, energy_J=work / 2,
                max_free_residual_N=peak, max_abs_steel_stress_MPa=stress / MICRO,
                steel_elastic=stress < FY, drive_adjusted=adjusted,
                decision=evaluate_decision(lo, hi, LOT4_LOWER_N, LOT4_UPPER_N))


def _dot(left, right):
    return sum(x * y for a, b in zip(left, right) for x, y in zip(a, b))


def _leg_work(Y, P, T, u, v):
    """Compute D times the quadratic form from directional differences."""
    total = 0
    for i, j, k in T:
        for _ in range(3):
            ax, ay = P[j][0] - P[i][0], P[j][1] - P[i][1]
            bx, by = P[k][0] - P[i][0], P[k][1] - P[i][1]
            if ax * bx + ay * by == 0:
                break
            i, j, k = j, k, i
        else:
            raise ValueError("triangle has no right angle")
        length2 = ax**2 + ay**2
        if not length2 or length2 != bx**2 + by**2 or D % length2:
            raise ValueError("invalid orthogonal legs")
        du_a, du_b = u[j] - u[i], u[k] - u[i]
        dv_a, dv_b = v[j] - v[i], v[k] - v[i]
        ex = ax * du_a + bx * du_b
        ey = ay * dv_a + by * dv_b
        g = ay * du_a + by * du_b + ax * dv_a + bx * dv_b
        total += (D // length2) * 61_250_000 * (
            25 * (ex**2 + ey**2) + 10 * (ex * ey + g**2))
    for a, b, length in _bar_segments(Y, P):
        total += D * EA * SCALE_DEN * (u[b] - u[a])**2 // length
    return total


def _check_boundary(X, Y, P, u, v, drive):
    if tuple(P[0]) != (0, 0) or v[0]:
        raise ValueError("invalid vertical support")
    for i, (x, y) in enumerate(P):
        if x == 0 and u[i]:
            raise ValueError("shifted horizontal support")
        if _driven(X, Y, x, y) and u[i] != drive:
            raise ValueError("unexpected driven displacement")


def verify_coarse_energy_witness(X, Y, P, T, n_coarse, midpoint_parents,
                                 coarse_u_str, coarse_v_str, *, check_lot6_range=True):
    """Prolong the coarse field and minimize work along one admissible direction."""
    _check_mesh(X, Y, P, T)
    if (len(coarse_u_str) != n_coarse or len(coarse_v_str) != n_coarse
            or n_coarse + len(midpoint_parents) != len(P)):
        raise ValueError("inconsistent coarse field or midpoint count")
    S = 10**48
    Uden = U.denominator
    z = [], []
    for component, values in enumerate((coarse_u_str, coarse_v_str)):
        for i, s in enumerate(values):
            if not isinstance(s, str):
                raise TypeError("expected decimal displacement strings")
            value = Fraction(s)
            if component == 0 and _driven(X, Y, *P[i]):
                if float(value) != float(U):
                    raise ValueError("unexpected coarse drive")
                value = U
            scaled = value * S * Uden
            if scaled.denominator != 1:
                raise ValueError("coarse value exceeds exact scale")
            z[component].append(scaled.numerator)

    for k, (i, j) in enumerate(midpoint_parents):
        if not (0 <= i < n_coarse and 0 <= j < n_coarse and i != j):
            raise ValueError("invalid midpoint parents")
        if any(2 * P[n_coarse + k][d] != P[i][d] + P[j][d] for d in (0, 1)):
            raise ValueError("incorrect midpoint coordinates")
        for field in z:
            pair = field[i] + field[j]
            if pair % 2:
                raise ArithmeticError("nonintegral midpoint")
            field.append(pair // 2)
    _check_boundary(X, Y, P, *z, S)

    F = _integer_forces(Y, P, T, *z)
    q = _dot(z, F)
    den = D * S**2 * Uden
    prolonged = Fraction(q, den)
    if check_lot6_range and not LOT6_LO_N <= prolonged <= LOT6_HI_N:
        raise ValueError("prolonged reaction outside Lot 6 interval")

    a = [0] * len(P), [0] * len(P)
    for i, component in _free_dofs(X, Y, P):
        if i >= n_coarse and P[i][1] != Y // 2:
            a[component][i] = F[component][i]
    G = _integer_forces(Y, P, T, *a)
    m, h = _dot(a, F), _dot(a, G)
    if _dot(z, G) != m or m <= 0 or h <= 0:
        raise ArithmeticError("invalid witness direction or stiffness symmetry")
    trial = q * h - m**2
    upper = Fraction(trial, h * den)
    z_trial = tuple([h * x - m * y for x, y in zip(field, direction)]
                    for field, direction in zip(z, a))
    _check_boundary(X, Y, P, *z_trial, S * h)
    q2 = _leg_work(Y, P, T, *z_trial)
    if q2 != h * trial:
        raise ArithmeticError("orthogonal-leg energy mismatch")

    gain = LOT6_LO_N - upper
    printed = _outward(upper, True)
    return dict(prolonged_Q_N=prolonged, witness_upper_N=upper,
                witness_upper_outward=printed, gain_vs_lot6_lo_N=gain,
                gain_vs_lot6_lo_outward=_outward(gain, False),
                orthogonal_legs_exact_match=True,
                matches_target_14668_460957=printed == "14668.460957")
