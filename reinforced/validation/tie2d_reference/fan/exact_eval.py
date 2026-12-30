"""Exact post-evaluation for the independently certified, ordered fan mesh.

Displacements are in metres. The enclosure concerns the linear discrete
reaction. Geometry, material and solver-output checks remain separate.
"""

from fractions import Fraction
from functools import lru_cache
from math import isfinite, isqrt, lcm


FAN_SHA256 = "15d0296dc4e5eb85533cafc257c609f579e03d3b034063ea61ce1932029ba7d8"
SCALE_DEN = 40960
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


def _check_mesh(X, Y, P, T):
    if (X, Y, len(P), len(T)) != (32768, 6144, 2307, 4419):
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

    start = sides.get((P.index((0, 512)), P.index((0, 0))))
    if start is None:
        raise ValueError("missing root edge")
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
    if len(free) != 4577:
        raise ValueError("unexpected count of free components")
    return dict(start=start, free_dofs=len(free), weights_micro=list(weights),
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


def assemble_fan_exact(X, Y, P, T, u_vals, v_vals):
    """Return ideal nodal forces, work and bar stresses for any trial field."""
    _check_mesh(X, Y, P, T)
    u, v = _field(P, u_vals, v_vals)
    W = lcm(*(z.denominator for field in (u, v) for z in field))
    u, v = ([z.numerator * (W // z.denominator) for z in field] for field in (u, v))
    # Accumulate forces with denominator D*W. The grid scale cancels
    # between concrete shape gradients and element areas.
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

    bar = sorted((i for i, (_, y) in enumerate(P) if 2*y == Y),
                 key=lambda i: P[i][0])
    if len(bar) != 72:
        raise ValueError("expected 71 bar segments")
    stresses = []
    for a, b in zip(bar, bar[1:]):
        length = P[b][0] - P[a][0]
        if length <= 0 or D % length:
            raise ValueError("invalid bar segment length")
        strain = SCALE_DEN * (D // length) * (u[b] - u[a])
        fx[a] -= EA * strain
        fx[b] += EA * strain
        stresses.append(Fraction(ES * strain, D * W))

    moment = sum(x * fy[i] - y * fx[i] for i, (x, y) in enumerate(P))
    if sum(fx) or sum(fy) or moment:
        raise ArithmeticError("global equilibrium failed")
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

    result = assemble_fan_exact(X, Y, P, T, u, v)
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
