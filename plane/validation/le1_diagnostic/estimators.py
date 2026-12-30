"""Pre-registered stress-recovery estimators at D = (2, 0) for T3 meshes.

Estimators implemented per PROTOCOL.md:
  - corner_cell: plain mean of triangles in cell (0, 0)
  - E0:  historical 1.5 * cell(0) - 0.5 * cell(1) (index-based linear)
  - E0x: coordinate-aware linear extrapolation from cell(0), cell(1) to x_D
  - E1:  boundary-cell-skipped coordinate-aware linear extrapolation from cell(1), cell(2)
  - E2a: SPR quadratic fit of sigma_yy(x, y) = a0 + a1*dx + a2*dx^2 + a3*y^2 on patch i in {0,1,2}, j in {0,1,2}
  - E2b: interior-shifted SPR quadratic fit on patch i in {1,2,3}, j in {0,1,2} (requires n >= 4)
  - E3:  nodal-displacement 2nd-order finite-difference Hooke's law at D = (2, 0)
"""

import math
import numpy as np

from benchmarks import POISSON, YOUNG


def _linear_extrap(x0, v0, x1, v1, x_target):
    return float(v0 + (x_target - x0) * (v1 - v0) / (x1 - x0))


def _spr_quadratic(mesh, stress, i_range, j_range, x_target=2.0, area_weighted=True):
    """Weighted least-squares fit of sigma_yy(x, y) = a0 + a1*(x-xD) + a2*(x-xD)^2 + a3*y^2
    (enforcing y-symmetry at y=0) evaluated at (x_target, 0)."""
    rows = []
    vals = []
    for j in j_range:
        for i in i_range:
            cx, cy = mesh.cell_centroid(i, j)
            dx = cx - x_target
            rows.append([1.0, dx, dx * dx, cy * cy])
            vals.append(mesh.cell_mean_stress(stress, i, j, area_weighted=area_weighted))
    A = np.asarray(rows, dtype=np.float64)
    b = np.asarray(vals, dtype=np.float64)
    coef, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return float(coef[0])


def _nodal_fd_sigma_yy(mesh, u, young=YOUNG, poisson=POISSON):
    """2nd-order nodal displacement finite-difference recovery of sigma_yy at D = (2, 0).

    Along y = 0 (j = 0): nodes (0,0), (1,0), (2,0) lie exactly on y = 0 with
    uniform spacing dx = x_1 - x_0. The 2nd-order one-sided derivative is:
        du_x/dx(D) = (-3 u_x(0,0) + 4 u_x(1,0) - u_x(2,0)) / (2 dx).

    Along the inner boundary i = 0: nodes (0,0), (0,1), (0,2) have coordinates
    (x_j, y_j) with u_y(x, -y) = -u_y(x, y) by mirror symmetry across y = 0.
    On a smooth symmetric curve, x_j = x_D - O(y_j^2), so along the curve:
        u_y(x(y), y) = (du_y/dy)_D * y + O(y^3)   (since du_y/dx = 0 at y = 0).
    Thus u_y(0, j) / y_j = (du_y/dy)_D + c * y_j^2 + O(y_j^4).
    Using j = 1 and j = 2 eliminates the y^2 term:
        (du_y/dy)_D = (y_2^2 * (u_y1 / y_1) - y_1^2 * (u_y2 / y_2)) / (y_2^2 - y_1^2),
    which is 4th-order accurate in y for smooth odd fields (and exact for cubic u_y on a straight edge).
    """
    n0 = mesh.node(0, 0)
    n1 = mesh.node(1, 0)
    n2 = mesh.node(2, 0)
    x0, x1, x2 = mesh.nodes[n0, 0], mesh.nodes[n1, 0], mesh.nodes[n2, 0]
    ux0, ux1, ux2 = u[2 * n0], u[2 * n1], u[2 * n2]
    # General 3-point Lagrange derivative at x0 (reduces to (-3,4,-1)/(2dx) when uniform)
    dux_dx = (
        ux0 * (2 * x0 - x1 - x2) / ((x0 - x1) * (x0 - x2))
        + ux1 * (x0 - x2) / ((x1 - x0) * (x1 - x2))
        + ux2 * (x0 - x1) / ((x2 - x0) * (x2 - x1))
    )

    m1 = mesh.node(0, 1)
    m2 = mesh.node(0, 2)
    y1, y2 = mesh.nodes[m1, 1], mesh.nodes[m2, 1]
    uy1, uy2 = u[2 * m1 + 1], u[2 * m2 + 1]
    s1 = uy1 / y1
    s2 = uy2 / y2
    duy_dy = (y2 * y2 * s1 - y1 * y1 * s2) / (y2 * y2 - y1 * y1)

    c = young / (1.0 - poisson * poisson)
    return float(c * (duy_dy + poisson * dux_dx))


def evaluate_all_estimators(mesh, u, stress, x_target=2.0):
    """Evaluate all pre-registered estimators at D = (x_target, 0)."""
    v0 = mesh.cell_mean_stress(stress, 0, 0, area_weighted=False)
    v1 = mesh.cell_mean_stress(stress, 1, 0, area_weighted=False)

    x0, _ = mesh.cell_centroid(0, 0)
    x1, _ = mesh.cell_centroid(1, 0)

    v0w = mesh.cell_mean_stress(stress, 0, 0, area_weighted=True)
    v1w = mesh.cell_mean_stress(stress, 1, 0, area_weighted=True)

    out = {
        "corner_cell": v0,
        "E0": 1.5 * v0 - 0.5 * v1,
        "E0x": _linear_extrap(x0, v0w, x1, v1w, x_target),
        "E3": _nodal_fd_sigma_yy(mesh, u),
    }
    if mesh.n >= 3:
        x2, _ = mesh.cell_centroid(2, 0)
        v2w = mesh.cell_mean_stress(stress, 2, 0, area_weighted=True)
        out["E1"] = _linear_extrap(x1, v1w, x2, v2w, x_target)
        out["E2a"] = _spr_quadratic(mesh, stress, range(0, 3), range(0, 3), x_target)
    else:
        out["E1"] = None
        out["E2a"] = None
    if mesh.n >= 4:
        out["E2b"] = _spr_quadratic(mesh, stress, range(1, 4), range(0, 3), x_target)
    else:
        out["E2b"] = None
    return out


def self_convergence_order(v_a, v_b, v_c):
    """Observed order from three successive halvings (n, 2n, 4n)."""
    d1, d2 = v_b - v_a, v_c - v_b
    if d1 * d2 <= 0.0:
        return None
    return math.log2(d1 / d2)
