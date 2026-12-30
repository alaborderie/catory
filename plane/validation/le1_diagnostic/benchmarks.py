"""Known analytical elasticity benchmarks (K1, K2, K3, V1) and NAFEMS LE1 (V2)
for the preregistered LE1 diagnostic protocol.

All analytical fields satisfy exact plane-stress equilibrium with zero body
force (div sigma = 0) and exact Saint-Venant compatibility.
"""

import math
import numpy as np

from solver import (
    circular_mesh,
    consistent_edge_loads,
    element_matrices_and_stresses,
    elliptic_mesh,
    rect_mesh,
    solve_fem,
)

YOUNG = 210e9
POISSON = 0.3
THICKNESS = 0.1


# ---------------------------------------------------------------------------
# K1: Straight rectangle [2.0, 3.25] x [0, 1.5], exact free edge at x = 2,
#     exact symmetry u_y = 0 at y = 0, exact biharmonic polynomial field.
# ---------------------------------------------------------------------------
K1_C0 = 90e6
K1_C1 = -120e6
K1_C2 = 80e6


def k1_exact_stress(x, y):
    X = x - 2.0
    sxx = -0.5 * K1_C2 * X * X
    syy = K1_C0 + K1_C1 * X + K1_C2 * (X * X - 0.5 * y * y)
    sxy = K1_C2 * X * y
    return sxx, syy, sxy


def k1_exact_disp(x, y):
    X = x - 2.0
    nu = POISSON
    ux = (
        -nu * K1_C0 * X
        - 0.5 * nu * K1_C1 * X * X
        - (1.0 / 3.0) * (0.5 + nu) * K1_C2 * X ** 3
        - 0.5 * K1_C1 * y * y
        + 0.5 * nu * K1_C2 * X * y * y
    ) / YOUNG
    uy = (
        K1_C0 * y
        + K1_C1 * X * y
        + K1_C2 * ((1.0 + 0.5 * nu) * X * X * y - (1.0 / 6.0) * y ** 3)
    ) / YOUNG
    return ux, uy


def run_k1(n, pattern="diag_NE"):
    mesh = rect_mesh(n, x0=2.0, x1=3.25, y0=0.0, y1=1.5, pattern=pattern)
    # Free edge on i=0 (x=2.0). Symmetry u_y=0 on j=0 (y=0).
    # Fix u_x at (n, 0) to exact value to remove rigid-body x-translation.
    fixed = {(2 * mesh.node(i, 0) + 1): 0.0 for i in range(mesh.n + 1)}
    nx_pin = mesh.node(mesh.n, 0)
    ux_pin, _ = k1_exact_disp(*mesh.nodes[nx_pin])
    fixed[2 * nx_pin] = ux_pin

    # Counterclockwise loaded edges: right edge (i=n, j=0..m-1) and top edge (j=m, i=n..1)
    edges = [(mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)) for j in range(mesh.m)]
    edges += [(mesh.node(i, mesh.m), mesh.node(i - 1, mesh.m)) for i in range(mesh.n, 0, -1)]

    def traction(x, y, nx, ny):
        sxx, syy, sxy = k1_exact_stress(x, y)
        return sxx * nx + sxy * ny, sxy * nx + syy * ny

    forces = consistent_edge_loads(mesh, edges, traction, THICKNESS)
    sol = solve_fem(mesh, YOUNG, POISSON, THICKNESS, fixed, forces)
    sol["mesh"] = mesh
    sol["exact_sigma_yy_D"] = k1_exact_stress(2.0, 0.0)[1]
    sol["exact_stress_fn"] = k1_exact_stress
    sol["exact_disp_fn"] = k1_exact_disp
    return sol


# ---------------------------------------------------------------------------
# K2: Circular annulus r in [2.0, 3.25], outward pressure 10 MPa on r = 3.25,
#     free inner arc r = 2.0 (Exact Lame solution).
# ---------------------------------------------------------------------------
K2_R1 = 2.0
K2_R2 = 3.25
K2_P = 10e6


def k2_exact_stress(x, y):
    r2 = x * x + y * y
    r = math.sqrt(r2)
    fac = K2_P * K2_R2 * K2_R2 / (K2_R2 * K2_R2 - K2_R1 * K2_R1)
    srr = fac * (1.0 - K2_R1 * K2_R1 / r2)
    stt = fac * (1.0 + K2_R1 * K2_R1 / r2)
    c, s = x / r, y / r
    sxx = srr * c * c + stt * s * s
    syy = srr * s * s + stt * c * c
    sxy = (srr - stt) * s * c
    return sxx, syy, sxy


def k2_exact_disp(x, y):
    r = math.hypot(x, y)
    fac = K2_P * K2_R2 * K2_R2 / (YOUNG * (K2_R2 * K2_R2 - K2_R1 * K2_R1))
    ur = fac * ((1.0 - POISSON) * r + (1.0 + POISSON) * K2_R1 * K2_R1 / r)
    return ur * (x / r), ur * (y / r)


def run_k2(n, pattern="diag_NE"):
    mesh = circular_mesh(n, r_in=K2_R1, r_out=K2_R2, pattern=pattern)
    fixed = {(2 * mesh.node(i, 0) + 1): 0.0 for i in range(mesh.n + 1)}
    fixed.update({(2 * mesh.node(i, mesh.m)): 0.0 for i in range(mesh.n + 1)})
    edges = [(mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)) for j in range(mesh.m)]
    forces = consistent_edge_loads(
        mesh, edges, lambda x, y, nx, ny: (K2_P * nx, K2_P * ny), THICKNESS
    )
    sol = solve_fem(mesh, YOUNG, POISSON, THICKNESS, fixed, forces)
    sol["mesh"] = mesh
    sol["exact_sigma_yy_D"] = k2_exact_stress(K2_R1, 0.0)[1]
    sol["exact_stress_fn"] = k2_exact_stress
    sol["exact_disp_fn"] = k2_exact_disp
    return sol


# ---------------------------------------------------------------------------
# K3: Exact LE1 elliptical geometry with exact even biharmonic polynomial MMS.
#     Provides both K3a (exact nodal interpolant I_h u) and K3b (Galerkin u_h).
# ---------------------------------------------------------------------------
K3_A0 = 150e6
K3_A2 = -15e6


def k3_exact_stress(x, y):
    sxx = -0.5 * K3_A2 * x * x
    syy = K3_A0 + K3_A2 * (x * x - 0.5 * y * y)
    sxy = K3_A2 * x * y
    return sxx, syy, sxy


def k3_exact_disp(x, y):
    nu = POISSON
    ux = (-nu * K3_A0 * x - (1.0 / 3.0) * (0.5 + nu) * K3_A2 * x ** 3
          + 0.5 * nu * K3_A2 * x * y * y) / YOUNG
    uy = (K3_A0 * y + (1.0 + 0.5 * nu) * K3_A2 * x * x * y
          - (1.0 / 6.0) * K3_A2 * y ** 3) / YOUNG
    return ux, uy


def run_k3(n, pattern="diag_NE", mode="galerkin"):
    mesh = elliptic_mesh(n, pattern=pattern)
    if mode == "interpolant":
        u = np.empty(2 * len(mesh.nodes), dtype=np.float64)
        for idx, (x, y) in enumerate(mesh.nodes):
            ux, uy = k3_exact_disp(x, y)
            u[2 * idx] = ux
            u[2 * idx + 1] = uy
        _, _, _, _, stress, energy = element_matrices_and_stresses(
            mesh, YOUNG, POISSON, THICKNESS, u=u
        )
        return {
            "u": u,
            "stress": stress,
            "strain_energy_J": energy,
            "true_relative_residual": 0.0,
            "mesh": mesh,
            "exact_sigma_yy_D": k3_exact_stress(2.0, 0.0)[1],
            "exact_stress_fn": k3_exact_stress,
            "exact_disp_fn": k3_exact_disp,
        }
    fixed = {(2 * mesh.node(i, 0) + 1): 0.0 for i in range(mesh.n + 1)}
    fixed.update({(2 * mesh.node(i, mesh.m)): 0.0 for i in range(mesh.n + 1)})
    # Outer arc CCW: (n, j) -> (n, j+1); Inner arc CCW (boundary of domain): (0, j+1) -> (0, j)
    edges = [(mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)) for j in range(mesh.m)]
    edges += [(mesh.node(0, j + 1), mesh.node(0, j)) for j in range(mesh.m)]

    def traction(x, y, nx, ny):
        sxx, syy, sxy = k3_exact_stress(x, y)
        return sxx * nx + sxy * ny, sxy * nx + syy * ny

    forces = consistent_edge_loads(mesh, edges, traction, THICKNESS)
    sol = solve_fem(mesh, YOUNG, POISSON, THICKNESS, fixed, forces)
    sol["mesh"] = mesh
    sol["exact_sigma_yy_D"] = k3_exact_stress(2.0, 0.0)[1]
    sol["exact_stress_fn"] = k3_exact_stress
    sol["exact_disp_fn"] = k3_exact_disp
    return sol


# ---------------------------------------------------------------------------
# V1: Held-out non-polynomial exact harmonic+hydrostatic field on LE1 ellipse
#     Phi = 0.5*P0*r^2 - B*ln(r) + C*(x^2 - y^2)/r^4
#     Zero body force, exact symmetry on x=0 and y=0, sigma_xx(2,0) = 0,
#     steep 1/r^2 and 1/r^4 stress concentration at D = (2, 0).
# ---------------------------------------------------------------------------
V1_P0 = 35e6
V1_B = 80e6
V1_C = 40e6


def v1_exact_stress(x, y):
    z = complex(x, y)
    # Phi_h(x, y) = -B * ln|z| + C * Re(z^-2)
    # For harmonic f = Re(g(z)), d2f/dx2 = Re(g''(z)), d2f/dy2 = -Re(g''(z)), d2f/dxdy = -Im(g''(z))
    # g(z) = -B * ln(z) + C * z^-2
    # g'(z) = -B * z^-1 - 2 C * z^-3
    # g''(z) = B * z^-2 + 6 C * z^-4
    g2 = V1_B / (z * z) + 6.0 * V1_C / (z ** 4)
    syy = V1_P0 + g2.real
    sxx = V1_P0 - g2.real
    sxy = g2.imag  # -Phi_xy = -(-Im(g'')) = +Im(g'')
    return sxx, syy, sxy


def v1_exact_disp(x, y):
    z = complex(x, y)
    # u_h = -((1+nu)/E) * grad(Phi_h); grad(Re(g)) = (Re(g'), -Im(g'))
    g1 = -V1_B / z - 2.0 * V1_C / (z ** 3)
    ux = ((1.0 - POISSON) * V1_P0 * x - (1.0 + POISSON) * g1.real) / YOUNG
    uy = ((1.0 - POISSON) * V1_P0 * y + (1.0 + POISSON) * g1.imag) / YOUNG
    return ux, uy


def run_v1(n, pattern="diag_NE"):
    mesh = elliptic_mesh(n, pattern=pattern)
    fixed = {(2 * mesh.node(i, 0) + 1): 0.0 for i in range(mesh.n + 1)}
    fixed.update({(2 * mesh.node(i, mesh.m)): 0.0 for i in range(mesh.n + 1)})
    edges = [(mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)) for j in range(mesh.m)]
    edges += [(mesh.node(0, j + 1), mesh.node(0, j)) for j in range(mesh.m)]

    def traction(x, y, nx, ny):
        sxx, syy, sxy = v1_exact_stress(x, y)
        return sxx * nx + sxy * ny, sxy * nx + syy * ny

    forces = consistent_edge_loads(mesh, edges, traction, THICKNESS)
    sol = solve_fem(mesh, YOUNG, POISSON, THICKNESS, fixed, forces)
    sol["mesh"] = mesh
    sol["exact_sigma_yy_D"] = v1_exact_stress(2.0, 0.0)[1]
    sol["exact_stress_fn"] = v1_exact_stress
    sol["exact_disp_fn"] = v1_exact_disp
    return sol


# ---------------------------------------------------------------------------
# V2: NAFEMS LE1 (out-of-sample target benchmark)
# ---------------------------------------------------------------------------
LE1_PRESSURE = 10e6
LE1_REFERENCE = 92.7e6


def run_le1(n, pattern="diag_NE"):
    mesh = elliptic_mesh(n, pattern=pattern)
    fixed = {(2 * mesh.node(i, 0) + 1): 0.0 for i in range(mesh.n + 1)}
    fixed.update({(2 * mesh.node(i, mesh.m)): 0.0 for i in range(mesh.n + 1)})
    edges = [(mesh.node(mesh.n, j), mesh.node(mesh.n, j + 1)) for j in range(mesh.m)]
    forces = consistent_edge_loads(
        mesh, edges, lambda x, y, nx, ny: (LE1_PRESSURE * nx, LE1_PRESSURE * ny), THICKNESS
    )
    sol = solve_fem(mesh, YOUNG, POISSON, THICKNESS, fixed, forces)
    sol["mesh"] = mesh
    sol["reference_sigma_yy_D"] = LE1_REFERENCE
    return sol
