"""Test oracle: independent dense assembly in Python, solved by LAPACK through NumPy.

Not a product solver. It shares only the model data (cases.Model) with the
comparison; no formula or code comes from the Blood sources: shape gradients
come from inverting the matrix [1 x y (z)] of each element, and the dense system
is solved by LAPACK LU (numpy.linalg.solve), not by conjugate gradient.
"""

import math

import numpy as np


class OracleRejected(ValueError):
    pass


def gradients(model, element):
    """Shape function gradients (dim x nodes) and element measure (area or volume)."""
    x = np.array([model.nodes[n] for n in element], dtype=float)
    matrix = np.hstack([np.ones((len(element), 1)), x])
    det = np.linalg.det(matrix)
    size = max(np.linalg.norm(p - q) for p in x for q in x)
    if not abs(det) > 1e-10 * size**model.dim:
        raise OracleRejected("degenerate element")
    return np.linalg.inv(matrix)[1:, :], abs(det) / math.factorial(model.dim)


def hooke(model):
    E, nu = model.params["E"], model.params["nu"]
    if not E > 0 or not -1 < nu < 0.5:
        raise OracleRejected("material")
    if model.dim == 2:  # plane stress
        return E / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[:3, :3] += 2 * mu * np.eye(3)
    D[3:, 3:] = mu * np.eye(3)
    return D


def strain_matrix(g):
    dim, n = g.shape
    # solver order: xx yy (zz) xy (yz zx), engineering shear strains
    shear = [(0, 1)] if dim == 2 else [(0, 1), (1, 2), (2, 0)]
    B = np.zeros((dim + len(shear), dim * n))
    for a in range(n):
        for i in range(dim):
            B[i, dim * a + i] = g[i, a]
        for row, (i, j) in enumerate(shear):
            B[dim + row, dim * a + i] = g[j, a]
            B[dim + row, dim * a + j] = g[i, a]
    return B


def facet_measure(model, facet):
    x = np.array([model.nodes[n] for n in facet], dtype=float)
    if len(facet) == 2:
        return np.linalg.norm(x[1] - x[0]) * model.params["thickness"]
    return 0.5 * np.linalg.norm(np.cross(x[1] - x[0], x[2] - x[0]))


def assemble(model):
    """Return K, f and one (dofs, operator, material) triple per element."""
    thermal = model.solver == "thermal"
    per_node = 1 if thermal else model.dim
    size = per_node * len(model.nodes)
    K, f = np.zeros((size, size)), np.zeros(size)
    thickness = model.params.get("thickness", 1.0)
    if thermal:
        if not model.params["k"] > 0:
            raise OracleRejected("conductivity")
        D = model.params["k"] * np.eye(model.dim)
    else:
        D = hooke(model)
    elements = []
    for index, element in enumerate(model.elements):
        g, measure = gradients(model, element)
        volume = measure * (thickness if model.dim == 2 else 1.0)
        B = g if thermal else strain_matrix(g)
        dofs = [per_node * n + c for n in element for c in range(per_node)]
        K[np.ix_(dofs, dofs)] += volume * B.T @ D @ B
        elements.append((dofs, B, D))
        if index in model.sources:
            f[dofs] += model.sources[index] * volume / len(element)
    for (node, c), value in model.loads.items():
        f[per_node * node + c] += value
    for facet, q in model.fluxes:
        share = q * facet_measure(model, facet) / len(facet)
        for n in facet:
            f[n] += share
    return K, f, elements


def solve(model):
    """Nodal values, K u - f, and per-element stress or heat flux."""
    K, f, elements = assemble(model)
    per_node = 1 if model.solver == "thermal" else model.dim
    fixed = {per_node * n + c: v for (n, c), v in model.fixes.items()}
    free = np.array([i for i in range(len(f)) if i not in fixed])
    u = np.zeros(len(f))
    for i, v in fixed.items():
        u[i] = v
    A = K[np.ix_(free, free)]
    try:
        # a mechanism or a missing temperature makes A singular or indefinite
        diagonal = np.sqrt(np.diag(A))
        pivots = np.diag(np.linalg.cholesky(A / np.outer(diagonal, diagonal)))
        if not pivots.min() > 1e-6:
            raise OracleRejected("singular system")
    except np.linalg.LinAlgError:
        raise OracleRejected("singular system") from None
    u[free] = np.linalg.solve(A, f[free] - K[free] @ u)
    sign = -1.0 if model.solver == "thermal" else 1.0
    secondary = np.array([sign * D @ (B @ u[dofs]) for dofs, B, D in elements])
    return (
        u.reshape(len(model.nodes), per_node),
        (K @ u - f).reshape(len(model.nodes), per_node),
        secondary,
    )


def free_residual(model, u):
    """||K u - f|| on free dofs over ||f - K u_D||, with the oracle's K and f."""
    K, f, _ = assemble(model)
    per_node = 1 if model.solver == "thermal" else model.dim
    fixed = {per_node * n + c: v for (n, c), v in model.fixes.items()}
    free = [i for i in range(len(f)) if i not in fixed]
    lift = np.zeros(len(f))
    for i, v in fixed.items():
        lift[i] = v
    r = (K @ np.asarray(u, dtype=float).ravel() - f)[free]
    return float(np.linalg.norm(r) / np.linalg.norm((f - K @ lift)[free]))
