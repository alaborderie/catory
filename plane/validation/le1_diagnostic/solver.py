"""Independent plane-stress T3 FEM solver (NumPy banded Cholesky) and mesh
generators for the NAFEMS LE1 diagnostic study.

Pure Python + NumPy only. Solves K u = f on the free DOFs directly (residuals
~1e-14 to 3e-12 for n <= 64), avoiding PCG iteration noise while keeping memory
and wall time small.
"""

import math
import numpy as np

# 4-point Gauss-Legendre rule on [-1, 1] (exact up to degree 7)
_GL4_X = np.array([
    -math.sqrt(3.0 / 7.0 + 2.0 / 7.0 * math.sqrt(6.0 / 5.0)),
    -math.sqrt(3.0 / 7.0 - 2.0 / 7.0 * math.sqrt(6.0 / 5.0)),
    math.sqrt(3.0 / 7.0 - 2.0 / 7.0 * math.sqrt(6.0 / 5.0)),
    math.sqrt(3.0 / 7.0 + 2.0 / 7.0 * math.sqrt(6.0 / 5.0)),
])
_GL4_W = np.array([
    (18.0 - math.sqrt(30.0)) / 36.0,
    (18.0 + math.sqrt(30.0)) / 36.0,
    (18.0 + math.sqrt(30.0)) / 36.0,
    (18.0 - math.sqrt(30.0)) / 36.0,
])


class StructuredMesh:
    """Structured grid of n cells in i (radial/across) by m cells in j
    (circumferential/around), triangulated with one of four diagonal patterns:
      - 'diag_NE':    (i,j)-(i+1,j+1)           (historical LE1)
      - 'diag_NW':    (i+1,j)-(i,j+1)           (flipped diagonal)
      - 'diag_alt':   alternating NE/NW by (i+j)%2
      - 'diag_cross': 4 triangles per cell with a cell-center node
    """

    def __init__(self, n, m, coord_fn, pattern="diag_NE"):
        if n < 2 or m < 2:
            raise ValueError("n and m must be at least 2")
        if pattern not in ("diag_NE", "diag_NW", "diag_alt", "diag_cross"):
            raise ValueError(f"unknown diagonal pattern: {pattern}")
        self.n = n
        self.m = m
        self.pattern = pattern
        nodes = []
        for j in range(m + 1):
            for i in range(n + 1):
                nodes.append(coord_fn(i, j, n, m))

        elements = []
        cell_elements = {}
        if pattern == "diag_cross":
            # Add cell-center nodes interleaved in j-order to keep matrix bandwidth small!
            # We rebuild node ordering row-by-row: grid row j, then center row j, ...
            nodes = []
            self._grid_id = {}
            self._center_id = {}
            idx = 0
            for j in range(m + 1):
                for i in range(n + 1):
                    self._grid_id[(i, j)] = idx
                    nodes.append(coord_fn(i, j, n, m))
                    idx += 1
                if j < m:
                    for i in range(n):
                        self._center_id[(i, j)] = idx
                        # Cell center = average of the 4 corners
                        p00 = coord_fn(i, j, n, m)
                        p10 = coord_fn(i + 1, j, n, m)
                        p11 = coord_fn(i + 1, j + 1, n, m)
                        p01 = coord_fn(i, j + 1, n, m)
                        cx = 0.25 * (p00[0] + p10[0] + p11[0] + p01[0])
                        cy = 0.25 * (p00[1] + p10[1] + p11[1] + p01[1])
                        nodes.append((cx, cy))
                        idx += 1
            for j in range(m):
                for i in range(n):
                    a = self._grid_id[(i, j)]
                    b = self._grid_id[(i + 1, j)]
                    c = self._grid_id[(i + 1, j + 1)]
                    d = self._grid_id[(i, j + 1)]
                    o = self._center_id[(i, j)]
                    base = len(elements)
                    elements.extend([(a, b, o), (b, c, o), (c, d, o), (d, a, o)])
                    cell_elements[(i, j)] = (base, base + 1, base + 2, base + 3)
        else:
            self._grid_id = {(i, j): j * (n + 1) + i
                             for j in range(m + 1) for i in range(n + 1)}
            self._center_id = {}
            for j in range(m):
                for i in range(n):
                    a = self._grid_id[(i, j)]
                    b = self._grid_id[(i + 1, j)]
                    c = self._grid_id[(i + 1, j + 1)]
                    d = self._grid_id[(i, j + 1)]
                    use_ne = (pattern == "diag_NE"
                              or (pattern == "diag_alt" and (i + j) % 2 == 0))
                    base = len(elements)
                    if use_ne:
                        elements.extend([(a, b, c), (a, c, d)])
                    else:
                        elements.extend([(a, b, d), (b, c, d)])
                    cell_elements[(i, j)] = (base, base + 1)

        self.nodes = np.asarray(nodes, dtype=np.float64)
        self.elements = np.asarray(elements, dtype=np.int64)
        self.cell_elements = cell_elements

    def node(self, i, j):
        return self._grid_id[(i, j)]

    def cell_centroid(self, i, j):
        """Area-weighted centroid of cell (i, j)."""
        tris = self.cell_elements[(i, j)]
        total_area = 0.0
        cx = 0.0
        cy = 0.0
        for e in tris:
            p = self.nodes[self.elements[e]]
            area = 0.5 * ((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1])
                          - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1]))
            total_area += area
            cx += area * (p[0, 0] + p[1, 0] + p[2, 0]) / 3.0
            cy += area * (p[0, 1] + p[1, 1] + p[2, 1]) / 3.0
        return cx / total_area, cy / total_area

    def cell_mean_stress(self, stress, i, j, area_weighted=False):
        """Mean sigma_yy of triangles in cell (i, j)."""
        tris = self.cell_elements[(i, j)]
        if not area_weighted:
            return float(np.mean([stress[e, 1] for e in tris]))
        num = 0.0
        den = 0.0
        for e in tris:
            p = self.nodes[self.elements[e]]
            area = 0.5 * ((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1])
                          - (p[2, 0] - p[0, 0]) * (p[1, 1] - p[0, 1]))
            num += area * stress[e, 1]
            den += area
        return float(num / den)


def rect_mesh(n, x0=2.0, x1=3.25, y0=0.0, y1=1.5, pattern="diag_NE"):
    def coord(i, j, ni, nj):
        return (x0 + (x1 - x0) * (i / ni), y0 + (y1 - y0) * (j / nj))
    return StructuredMesh(n, 2 * n, coord, pattern=pattern)


def elliptic_mesh(n, inner=(2.0, 1.0), outer=(3.25, 2.75), pattern="diag_NE"):
    def coord(i, j, ni, nj):
        t = 0.5 * math.pi * j / nj
        c = 0.0 if j == nj else math.cos(t)
        s_ang = math.sin(t)
        s = i / ni
        return (((1.0 - s) * inner[0] + s * outer[0]) * c,
                ((1.0 - s) * inner[1] + s * outer[1]) * s_ang)
    return StructuredMesh(n, 2 * n, coord, pattern=pattern)


def circular_mesh(n, r_in=2.0, r_out=3.25, pattern="diag_NE"):
    return elliptic_mesh(n, inner=(r_in, r_in), outer=(r_out, r_out), pattern=pattern)


def consistent_edge_loads(mesh, edges, traction_fn, thickness):
    """Integrate consistent nodal forces along straight boundary edges (a, b)
    taken counterclockwise so the outward normal is (dy, -dx) / L.
    traction_fn(x, y, nx, ny) -> (tx, ty) in Pa.
    """
    forces = np.zeros(2 * len(mesh.nodes), dtype=np.float64)
    for a, b in edges:
        xa, ya = mesh.nodes[a]
        xb, yb = mesh.nodes[b]
        dx, dy = xb - xa, yb - ya
        length = math.hypot(dx, dy)
        nx, ny = dy / length, -dx / length
        for xi, w in zip(_GL4_X, _GL4_W):
            Na = 0.5 * (1.0 - xi)
            Nb = 0.5 * (1.0 + xi)
            x = Na * xa + Nb * xb
            y = Na * ya + Nb * yb
            tx, ty = traction_fn(x, y, nx, ny)
            fac = thickness * (0.5 * length) * w
            forces[2 * a] += fac * Na * tx
            forces[2 * a + 1] += fac * Na * ty
            forces[2 * b] += fac * Nb * tx
            forces[2 * b + 1] += fac * Nb * ty
    return forces


def element_matrices_and_stresses(mesh, young, poisson, thickness, u=None):
    """Vectorized plane-stress T3 B-matrices, areas, and optional element stresses."""
    coords = mesh.nodes[mesh.elements]  # (ne, 3, 2)
    x1, y1 = coords[:, 0, 0], coords[:, 0, 1]
    x2, y2 = coords[:, 1, 0], coords[:, 1, 1]
    x3, y3 = coords[:, 2, 0], coords[:, 2, 1]
    det = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    if np.any(det <= 0.0):
        raise ValueError("inverted or degenerate element detected")
    area = 0.5 * det
    # Shape gradients: dN/dx, dN/dy for nodes 0, 1, 2
    bx = np.stack([(y2 - y3) / det, (y3 - y1) / det, (y1 - y2) / det], axis=1)
    by = np.stack([(x3 - x2) / det, (x1 - x3) / det, (x2 - x1) / det], axis=1)

    c = young / (1.0 - poisson * poisson)
    D = c * np.array([[1.0, poisson, 0.0],
                      [poisson, 1.0, 0.0],
                      [0.0, 0.0, 0.5 * (1.0 - poisson)]], dtype=np.float64)

    if u is not None:
        u2 = u.reshape(-1, 2)
        ux = u2[mesh.elements, 0]  # (ne, 3)
        uy = u2[mesh.elements, 1]
        exx = np.sum(bx * ux, axis=1)
        eyy = np.sum(by * uy, axis=1)
        gxy = np.sum(by * ux + bx * uy, axis=1)
        sxx = c * (exx + poisson * eyy)
        syy = c * (eyy + poisson * exx)
        sxy = (young / (2.0 * (1.0 + poisson))) * gxy
        stress = np.stack([sxx, syy, sxy], axis=1)
        energy = float(0.5 * thickness * np.sum(area * (sxx * exx + syy * eyy + sxy * gxy)))
        return area, bx, by, D, stress, energy
    return area, bx, by, D


def _banded_cholesky_solve(ab, rhs):
    """Lower-banded Cholesky factorization and solve for SPD matrix (works on a copy).
    ab has shape (bw + 1, N) where ab[d, j] = A[j + d, j] for 0 <= d <= bw.
    """
    bw_p1, n = ab.shape
    bw = bw_p1 - 1
    L = ab.copy()
    for j in range(n):
        diag = L[0, j]
        if diag <= 0.0:
            raise np.linalg.LinAlgError(f"matrix not SPD at pivot {j}: {diag}")
        ljj = math.sqrt(diag)
        L[0, j] = ljj
        kmax = min(bw, n - 1 - j)
        if kmax > 0:
            col = L[1:kmax + 1, j] / ljj
            L[1:kmax + 1, j] = col
            # Rank-1 update of trailing submatrix within band
            for k in range(1, kmax + 1):
                rem = kmax - k + 1
                L[0:rem, j + k] -= col[k - 1] * col[k - 1:kmax]
    # Forward substitution L y = rhs
    y = rhs.astype(np.float64).copy()
    for j in range(n):
        yj = y[j] / L[0, j]
        y[j] = yj
        kmax = min(bw, n - 1 - j)
        if kmax > 0:
            y[j + 1:j + kmax + 1] -= L[1:kmax + 1, j] * yj
    # Backward substitution L^T x = y
    x = y
    for j in range(n - 1, -1, -1):
        kmax = min(bw, n - 1 - j)
        if kmax > 0:
            x[j] -= float(np.dot(L[1:kmax + 1, j], x[j + 1:j + kmax + 1]))
        x[j] /= L[0, j]
    return x


def solve_fem(mesh, young, poisson, thickness, fixed_dofs, forces):
    """Assemble and solve plane-stress T3 FEM system K u = f directly.

    fixed_dofs: dict mapping global_dof -> prescribed displacement (float)
    forces: np.ndarray of shape (2 * n_nodes,)
    Returns dict with u, stress, strain_energy_J, true_relative_residual.
    """
    ndof = 2 * len(mesh.nodes)
    area, bx, by, D = element_matrices_and_stresses(mesh, young, poisson, thickness)

    # Build element stiffness matrices Ke of shape (ne, 6, 6)
    ne = len(mesh.elements)
    B = np.zeros((ne, 3, 6), dtype=np.float64)
    B[:, 0, 0::2] = bx
    B[:, 1, 1::2] = by
    B[:, 2, 0::2] = by
    B[:, 2, 1::2] = bx
    DB = np.einsum("ij,njk->nik", D, B)  # (ne, 3, 6)
    Ke = (thickness * area)[:, None, None] * np.einsum("nji,njk->nik", B, DB)  # (ne, 6, 6)

    # Global DOF indices per element: (ne, 6)
    edofs = np.empty((ne, 6), dtype=np.int64)
    edofs[:, 0::2] = 2 * mesh.elements
    edofs[:, 1::2] = 2 * mesh.elements + 1

    # Free / fixed mapping (preserving node order keeps bandwidth minimal)
    is_fixed = np.zeros(ndof, dtype=bool)
    u_fixed = np.zeros(ndof, dtype=np.float64)
    for d, val in fixed_dofs.items():
        is_fixed[d] = True
        u_fixed[d] = val
    free_idx = np.flatnonzero(~is_fixed)
    dof_to_free = np.full(ndof, -1, dtype=np.int64)
    dof_to_free[free_idx] = np.arange(len(free_idx), dtype=np.int64)

    # Adjust RHS for non-zero prescribed displacements: rhs_F = f_F - K_FC u_C
    rhs_full = forces.astype(np.float64).copy()
    if np.any(u_fixed != 0.0):
        u_e = u_fixed[edofs]  # (ne, 6)
        ku_e = np.einsum("nij,nj->ni", Ke, u_e)
        np.add.at(rhs_full, edofs, -ku_e)
    rhs_free = rhs_full[free_idx]

    # Determine lower bandwidth on free DOFs
    fedofs = dof_to_free[edofs]  # (ne, 6), -1 for fixed
    # Compute max bandwidth across elements
    valid_mask = fedofs >= 0
    bw = 0
    for a in range(6):
        fa = fedofs[:, a]
        for b in range(6):
            fb = fedofs[:, b]
            both = (fa >= 0) & (fb >= 0)
            if np.any(both):
                bw = max(bw, int(np.max(np.abs(fa[both] - fb[both]))))

    nfree = len(free_idx)
    ab = np.zeros((bw + 1, nfree), dtype=np.float64)
    for a in range(6):
        fa = fedofs[:, a]
        for b in range(6):
            fb = fedofs[:, b]
            mask = (fa >= 0) & (fb >= 0) & (fa >= fb)
            if np.any(mask):
                rows = fa[mask] - fb[mask]
                cols = fb[mask]
                np.add.at(ab, (rows, cols), Ke[mask, a, b])

    u_free = _banded_cholesky_solve(ab, rhs_free)
    u = u_fixed.copy()
    u[free_idx] = u_free

    # Independent residual check:
    #   true_relative_residual = ||(Ku - f)_F|| / ||(f - K u_fixed)_F||
    #   residual_over_f_norm   = ||(Ku - f)_F|| / ||f_F|| (when ||f_F|| > 0)
    internal = np.zeros(ndof, dtype=np.float64)
    u_e = u[edofs]
    ku_e = np.einsum("nij,nj->ni", Ke, u_e)
    np.add.at(internal, edofs, ku_e)
    res_vec = internal[free_idx] - forces[free_idx]
    res_norm = float(np.linalg.norm(res_vec))
    denom = float(np.linalg.norm(rhs_free))
    f_norm = float(np.linalg.norm(forces[free_idx]))
    rel_res = res_norm / denom if denom > 0.0 else res_norm
    rel_res_f = res_norm / f_norm if f_norm > 0.0 else res_norm

    _, _, _, _, stress, energy = element_matrices_and_stresses(
        mesh, young, poisson, thickness, u=u
    )
    return {
        "u": u,
        "reaction": internal - forces,
        "stress": stress,
        "strain_energy_J": energy,
        "true_relative_residual": rel_res,
        "residual_over_f_norm": rel_res_f,
        "free_dofs": nfree,
        "dofs": ndof,
    }
