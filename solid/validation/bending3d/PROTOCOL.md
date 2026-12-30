# Pre-registered Protocol — 3D Linear Elastic Pure Bending Convergence (T4)

- **Gap addressed:** `SOLID-LINEAR-T4` (T4 linear elastic spatial convergence in pure bending; higher-order T10/H8 elements and thermoelasticity remain out of scope).
- **Scope:** New files exclusively under `solid/validation/bending3d/`. Zero modification to any solver source (`fem/`, `solid/src/`, `workspace.blood`). Zero overlap with thermoelasticity.
- **Rule:** All parameters, meshes, norms, quadrature rules, acceptance criteria and limits below are frozen **before** any solver build or numerical acquisition. No post-hoc adjustment is allowed.

---

## 1. Distinction from the historical `bending_solid` case

The existing `bending_solid` case in `comparisons/cases.py` uses a different problem and protocol:

- Different prism (`[0, 1] x [-0.25, 0.25]^2` m), material (`E = 210 GPa`, `nu = 0.3`), statically determinate point supports (6 DOFs on 3 nodes at `x = 0`), surface tractions on both ends (`x = 0` and `x = L`), and nodal-RMS / centroid-RMS error metrics rather than exact volume $L^2$ and energy-norm integrals.
- Against Cast3M 26.0, only coarse levels `m = 2` and `m = 4` (768 T4 elements, ~46% analytical stress error, `1.8e-11` agreement with Cast3M) were run because `m = 8` exceeded the 600 s emulated Cast3M launcher timeout.
- With Catory alone, `comparisons/README.md` reports `m = 2, 4, 8, 10` against a dense NumPy oracle (observed orders 1.72 nodal displacement and 0.88 centroid stress) and an extension to `m = 12, 16, 20` (nodal displacement errors 3.31%, 1.98%, 1.33%, corresponding to an observed order of ~1.79 on `12 -> 16`; centroid stress errors 18.92%, 14.43%, 11.64%, ~0.94 on `12 -> 16`).

The present study (`solid/validation/bending3d/`) is an independent, dedicated T4 spatial convergence study with exact Dirichlet boundary values on `x = 0`, exact consistent P1 traction on `x = 2`, exact volume degree-5 quadrature, five refinement levels, two non-equivalent conforming tetrahedral families, CG vs sparse LDLt (`--direct`) cross-checks, and negative controls.

---

## 2. Physical problem and exact analytical solution

- **Domain:** Prism $\Omega = [0, 2] \times [-0.5, 0.5] \times [-0.5, 0.5]\text{ m}$ ($L = 2\text{ m}$, $H = 1\text{ m}$, $B = 1\text{ m}$, volume $V = 2\text{ m}^3$).
- **Material:** Isotropic linear elasticity, $E = 30\text{ GPa} = 30 \times 10^9\text{ Pa}$, $\nu = 0.2$.
- **Curvature parameter:** $k = 10^{-4}\text{ m}^{-1}$.
- **Exact displacement field** (quadratic polynomial):
  $$u(x,y,z) = k x y, \qquad v(x,y,z) = \frac{k}{2}\left(-x^2 - \nu y^2 + \nu z^2\right), \qquad w(x,y,z) = -k \nu y z.$$
- **Exact strain and stress fields:**
  $$\varepsilon_{xx} = k y, \quad \varepsilon_{yy} = \varepsilon_{zz} = -\nu k y, \quad \gamma_{xy} = \gamma_{yz} = \gamma_{zx} = 0,$$
  $$\sigma_{xx}(x,y,z) = E k y, \quad \sigma_{yy} = \sigma_{zz} = \sigma_{xy} = \sigma_{yz} = \sigma_{zx} = 0, \quad \sigma_{\max} = \frac{E k H}{2} = 1.5\text{ MPa}.$$
- **Boundary conditions:**
  - On $x = 0$: exact displacement $(u, v, w)$ imposed at every node on the face $x = 0$ (verified within `<= 1e-15 * max(1, |value|)` m floating-point parsing tolerance — i.e. `<= 1e-15` m absolute for these displacements — in the model file, and `== 0.0` copy error in the solver output). Note that $v(0,y,z) = \frac{k\nu}{2}(-y^2 + z^2)$ and $w(0,y,z) = -k\nu y z$ are **non-zero**.
  - On $x = 2$: traction $\mathbf{t} = (E k y, 0, 0)$ integrated **exactly** against the P1 surface shape functions on each actual triangular boundary face $T = (p_0, p_1, p_2)$ of area $A$:
    $$f_{a,x} = \int_T N_a(y, z)\, E k y\, dS = \frac{A}{12}\, E k \left(y_a + y_0 + y_1 + y_2\right), \qquad a \in \{0, 1, 2\}.$$
    No lumping and no point loads are used.
  - On $y = \pm 0.5$ and $z = \pm 0.5$: traction-free.
- **Exact global integrals** (independently verified in exact rational arithmetic):
  - Force resultant on $x = 2$: $\mathbf{F} = (0, 0, 0)\text{ N}$.
  - Moment about the origin on $x = 2$: $M_x = 0$, $M_y = 0$, $M_z = -250\,000\text{ N}\cdot\text{m}$.
  - Strain energy: $U = \frac{1}{2}\int_\Omega \sigma : \varepsilon\, dV = 25\text{ J}$.
  - Displacement $L^2$ squared integral: $\int_\Omega |\mathbf{u}|^2\, dV = \frac{1823}{10^{11}}\text{ m}^5$.
  - Stress Frobenius $L^2$ squared integral: $\int_\Omega |\sigma|_F^2\, dV = 1.5 \times 10^{12}\text{ Pa}^2\cdot\text{m}^3$.

### Discrete energy balance and reaction work on prescribed displacements

Let $K u_h = f + r$, where $f$ is the consistent external load vector on $x = 2$ and $r = K u_h - f$ is the nodal reaction vector (non-zero on the Dirichlet DOFs $D$ at $x = 0$, near zero on free DOFs $F$). Because $u_{h,D}$ is non-zero in $v$ and $w$, the discrete work of the support reactions $W_{\text{react}} = r_D^T u_{h,D}$ is **non-zero** in general (whereas in the continuum $\int_{x=0} \mathbf{t}\cdot\mathbf{u}\,dS = 0$ because $t_y = t_z = 0$ and $u = 0$). Consequently:

- The exact discrete energy balance is
  $$2 U_h = u_h^T K u_h = f^T u_h + r_D^T u_{h,D} = W_{\text{ext}} + W_{\text{react}},$$
  **not** $2 U_h = f^T u_h$. Both $W_{\text{ext}}$ and $W_{\text{react}}$ are reported explicitly.
- Note on independence: force, moment, and discrete energy balances computed from recomputed $K u_h$ verify algebraic and post-processing consistency (they follow from the free-DOF residual); independent binding to the solver output is enforced via `reaction_vs_internal_max_rel`, `stress_vs_displacement_max_rel`, `declared_residual` consistency, and the `# equilibrium` header resultants.
- The **energy norm of the error** is evaluated directly by volume integration:
  $$\|e\|_E = \sqrt{\frac{1}{2}\int_\Omega (\sigma_h - \sigma) : (\varepsilon_h - \varepsilon)\, dV}, \qquad \frac{\|e\|_E}{\|u\|_E} = \frac{\|e\|_E}{\sqrt{U}}.$$

---

## 3. Meshes, non-equivalent diagonal families and volume quadrature

- **Refinement ladder (5 modest levels, mandatory):** $m \in \{2, 4, 8, 12, 16\}$ cells across $H$ and $B$, with $n_x = 2m$, $n_y = n_z = m$, cell size $h = 1 / m\text{ m}$:

  | $m$ | $h$ (m) | Nodes | T4 elements | Total DOFs | Free DOFs |
  | ---: | ---: | ---: | ---: | ---: | ---: |
  | 2 | 0.5000 | 45 | 96 | 135 | 108 |
  | 4 | 0.2500 | 225 | 768 | 675 | 600 |
  | 8 | 0.1250 | 1,377 | 6,144 | 4,131 | 3,888 |
  | 12 | 0.0833 | 4,225 | 20,736 | 12,675 | 12,168 |
  | 16 | 0.0625 | 9,537 | 49,152 | 28,611 | 27,744 |

- **Two genuinely non-equivalent conforming tetrahedral families** (6 Kuhn tetrahedra per cube cell, strictly positive signed volume $V_e = h^3 / 6 > 0$):
  1. `kuhn_xyz`: uniform Kuhn decomposition along diagonal $(0,0,0) \to (1,1,1)$ in every cell.
  2. `kuhn_checker`: alternating-parity reflected Kuhn decomposition where cell $(i, j, k)$ is reflected along each axis whose index is odd ($p_x = i \bmod 2$, $p_y = j \bmod 2$, $p_z = k \bmod 2$). Adjacent cells share identical face diagonals on every interior face (strict face-to-face conformity), while the alternating 3D herringbone topology is **not** a global mirror of `kuhn_xyz` and produces genuinely distinct discrete solutions and errors.
- **Exact volume quadrature:** 14-point symmetric positive-weight tetrahedral rule of degree 5 (all interior points, sum of weights $= 1$). Because $u_h - u$ is quadratic on each T4, $|u_h - u|^2$ is degree 4; $|\sigma_h - \sigma|_F^2$ and $(\sigma_h - \sigma):(\varepsilon_h - \varepsilon)$ are degree 2. All volume integrals are therefore integrated without quadrature error (verified against the exact closed-form integrals to `<= 1e-12`).

---

## 4. Pre-registered acceptance criteria

All criteria must pass simultaneously on the unmodified `solid/build/solid` binary (invoked as a black box):

1. **Exact protocol compliance:**
   - Refinement levels must be exactly `m = [2, 4, 8, 12, 16]` for **both** `kuhn_xyz` and `kuhn_checker`, solved with `cg jacobi`.
   - Direct cross-check levels must be exactly `m = [2, 4, 8]` for **both** `kuhn_xyz` and `kuhn_checker`, solved with `ldlt rcm` (`factor_bytes > 0`).
   - `repeat >= 2` for both CG and `--direct` runs, and `threads == 1` (`CATORY_THREADS=1`). Any deviation sets `passed = false`.
2. **Observed convergence orders** on the finest pair ($m = 12 \to 16$) for **both** `kuhn_xyz` and `kuhn_checker`:
   - Displacement $L^2$ error $\|u_h - u\|_{L^2(\Omega)}$: expected $2.0$, accepted $[1.80, 2.20]$. (Note: `comparisons/README.md` measured ~1.79 nodal RMS displacement order on `12 -> 16` for `bending_solid` with $\nu = 0.3$ and point supports; additionally, the dual problem for $L^2$ convergence has mixed Dirichlet/Neumann transitions at the edges of $x = 0$. The `[1.80, 2.20]` window is kept as a falsifiable pre-registered bar matching `plane/validation/bending.py`; if missed, `passed` remains `false` with zero post-hoc adjustment.)
   - Energy norm of error $\|u_h - u\|_E$: expected $1.0$, accepted $[0.90, 1.10]$.
   - Stress Frobenius $L^2$ error $\|\sigma_h - \sigma\|_{L^2(\Omega)}$: expected $1.0$, accepted $[0.90, 1.10]$.
3. **Monotonicity:** Strict decrease of all three errors across $m = 2, 4, 8, 12, 16$ for both families.
4. **Per-level physical and algebraic controls** (every level, family, and solver):
   - `prescribed_u_error_max_m == 0.0` (exact prescribed values at $x = 0$).
   - Independent recomputed free residual $\| (K u_h - f)_F \|_2 / \| (f - K g)_F \|_2 \le 10^{-8}$ (where $g$ holds prescribed values on $D$ and $0$ on $F$).
   - Solver-declared relative residual $\in [0, 10^{-8}]$ and consistent with the recomputed residual within `0.01 * true_res_rhs + 1e-12`.
   - Printed stress and von Mises vs recomputed stress from $u_h$: max error / $\sigma_{\max} \le 10^{-7}$.
   - Printed reactions vs recomputed $K u_h - f$: max error / $F_{\text{scale}} \le 10^{-7}$ ($F_{\text{scale}} = |M_z| / H = 250\,000\text{ N}$).
   - Global force equilibrium (both recomputed and `# equilibrium` header, plus their difference): $|\sum (f + r)_i| / F_{\text{scale}} \le 10^{-7}$ for $i \in \{x, y, z\}$.
   - Global moment equilibrium (both recomputed and `# equilibrium` header, plus their difference): $|\sum (\mathbf{x} \times (f + r))_i| / |M_z| \le 10^{-7}$ for $i \in \{x, y, z\}$.
   - Discrete energy balance $|2 U_h - (f^T u_h + r_D^T u_{h,D})| / (2 U_h) \le 10^{-7}$.
   - Mesh, quadrature, and load integrity: strictly positive signed volume $V_e > 0$ for every element, $|\sum V_e - 2| / 2 \le 10^{-12}$, face area on $x = 2$ equals $1$ to $10^{-12}$, quadrature exactness on exact integrals $\le 10^{-12}$, per-DOF load consistency against exact P1 traction $\le 10^{-10}$, applied load resultant / $F_{\text{scale}} \le 10^{-12}$, applied load moment error / $|M_z| \le 10^{-12}$.
   - Determinism: `identical_output_across_runs == True` across `repeat >= 2` runs (both CG and `--direct`).
5. **CG vs direct (`--direct`) cross-check** on $m \in \{2, 4, 8\}$ for both families:
   - Verified `cg jacobi` vs `ldlt rcm` (`factor_bytes > 0`).
   - Relative $L^2$ displacement difference $\le 10^{-7}$.
   - Relative energy norm difference $\le 10^{-7}$.
   - Max nodal displacement difference / $\max |u_{\text{direct}}| \le 10^{-7}$.
   - Max stress difference / $\sigma_{\max} \le 10^{-7}$.
6. **Negative controls (`test_bending.py`):** The independent verifier and verdict logic must reject perturbed displacements, violated Dirichlet supports, perturbed stresses or von Mises, perturbed reactions, bogus `# equilibrium` header resultants, mismatched declared residual, NaN and Inf, malformed/truncated/reordered output, inverted tetrahedra, statically equivalent lumped loads (same $M_z$, non-consistent nodal distribution), wrong material/domain, non-compliant protocol plans (`m=16` omitted, direct levels incomplete, `repeat=1`, `threads!=1`, wrong `solver_method`), and degraded/non-monotone convergence orders.

---

## 5. Pre-registered limits

- Single geometry ($L=2, H=1, B=1\text{ m}$) and single isotropic material ($E=30\text{ GPa}, \nu=0.2$).
- Two structured Kuhn tetrahedral families (`kuhn_xyz`, `kuhn_checker`) only; no unstructured, curved, or adaptively refined meshes.
- Linear isotropic small-strain T4 elasticity only; no T10/H8, plasticity, hyperelasticity, contact, or thermoelasticity.
- Modest problem sizes (up to 27,744 free DOFs, single-threaded): this is a spatial convergence verification, not a 1M-DOF scaling or multithreading benchmark.
- Wall-clock times are recorded for provenance only and carry no performance claim.
