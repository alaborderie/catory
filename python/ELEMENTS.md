# Éléments d'ordre supérieur, axisymétrie, qualité et dynamique transitoire

Ce guide couvre les modules Python d'analyse dense livrés avec le paquet :
éléments quadratiques T6 (2D) et T10 (3D), hexaèdres H8 (3D), élasticité
axisymétrique 2D de `PlaneModel`, diagnostic `mesh_quality`, et dynamique
transitoire 2D/3D avec export ParaView PVD. Tous les modules d'analyse de ce guide
(`t6`, `t10`, `h8`, `quality`, `dynamics2d`, `dynamics3d`) sont écrits en
Python standard, sans dépendance externe et sans appel aux binaires Blood ;
seule l'élasticité axisymétrique passe par le binaire compilé `plane`.
Indices Python à 0, unités SI.

## T6 : triangle quadratique 2D (`catory.t6`)

`t3_to_t6(mesh) -> MeshT6` promeut un `catory.Mesh` 2D T3 en maillage T6
conforme. Les sommets d'origine conservent leurs indices `0..n_t3-1` ; chaque
arête distincte reçoit un nœud milieu créé dans l'ordre de première rencontre
en parcourant les cellules et les arêtes `(n0,n1)`, `(n1,n2)`, `(n2,n0)`.
Une cellule T6 est `(n0, n1, n2, m01, m12, m20)` (VTK
`VTK_QUADRATIC_TRIANGLE = 22`). Les triangles d'aire nulle ou non finie sont
refusés.

```python
import catory

mesh_t6 = catory.t3_to_t6(catory.rectangle(1.0, 0.1, 8, 2))
fixed = [(node, axis) for node, (x, _) in enumerate(mesh_t6.points)
         if x <= 1e-12 for axis in ("x", "y")]
tip = [node for node, (x, _) in enumerate(mesh_t6.points)
       if abs(x - 1.0) <= 1e-12]
result = catory.solve_t6(
    mesh_t6,
    young_Pa=210e9,
    poisson=0.3,
    thickness_m=0.01,
    plane_strain=False,
    fixed_dofs=fixed,
    nodal_forces={(node, "x"): 1.0 for node in tip},
)
result.write_vtu(mesh_t6, "t6.vtu")
```

`solve_t6(mesh, *, young_Pa, poisson, thickness_m=1.0, plane_strain=False,
fixed_dofs=(), nodal_forces=None) -> T6Result` :

- `mesh` doit être un `MeshT6` valide (pas un `catory.Mesh`) ; les éléments
  dupliqués (même ensemble de 6 nœuds) ou avec nœuds répétés sont refusés, et
  le jacobien isoparamétrique doit être strictement positif aux points de
  contrôle et aux 3 points de Hammer (quadrature exacte pour les polynômes de
  degré 2).
- `fixed_dofs` accepte un dictionnaire `{(node, axis): valeur}` avec
  déplacements imposés éventuellement **non nuls**, ou un itérable de paires
  `(node, axis)` pour des appuis nuls. Axes `"x"`, `"y"` ou `0`, `1`.
- `nodal_forces=None` ou dictionnaire `{(node, axis): force}` en N ; les
  contributions sur un même DDL sont sommées avec `fsum`.
- Plan : contrainte plane par défaut, déformation plane si `plane_strain=True`.
  `young_Pa > 0`, `thickness_m > 0`, `-1 < poisson < 0.5` avec marge `>= 1e-6`
  aux bornes singulières.
- **Limite dense : 300 DDL libres** (`DENSE_DOF_LIMIT = 300`) ; au-delà,
  `ModelError`. Un mécanisme ou une matrice non définie positive lève
  `ModelError` ; un résidu relatif `> 1e-10` ou un déséquilibre global
  (forces/moment, tolérance relative `1e-8`) lève `SolveFailed`.

`T6Result` contient `displacements` et `reactions` (par nœud, `(ux, uy)` et en
N), `element_stresses_Pa` (par élément, `(sxx, syy, sxy, von_mises)` évaluées au
centroïde), `n_nodes`, `n_elements`, `n_free_dofs`, `plane_strain`,
`relative_residual`, `sum_fx_N`, `sum_fy_N`, `sum_mz_Nm`, et `to_dict()`.
`write_vtu(mesh, path)` exige le `MeshT6` correspondant et écrit les champs
nodaux `displacement_m`, `reaction_N` (X, Y, Z) et les champs par cellule
`stress_Pa` (XX, YY, XY) et `von_mises_Pa`, avec le type de cellule 22. Les
liens symboliques sont refusés.

## T10 : tétraèdre quadratique 3D (`catory.t10`)

`t4_to_t10(mesh) -> MeshT10` promeut un `catory.Mesh` 3D T4. Les sommets
conservent leurs indices ; chaque arête partagée reçoit un nœud milieu créé
dans l'ordre de première rencontre. L'ordre d'une cellule T10 est
`(n0, n1, n2, n3, m01, m12, m20, m03, m13, m23)` (VTK
`VTK_QUADRATIC_TETRA = 24`), les arêtes étant parcourues dans l'ordre
`(0,1), (1,2), (2,0), (0,3), (1,3), (2,3)`. Les tétraèdres de volume nul ou
non fini sont refusés par la promotion ; le solveur exige un jacobien strictement
positif aux points de contrôle (sommets, milieux d'arêtes, centroïde) et aux 4
points de quadrature de Hammer-Stroud.

```python
mesh_t10 = catory.t4_to_t10(catory.box(1.0, 0.1, 0.1, 2, 1, 1))
fixed = [(node, axis) for node, point in enumerate(mesh_t10.points)
         if point[0] <= 1e-12 for axis in ("x", "y", "z")]
tip = [node for node, point in enumerate(mesh_t10.points)
       if abs(point[0] - 1.0) <= 1e-12]
result = catory.solve_t10(
    mesh_t10,
    young_Pa=210e9,
    poisson=0.3,
    fixed_dofs=fixed,
    nodal_forces={(node, "x"): 1.0 for node in tip},
)
result.write_vtu(mesh_t10, "t10.vtu")
```

`solve_t10(mesh, *, young_Pa, poisson, fixed_dofs=(), nodal_forces=None) ->
T10Result` : pas d'épaisseur (solide 3D), même convention que T6 pour
`fixed_dofs` (mapping avec valeurs non nulles autorisées, ou itérable homogène
nul) et `nodal_forces` ; axes `"x"`, `"y"`, `"z"` ou `0`, `1`, `2`. Limite
dense : **360 DDL libres** (`DENSE_DOF_LIMIT = 360`). `T10Result` contient
`displacements`, `reactions`, `element_stresses_Pa`
`(sxx, syy, szz, sxy, syz, szx, von_mises)` au centroïde, `n_nodes`,
`n_elements`, `n_free_dofs`, `relative_residual`, les six résultantes
`sum_fx_N`, `sum_fy_N`, `sum_fz_N`, `sum_mx_Nm`, `sum_my_Nm`, `sum_mz_Nm` et
`to_dict()`. Le solveur vérifie le résidu relatif (`1e-10`) et l'équilibre
global force/moment (`1e-8`). `write_vtu(mesh, path)` exige le `MeshT10`
correspondant, écrit `displacement_m`, `reaction_N` (nodaux), `stress_Pa`
(XX, YY, ZZ, XY, YZ, XZ) et `von_mises_Pa` (par cellule), un `FieldData`
(`n_nodes`, `n_elements`, `n_free_dofs`, `relative_residual`, résultantes) et
le type de cellule 24.

## H8 : hexaèdre linéaire 3D (`catory.h8`)

`box_h8(lx, ly, lz, nx, ny, nz) -> MeshH8` construit un maillage structuré sur
`[0, lx] x [0, ly] x [0, lz]` ; `lx, ly, lz > 0`, `nx, ny, nz` entiers `>= 1`
et `<= 1_000_000`. Les points sont ordonnés avec `x` le plus rapide, puis `y`,
puis `z`. Chaque cellule suit l'ordre `VTK_HEXAHEDRON = 12` : face inférieure
`(n0,n1,n2,n3)` à `zeta = -1` dans le sens trigonométrique vue du dessus,
face supérieure `(n4,n5,n6,n7)` à `zeta = +1` au-dessus.

```python
mesh_h8 = catory.box_h8(1.0, 0.1, 0.1, 4, 1, 1)
fixed = [(node, axis) for node, point in enumerate(mesh_h8.points)
         if point[0] == 0.0 for axis in ("x", "y", "z")]
tip = [node for node, point in enumerate(mesh_h8.points)
       if abs(point[0] - 1.0) <= 1e-12]
result = catory.solve_h8(
    mesh_h8,
    young_Pa=210e9,
    poisson=0.3,
    fixed_dofs=fixed,
    nodal_forces={(node, "x"): 1.0 for node in tip},
)
result.write_vtu(mesh_h8, "h8.vtu")
```

`solve_h8(mesh, *, young_Pa, poisson, fixed_dofs=(), nodal_forces=None) ->
H8Result` : formulation isoparamétrique trilinéaire sur `[-1, 1]^3` avec
quadrature de Gauss 2x2x2 (8 points, poids 1). `fixed_dofs` accepte des
valeurs non nulles en mapping ou un itérable homogène nul ; `nodal_forces` en
N. Limite dense : **360 DDL libres**. En plus de la positivité du jacobien aux
8 coins, au centroïde et aux 8 points de Gauss (éléments inversés, dégénérés
ou concaves refusés), le solveur vérifie explicitement que chaque composante
connexe bloque les 6 modes de corps rigide via `fixed_dofs` (`ModelError`
sinon). `H8Result` a la même structure que `T10Result` (displacements,
reactions, stresses à 7 composantes, compteurs, `relative_residual`, six
résultantes, `to_dict()`). `write_vtu(mesh, path)` exige le `MeshH8`
correspondant et écrit `displacement_m`, `reaction_N`, `stress_Pa`,
`von_mises_Pa` avec le type de cellule 12 (sans `FieldData`).

## Q4 : quadrilatère bilinéaire 2D (`catory.q4`)

`rectangle_q4(lx, ly, nx, ny) -> MeshQ4` construit un maillage structuré sur
`[0, lx] x [0, ly]` ; `lx, ly > 0`, `nx, ny` entiers entre `1` et `1_000_000`.
Les points sont ordonnés avec `x` le plus rapide, puis `y` ; chaque cellule
suit l'ordre `VTK_QUAD = 9` contre les aiguilles d'une montre
`(n(i,j), n(i+1,j), n(i+1,j+1), n(i,j+1))`. `MeshQ4(points, cells)` accepte
aussi un maillage personnalisé de quadrilatères à 4 nœuds.

```python
import catory

mesh = catory.rectangle_q4(1.0, 0.1, 4, 1)
left = sorted((node for node, (x, _) in enumerate(mesh.points)
               if abs(x) <= 1e-12), key=lambda n: mesh.points[n][1])
right = sorted((node for node, (x, _) in enumerate(mesh.points)
                if abs(x - 1.0) <= 1e-12), key=lambda n: mesh.points[n][1])
fixed = {(node, "x"): 0.0 for node in left}
fixed[(left[0], "y")] = 0.0
result = catory.solve_q4(
    mesh, young_Pa=210e9, poisson=0.3, thickness_m=0.01,
    fixed_dofs=fixed,
    nodal_forces={(node, "y"): -1.0 / len(right) for node in right},
)
print(result.displacements[right[0]], result.element_stresses_Pa[0])
result.write_vtu(mesh, "q4.vtu")
```

`solve_q4(mesh, *, young_Pa, poisson, thickness_m=1.0, plane_strain=False,
fixed_dofs=(), nodal_forces=None) -> Q4Result` : formulation isoparamétrique
bilinéaire sur `[-1, 1]^2` avec quadrature de Gauss 2x2 (4 points, poids 1 ;
exacte sur les parallélogrammes). `fixed_dofs` accepte un mapping `{(node, axis): valeur}` avec déplacements
imposés non nuls ou un itérable homogène nul ; axes `"x"`, `"y"` ou `0`, `1`.
`nodal_forces` est un mapping `{(node, axis): force}` en N (ou `None`).
Contrainte plane par défaut, déformation plane si `plane_strain=True`.
Contrôles : `young_Pa > 0`, `thickness_m > 0`,
`1 + poisson >= 1e-6` et `1 - 2 poisson >= 1e-6`, jacobien strictement positif
aux 4 coins, au centroïde et aux 4 points de Gauss (éléments dégénérés,
inversés, concaves ou dupliqués refusés), et modes de corps rigide bloqués par
composante connexe via `fixed_dofs` (`ModelError` sinon). **Limite dense :
300 DDL libres**. `Q4Result` contient `displacements` et `reactions`
`(ux, uy)` / `(rx, ry)` par nœud, `element_stresses_Pa` par élément
`(sxx, syy, sxy, von_mises)` évaluées au centroïde en Pa, `relative_residual`,
`equilibrium_N`, `moment_equilibrium_N_m`, `plane_strain`, `thickness_m`,
`n_nodes`, `n_elements`, `n_free_dofs` et `to_dict()`. En déformation plane,
`szz = nu (sxx + syy)` sert au calcul de von Mises mais n'est pas stockée dans
`element_stresses_Pa`. Les surcharges ou déplacements prescrits sous-normaux,
les débordements, un résidu relatif `> 1e-10` ou un déséquilibre global
au-delà de `1e-8` relatif lèvent `SolveFailed`. `write_vtu(mesh, path)` exige
le `MeshQ4` correspondant et écrit `displacement_m`, `reaction_N` (X, Y, Z avec
Z nul), `stress_Pa` (XX, YY, XY) et `von_mises_Pa`, avec le type de cellule 9 ;
les liens symboliques et la cible partagée `/tmp/catory-heavy.lock` sont
refusés.

## Q8 : quadrilatère quadratique 2D (`catory.q8`)

`q4_to_q8(mesh) -> MeshQ8` promeut un `MeshQ4` conforme en maillage Q8
conforme. Les sommets d'origine conservent leurs indices `0..n_q4-1` ; chaque
arête distincte reçoit un nœud milieu créé dans l'ordre de première rencontre
en parcourant les cellules et les arêtes `(n0,n1)`, `(n1,n2)`, `(n2,n3)`,
`(n3,n0)`. Les arêtes partagées réutilisent le même milieu. Une cellule Q8 est
`(n0, n1, n2, n3, m01, m12, m23, m30)` (VTK
`VTK_QUADRATIC_QUAD = 23`). La promotion vérifie le jacobien Q4 (éléments
dégénérés, concaves, inversés ou dupliqués refusés par `ModelError`) et ne
modifie jamais le maillage d'entrée.

```python
import catory

mesh = catory.q4_to_q8(catory.rectangle_q4(1.0, 0.1, 4, 1))
left = sorted((node for node, (x, _) in enumerate(mesh.points)
               if abs(x) <= 1e-12), key=lambda n: mesh.points[n][1])
right = sorted((node for node, (x, _) in enumerate(mesh.points)
                if abs(x - 1.0) <= 1e-12), key=lambda n: mesh.points[n][1])
fixed = {(node, "x"): 0.0 for node in left}
fixed[(left[0], "y")] = 0.0
weights = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
forces = {(node, "y"): -weight
          for node, weight in zip(right, weights)}
result = catory.solve_q8(
    mesh, young_Pa=210e9, poisson=0.3, thickness_m=0.01,
    fixed_dofs=fixed, nodal_forces=forces,
)
print(result.displacements[right[-1]], result.element_stresses_Pa[0])
result.write_vtu(mesh, "q8.vtu")
```

`solve_q8(mesh, *, young_Pa, poisson, thickness_m=1.0, plane_strain=False,
fixed_dofs=(), nodal_forces=None) -> Q8Result` : mêmes arguments, conventions
et gardes que `solve_q4` ; formulation isoparamétrique sérendipité quadratique
sur `[-1, 1]^2` avec quadrature de Gauss 3x3 (9 points, exacte jusqu'au degré
5), jacobien strictement positif aux 4 coins, aux 4 milieux d'arêtes, au
centroïde et aux 9 points de Gauss. **Limite dense : 300 DDL libres**.
`Q8Result` a la même structure que `Q4Result` : déplacements, réactions,
`element_stresses_Pa` `(sxx, syy, sxy, von_mises)` au centroïde, compteurs,
`relative_residual`, `equilibrium_N`, `moment_equilibrium_N_m`,
`plane_strain`, `thickness_m` et `to_dict()`. `write_vtu(mesh, path)` exige le
`MeshQ8` correspondant et écrit les mêmes champs avec le type de cellule 23.

## Élasticité axisymétrique 2D (`PlaneModel(..., axisymmetric=True)`)

`PlaneModel(mesh, young, poisson, thickness=None, ..., axisymmetric=True)`
sélectionne l'élasticité linéaire axisymétrique T3 en coordonnées
`(r, z) = (x, y)` via le binaire compilé `plane` (voir aussi
[plane/README.md](../plane/README.md)). `thickness` doit être omis ; il est
refusé avec `axisymmetric=True`. Sont également refusés atomiquement :
`plane_strain`, `plastic`/`plastic_elements`/`plastic_element`/`assign_plastic`,
`mazars`, `at2`/`at2_spectral`/`at2_cracks`/`at2_platen`, `hyperelastic`,
`friction`/`frictions`, et `thermal_expansion`. Les fractions ordonnées et
`assign_material` par cellule restent disponibles.

Formulation Blood : trois points de Gauss intérieurs, matrice constitutive
isotrope 3D dans l'ordre `(eps_rr, eps_zz, eps_tt, gamma_rz)` avec
`eps_tt = u_r / r`, intégration sur `2 pi` radians. Les forces et réactions
nodales sont des forces totales d'anneau en N. Le maillage doit avoir des
rayons `r >= 0`, un rayon de centroïde strictement positif et une sécurité
numérique sur `r_c` ; le binaire impose `u_r = 0` sur l'axe `r = 0` et refuse
un déplacement radial prescrit non nul sur un nœud de l'axe. Le contrôle des
appuis exige au moins un DDL `z` fixé par composante connexe (seul mouvement
de corps rigide d'un solide axisymétrique : translation axiale uniforme). Les
surcharges non compatibles et les erreurs de solveur remontent via
`ModelError`, `InputRejected`, `SolveFailed` ou `SolverError` selon le cas.

Le résultat (`MechanicalResult`) porte `hypothesis == "axisymmetric"`,
`displacement` en m, `reaction` en N, `stress` par cellule `(srr, szz, srz)` (à
`r_c`), `stress_tt` (contrainte circonférentielle, Pa), `stress_zz` vide,
`von_mises`, et `equilibrium` avec les clés `sum_fr_N` et `sum_fz_N`. En
axisymétrie `sum_fz_N` se referme à zéro tandis que `sum_fr_N` égale la
résultante intégrée de la contrainte circonférentielle
`integral sigma_tt / r dV`. `write_vtu` écrit `stress_Pa` avec
`XX = srr`, `YY = szz`, `ZZ = stt`, `XY = srz` et ajoute `stress_tt_Pa`.
L'analyse modale `modal_2d_from_model` refuse les modèles axisymétriques.

## Qualité de maillage (`catory.mesh_quality`)

`mesh_quality(mesh, *, min_angle_deg=None, max_angle_deg=None,
max_aspect_ratio=5.0, min_mean_ratio=0.3) -> MeshQualityReport` est un
diagnostic géométrique strictement en lecture seule, limité aux maillages
`catory.Mesh` de simplexes **T3 (2D) et T4 (3D)** — pas T6, T10 ni H8, et pas
de conversion automatique. Les coordonnées sont traitées en rationnels exacts
puis normalisées par la plus grande arête, ce qui rend les métriques
invariantes par permutation des sommets (au bit près).

Seuils par défaut : angles `15`/`150` degrés en 2D (angles intérieurs) et
`10`/`165` degrés en 3D (angles dièdres ; l'angle dièdre régulier vaut
`arccos(1/3)` ≈ 70,53°), `max_aspect_ratio=5.0`, `min_mean_ratio=0.3`. Un
élément est signalé si `element.min_angle_deg < min_angle_deg`,
`element.max_angle_deg > max_angle_deg`,
`element.aspect_ratio > max_aspect_ratio` ou
`element.mean_ratio < min_mean_ratio`. Les seuils doivent être finis :
`0 < min_angle < 60` et `60 < max_angle < 180` en 2D,
`0 < min_angle < arccos(1/3)` et `arccos(1/3) < max_angle < 180` en 3D,
`max_aspect_ratio >= 1`, `0 < min_mean_ratio <= 1`.

`ElementQuality` expose `element_index`, `measure` (aire en m² ou volume en m³),
`min_edge_m`, `max_edge_m`, `min_angle_deg`, `max_angle_deg`, `aspect_ratio`
(`>= 1`), `mean_ratio` (`<= 1`, vaut 1 pour l'élément régulier) et `to_dict()`.
`MeshQualityReport` expose `dimension`, `element_count`, `min_measure`,
`max_measure`, `measure_ratio` (`max_measure / min_measure`), `min_angle_deg`,
`max_angle_deg`, `max_aspect_ratio`, `min_mean_ratio`, `median_mean_ratio`,
`flagged_elements` (triés par `mean_ratio` croissant, `aspect_ratio`
décroissant, angle minimal croissant puis indice), `elements` (dans l'ordre des
cellules) et `to_dict()`. Un élément dégénéré, un angle indéterminé ou un
débordement de mesure/aspect lève `ModelError`. Le maillage n'est jamais
modifié.

## Dynamique transitoire 2D T3 et 3D T4 (`dynamics2d`, `dynamics3d`)

Solveurs denses implicites de Newmark-beta en Python standard pour maillages
T3 (2D) et T4 (3D), avec masse cohérente ou concentrée, amortissement de
Rayleigh `C = rayleigh_alpha * M + rayleigh_beta * K` et facteurs de Newmark
réglables (`beta=0.25`, `gamma=0.5` par défaut ; `beta > 0`, `gamma >= 0.5`).
L'accélération initiale est obtenue par l'équilibre exact à `t = 0`, puis la
matrice effective

```
K_eff = K + (gamma / (beta * dt)) C + (1 / (beta * dt^2)) M
```

est factorisée une fois par Cholesky et réutilisée à chaque pas constant.

```python
import catory

mesh = catory.rectangle(1.0, 0.05, 10, 1)
fixed = [(node, "y") for node in range(len(mesh.points))]
fixed += [(node, "x") for node, (x, _) in enumerate(mesh.points)
          if x <= 1e-15]
tip = [node for node, (x, _) in enumerate(mesh.points)
       if abs(x - 1.0) <= 1e-12]
result = catory.solve_transient_2d(
    mesh,
    young_Pa=210e9,
    poisson=0.3,
    density_kg_m3=7850.0,
    thickness_m=0.01,
    plane_strain=False,              # 2D seulement
    fixed_dofs=fixed,
    dt_s=1e-6,
    n_steps=20,
    initial_displacements=None,
    initial_velocities=None,
    nodal_forces=lambda t: {(node, "x"): -1.0e3 * t for node in tip},
    mass_formulation="consistent",   # ou "lumped"
    rayleigh_alpha=0.0,
    rayleigh_beta=0.0,
    beta=0.25,
    gamma=0.5,
)
print(len(result.steps), result.steps[0].time_s, result.steps[-1].total_energy_J)
result.write_pvd(mesh, "dynamic.pvd")
```

`solve_transient_2d(mesh, *, young_Pa, poisson, density_kg_m3,
thickness_m=1.0, plane_strain=False, fixed_dofs=(), dt_s, n_steps,
initial_displacements=None, initial_velocities=None, nodal_forces=None,
mass_formulation="consistent", rayleigh_alpha=0.0, rayleigh_beta=0.0,
beta=0.25, gamma=0.5) -> TransientResult2D`.

`solve_transient_3d(mesh, *, young_Pa, poisson, density_kg_m3, fixed_dofs=(),
dt_s, n_steps, initial_displacements=None, initial_velocities=None,
nodal_forces=None, mass_formulation="consistent", rayleigh_alpha=0.0,
rayleigh_beta=0.0, beta=0.25, gamma=0.5) -> TransientResult3D` (pas
d'épaisseur ni de `plane_strain`).

- Appuis : `fixed_dofs` est un mapping `{(node, axis): 0.0}` ou un itérable de
  paires `(node, axis)` ; seuls des déplacements prescrits **nuls** sont
  admis (`ModelError` sinon), et un champ initial non nul sur un DDL fixé est
  refusé. Axes 2D `"x"`/`"y"`, 3D `"x"`/`"y"`/`"z"` (ou indices).
- Champs initiaux : `initial_displacements` et `initial_velocities` sont des
  mappings `{(node, axis): valeur}` ou `None` (zéro), en m et m/s.
- Charges : `nodal_forces` vaut `None`, un mapping constant en N, ou un
  appelable `f(t)` retournant un mapping, évalué à `t = 0` puis à chaque
  instant `k * dt_s` (en s). Les composantes sur DDL fixes sont ignorées.
- `n_steps` est un entier entre `1` et `100000`. Le résultat contient
  `n_steps + 1` pas : le pas 0 à `t = 0` (état initial et accélération exacte)
  puis les pas `1..n_steps`. Le temps vaut `pas * dt_s`.
- Masses : mêmes formules cohérentes/concentrées que l'analyse modale (§ guide
  [MODAL.md](MODAL.md)). `total_mass_kg = rho * thickness * aire` (2D) ou
  `rho * volume` (3D).
- Maillage : T3 d'aire strictement positive en 2D, T4 de volume strictement
  positif (orientation positive requise) en 3D. Poisson `-1 < nu < 0.5` avec
  marge `>= 1e-6`, `young_Pa > 0`, `density_kg_m3 > 0`, `dt_s > 0`,
  `rayleigh_alpha >= 0`, `rayleigh_beta >= 0`, `beta > 0`, `gamma >= 0.5`.
  Les pas de temps conduisant à des coefficients Newmark non finis ou hors
  plage sont refusés par `ModelError`.
- **Limite dense : 240 DDL libres** dans les deux solveurs. Chaque pas est
  vérifié a posteriori : résidu dynamique relatif `<= 1e-10` et énergies
  finies, sinon `SolveFailed`.

`DynamicStep2D`/`DynamicStep3D` (immuables) exposent `step`, `time_s`,
`displacements`, `velocities`, `accelerations` (par nœud, tuples 2D/3D),
`kinetic_energy_J`, `strain_energy_J`, `total_energy_J`, `max_displacement_m`,
`relative_residual` et `to_dict()`. `TransientResult2D` expose `steps`,
`dt_s`, `n_nodes`, `n_elements`, `n_free_dofs`, `plane_strain`,
`mass_formulation`, `rayleigh_alpha`, `rayleigh_beta`, `total_mass_kg`,
`to_dict()` ; `TransientResult3D` a les mêmes champs sans `plane_strain`.
Les énergies sont `T = 1/2 v^T M v`, `U = 1/2 u^T K u` et `T + U`.

### Export ParaView `.pvd`

`result.write_pvd(mesh, path, *, cell_groups=None)` (méthode des deux résultats
de dynamique transitoire) écrit une collection ParaView PVD et un VTU par pas,
y compris le pas 0 à `t = 0`. `path` désigne le fichier `.pvd` à créer ; le
parent doit exister et être un répertoire. Les images sont écrites dans un
sous-répertoire voisin `{stem}_vtu_{12 hex}` avec les noms déterministes
`step_000000.vtu`, `step_000001.vtu`, ... ; le PVD référence ces fichiers par
chemins relatifs et porte `timestep = repr(float(time_s))`. Chaque trame
contient les champs nodaux `displacement_m`, `velocity_m_s`,
`acceleration_m_s2` (composantes X, Y, Z ; Z nul en 2D), les masques
`group_<nom>` optionnels par cellule, et les champs `step`, `time_s`,
`kinetic_energy_J`, `strain_energy_J`, `total_energy_J` dans `FieldData`.

L'écriture du PVD est atomique (fichier temporaire puis `os.replace`) et le
répertoire de trames est supprimé si une erreur survient. Sont refusés par
`ModelError` : maillage non `catory.Mesh`, mauvaise dimension, tailles ou
géométrie (empreinte SHA-256) différentes du résultat, chemin invalide ou
parent absent, cible répertoire, liens symboliques sur le chemin ou ses
ancêtres, et la cible partagée `/tmp/catory-heavy.lock` (ou un fichier
identique). Une histoire invalide (pas non consécutifs, temps non croissants,
champs malformés ou non finis) lève `OutputError`. `write_pvd` retourne le
`Path` cible du PVD. `cell_groups` est un mapping `{nom: CellGroup}` comme pour
`write_vtu`.

## Limites communes

Ces modules sont conçus pour la validation, le prototypage et les petits ou
moyens maillages (facteurs denses en `O(n^2)` mémoire, factorisation en
`O(n^3)`) sans dépendance externe. Les limites de DDL libres sont explicites :
`240` pour modal (T3/T4/H8) et dynamique transitoire, `300` pour T6, Q4 et Q8,
`360` pour T10 et H8 statique. Aucun de ces solveurs Python denses ne remplace
les solveurs Blood compilés pour les grands maillages ; il n'y a ni estimation
d'erreur, ni maillage adaptatif, ni parallélisation. La qualité de maillage
n'est calculée que pour T3/T4 et n'influence pas automatiquement les solveurs.
Les exemples et tests correspondants sont dans `python/tests/test_modal_2d.py`,
`test_modal_3d.py`, `test_modal_h8.py`, `test_buckling_2d.py`,
`test_buckling_3d.py`, `test_t6.py`, `test_t10.py`, `test_h8.py`,
`test_q4.py`, `test_q8.py`, `test_axisymmetric.py`, `test_mesh_quality.py`,
`test_dynamics_2d.py`, `test_dynamics_3d.py` et `test_dynamics_pvd.py`.
