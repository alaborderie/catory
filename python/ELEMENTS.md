# Éléments, conduction thermique, axisymétrie, qualité, dynamique transitoire et réponse harmonique

Ce guide couvre la matrice complète des **7 éléments continus** livrés avec le
paquet Python — T3, T6, Q4, Q8, T4, T10 et H8 — pour les six analyses du paquet :
l'élasticité statique, l'analyse modale, le flambement linéaire, la conduction
thermique stationnaire et transitoire, la dynamique transitoire 2D/3D avec
export ParaView PVD/VTU et la réponse harmonique en régime permanent (FRF). Il
documente aussi l'élasticité axisymétrique 2D de `PlaneModel` et le diagnostic
`mesh_quality`.

Tous les modules d'analyse denses de ce guide (`t6`, `t10`, `h8`, `q4`, `q8`,
`thermal_q4`, `thermal_h8`, `thermal_t6`, `thermal_q8`, `thermal_t10`,
`harmonic`, `harmonic_q4_h8`, `harmonic_quadratic`, `dynamics2d`, `dynamics3d`,
`dynamics_q4_h8`, `dynamics_quadratic`, `quality`, `quality_elements`,
`gmsh_elements`) sont écrits en Python standard, sans dépendance externe et
sans appel aux binaires Blood. Seules
l'élasticité statique T3/T4 de `PlaneModel`/`SolidModel`, la conduction T3/T4
de `ThermalModel` et l'élasticité axisymétrique passent par les binaires
compilés `plane`, `solid` et `thermal`. Indices Python à 0, unités SI.

## Matrice des 7 éléments continus

| Élément | VTK | Élasticité statique | Analyse modale | Flambement linéaire | Conduction thermique | Dynamique transitoire | Réponse harmonique |
| --- | ---: | --- | --- | --- | --- | --- | --- |
| **T3** triangle linéaire 2D | 5 | `PlaneModel` (binaire `plane`) | `solve_modal_2d`, `modal_2d_from_model` (voir [MODAL.md](MODAL.md)) | `solve_buckling_2d` (voir [BUCKLING.md](BUCKLING.md)) | `ThermalModel` (binaire `thermal`), stationnaire et transitoire | `solve_transient_2d` (section ci-dessous) | `solve_harmonic_2d` (voir [HARMONIC.md](HARMONIC.md)) |
| **T6** triangle quadratique 2D | 22 | `solve_t6` | `solve_modal_t6` | `solve_buckling_t6` | `solve_thermal_t6`, `solve_thermal_transient_t6` | `solve_transient_t6` | `solve_harmonic_t6` |
| **Q4** quadrilatère bilinéaire 2D | 9 | `solve_q4` | `solve_modal_q4` | `solve_buckling_q4` | `solve_thermal_q4`, `solve_thermal_transient_q4` | `solve_transient_q4` | `solve_harmonic_q4` |
| **Q8** quadrilatère quadratique 2D | 23 | `solve_q8` | `solve_modal_q8` | `solve_buckling_q8` | `solve_thermal_q8`, `solve_thermal_transient_q8` | `solve_transient_q8` | `solve_harmonic_q8` |
| **T4** tétraèdre linéaire 3D | 10 | `SolidModel` (binaire `solid`) | `solve_modal_3d`, `modal_3d_from_model` (voir [MODAL.md](MODAL.md)) | `solve_buckling_3d` (voir [BUCKLING.md](BUCKLING.md)) | `ThermalModel` (binaire `thermal`), stationnaire et transitoire | `solve_transient_3d` (section ci-dessous) | `solve_harmonic_3d` (voir [HARMONIC.md](HARMONIC.md)) |
| **T10** tétraèdre quadratique 3D | 24 | `solve_t10` | `solve_modal_t10` | `solve_buckling_t10` | `solve_thermal_t10`, `solve_thermal_transient_t10` | `solve_transient_t10` | `solve_harmonic_t10` |
| **H8** hexaèdre trilinéaire 3D | 12 | `solve_h8` | `solve_modal_h8` | `solve_buckling_h8` | `solve_thermal_h8`, `solve_thermal_transient_h8` | `solve_transient_h8` | `solve_harmonic_h8` |

Les solveurs T3/T4 statiques et thermiques sont les chemins compilés
`PlaneModel`, `SolidModel` et `ThermalModel` (solveur creux Blood) ; tous les
autres chemins du tableau — notamment l'analyse modale, le flambement, la
réponse harmonique et la dynamique transitoire pour les sept éléments — sont
des solveurs denses Python standard. Les portiques et treillis (éléments de
barre/poutre, sans maillage continu) sont documentés séparément dans
[STRUCTURES.md](STRUCTURES.md).

## Certification de positivité du jacobien

Les solveurs refusent un élément dégénéré, inversé, concave ou localement
inversé par `ModelError`. Deux niveaux de contrôle sont distingués :

- **Certification globale exacte** (le déterminant du jacobien est un
  polynôme sur l'élément de référence ; le minimum est borné sur tout le
  domaine fermé, pas seulement en quelques points) :
  - **T6** : `solve_thermal_t6`, `solve_thermal_transient_t6`,
    `solve_buckling_t6`, `solve_harmonic_t6` et `solve_transient_t6`
    reconstruisent les coefficients exacts du polynôme quadratique
    `det J(xi, eta)` à partir des sommets et des milieux d'arêtes, puis
    vérifient le minimum global sur le triangle fermé : sommets, points
    stationnaires des trois arêtes et point stationnaire intérieur. Le seuil
    est `1e-12 * max_det`.
  - **Q8** : `solve_q8`, `solve_modal_q8`, `solve_buckling_q8`,
    `solve_thermal_q8`, `solve_thermal_transient_q8`, `solve_harmonic_q8` et
    `solve_transient_q8` convertissent `det J` en base de Bernstein-Bézier
    bicubique 4x4 sur `[0, 1]^2` et appliquent une subdivision adaptative de
    de Casteljau jusqu'à certifier `det J > 1e-12 * max_det` partout sur le
    carré fermé. Le maillage est refusé si la profondeur ou le nombre de patchs
    ne permet pas de certifier.
  - **T10** : `solve_buckling_t10`, `solve_thermal_t10`,
    `solve_thermal_transient_t10`, `solve_harmonic_t10` et
    `solve_transient_t10` calculent les 20 coefficients de Bernstein-Bézier
    cubiques (lattice tétraédrique 20x20) de `det J` sur le tétraèdre de
    référence et subdivisent chaque tétraèdre en 8 jusqu'à certifier
    `det J > 1e-12 * max_det` partout. Le tétraèdre est refusé si la
    certification n'aboutit pas.
- **Contrôles en points finis** (strictement positifs aux points testés, sans
  preuve polynomiale globale) :
  - **T3/T4** : aire T3 strictement positive / volume T4 non nul selon le
    solveur.
  - **Q4** : 4 coins, centroïde et 4 points de Gauss 2x2 (tous les solveurs
    Q4 statiques, modaux, flambement, thermiques, harmoniques et de dynamique
    transitoire).
  - **H8** : 8 coins, centroïde et 8 points de Gauss 2x2x2, soit 17 points
    (tous les solveurs H8 statiques, modaux, flambement, thermiques,
    harmoniques et de dynamique transitoire).
  - **T6 statique et modal** : 3 sommets, 3 milieux d'arêtes et centroïde,
    plus les 3 points de Hammer (et les 6 points de Dunavant pour la masse
    modale). La certification globale des T6 s'applique aux solveurs thermiques,
    au flambement, à la réponse harmonique et à la dynamique transitoire
    listés ci-dessus.
  - **T10 statique et modal** : 4 sommets, 6 milieux d'arêtes et centroïde,
    plus les 4 points de Hammer-Stroud (et les 14 points de Keast pour la
    masse modale). La certification globale des T10 s'applique au flambement,
    aux solveurs thermiques, à la réponse harmonique et à la dynamique
    transitoire listés ci-dessus.

## Quadrature et portée exacte

Les règles de quadrature ci-dessous sont exactes pour les éléments **droits ou
affines** (T6/T10 droits, Q4/Q8 parallélogrammes, H8 parallélépipèdes) dans la
limite du degré indiqué. **Aucune exactitude polynomiale n'est revendiquée sur
des éléments courbes arbitraires** : sur un T6, Q8 ou T10 courbe, la même règle
est appliquée, avec la précision de quadrature correspondante, et la
certification du jacobien reste un contrôle de positivité géométrique.

| Élément | Rigidité / conduction | Masse cohérente / capacité | Exactitude revendiquée |
| --- | --- | --- | --- |
| T3/T4 | intégration exacte sur simplexe affine | intégration exacte sur simplexe affine | exact pour la géométrie affine des éléments linéaires |
| Q4 | Gauss 2x2 (4 points, poids 1) | Gauss 2x2 | exact sur Q4 affine (parallélogramme) ; pas d'exactitude sur Q4 distordu |
| H8 | Gauss 2x2x2 (8 points, poids 1) | Gauss 2x2x2 | exact sur H8 affine (parallélépipède) ; pas d'exactitude sur H8 distordu |
| T6 | Hammer 3 points (degré 2) | Dunavant 6 points (degré 4) | exact pour un T6 droit : rigidité de degré 2, produits `N_i N_j` de degré 4 ; pas exact sur T6 courbe |
| Q8 | Gauss 3x3 (9 points, exact jusqu'au degré 5) | Gauss 3x3 | exact pour un Q8 affine (parallélogramme) ; pas exact sur Q8 courbe |
| T10 | Hammer-Stroud 4 points (degré 2) | Keast 14 points (degré 5) | exact pour un T10 droit : rigidité de degré 2, produits `N_i N_j` de degré 4 ; pas exact sur T10 courbe |

Les solveurs harmoniques (`solve_harmonic_q4`, `solve_harmonic_h8`,
`solve_harmonic_t6`, `solve_harmonic_q8`, `solve_harmonic_t10`) et de
dynamique transitoire (`solve_transient_q4`, `solve_transient_h8`,
`solve_transient_t6`, `solve_transient_q8`, `solve_transient_t10`) réutilisent
les mêmes règles de quadrature et la même portée que les solveurs statiques et
modaux correspondants ; aucune exactitude polynomiale n'est revendiquée sur un
élément courbe.

Les contraintes d'élasticité et les flux thermiques sont évalués au centroïde
de chaque élément (dérivées des fonctions de forme au point de référence
centroïdal) ; ils ne sont pas extrapolés aux nœuds.

## Limites denses

| Famille de solveurs Python denses | Limite explicite |
| --- | --- |
| Élasticité statique T6, Q4, Q8 | 300 DDL libres (`DENSE_DOF_LIMIT = 300`) |
| Élasticité statique T10, H8 | 360 DDL libres (`DENSE_DOF_LIMIT = 360`) |
| Analyse modale continue T3, T4, Q4, H8, T6, Q8, T10 | 240 DDL libres (`DENSE_DOF_LIMIT = 240`) |
| Flambement linéaire continu T3, T4, Q4, H8, T6, Q8, T10 | 240 DDL libres (`DENSE_DOF_LIMIT = 240`) |
| Conduction thermique Q4, H8, T6, Q8, T10 | 300 nœuds/DDL thermiques libres (`DENSE_NODE_LIMIT` ou `DENSE_DOF_LIMIT = 300`) ; transitoire : `1 <= n_steps <= 2000` |
| Réponse harmonique continue T3, T4, Q4, H8, T6, Q8, T10 | 120 DDL libres (`MAX_FREE_DOFS`/`DENSE_DOF_LIMIT = 120`) ; `1 <= n_frequencies <= 500` |
| Dynamique transitoire T3/T4 (`dynamics2d`, `dynamics3d`) | 240 DDL libres ; `1 <= n_steps <= 100000` |
| Dynamique transitoire Q4/H8 (`dynamics_q4_h8`) | 240 DDL libres (`DENSE_DOF_LIMIT = 240`) ; `1 <= n_steps <= 2000` |
| Dynamique transitoire T6/Q8/T10 (`dynamics_quadratic`) | 120 DDL libres (`MAX_FREE_DOFS = 120`) ; `1 <= n_steps <= 2000` |

Les chemins compilés `PlaneModel`, `SolidModel` et `ThermalModel` ne sont pas
soumis à ces limites denses Python. Au-delà d'une limite dense, `ModelError`
est levé.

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
  degré 2 sur un T6 droit). La certification globale du jacobien sur le
  triangle T6 fermé est utilisée par les solveurs thermiques et le flambement
  T6 (voir plus haut).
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
import catory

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

Le contrôle du jacobien T10 statique et modal porte sur les nœuds, le
centroïde et les points de quadrature ; la certification globale de Bernstein-
Bézier cubique est utilisée par le flambement et les solveurs thermiques T10
(voir plus haut).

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
import catory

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
5 sur un Q8 affine), et certification globale exacte du jacobien par
Bernstein-Bézier bicubique 4x4 et subdivision de de Casteljau (voir
« Certification de positivité du jacobien »). **Limite dense : 300 DDL
libres**.
`Q8Result` a la même structure que `Q4Result` : déplacements, réactions,
`element_stresses_Pa` `(sxx, syy, sxy, von_mises)` au centroïde, compteurs,
`relative_residual`, `equilibrium_N`, `moment_equilibrium_N_m`,
`plane_strain`, `thickness_m` et `to_dict()`. `write_vtu(mesh, path)` exige le
`MeshQ8` correspondant et écrit les mêmes champs avec le type de cellule 23.

## Conduction thermique stationnaire et transitoire

Les cinq modules denses `thermal_q4`, `thermal_h8`, `thermal_t6`, `thermal_q8`
et `thermal_t10` résolvent la conduction scalaire isotrope `q = -k grad T` en
Python standard. La conductivité `conductivity_W_mK` (W/(m K)) est strictement
positive ; les éléments 2D Q4/Q8/T6 acceptent une épaisseur `thickness_m > 0`
(par défaut `1.0`), les éléments 3D H8/T10 n'ont pas d'épaisseur. Unités SI :
températures en K, réactions et puissances en W, sources en W/m³, flux
centroïdaux en W/m².

Conventions communes :

- `fixed_temperatures` / `fixed_temperatures_K` accepte un mapping
  `{nœud: température}` ou un itérable de paires `(nœud, température)` ; un
  nœud seul impose `T = 0`. Chaque composante connexe du maillage doit
  contenir au moins un nœud de Dirichlet (`ModelError` sinon).
- `heat_source_W_m3` est une source volumétrique positive (chaleur générée),
  scalaire uniforme, mapping `{élément: q}` ou séquence par élément selon le
  solveur. Les charges nodales (`nodal_heat_loads_W` ou `nodal_fluxes_W`, selon
  le module) sont des puissances nodales entrantes positives en W, en mapping
  `{nœud: P}` ou séquence dans l'ordre des nœuds.
- Les réactions nodales sont le résidu `K T - f` en W (`reactions_W` ou
  `nodal_heat_reactions_W`) ; les flux par élément sont `q = -k grad T`
  évalués au centroïde, en `(qx, qy)` (2D) ou `(qx, qy, qz)` (3D).
- Pour les solveurs stationnaires, le bilan thermique global est contrôlé à
  `1e-8` relatif et exposé (`energy_balance_W` ou `heat_balance_error_W`) ;
  pour tous les solveurs (stationnaires et transitoires), le résidu relatif du
  système résolu doit être `<= 1e-10` (`SolveFailed` sinon). Les entrées
  invalides, un maillage invalide, l'absence de condition de Dirichlet, un
  jacobien non certifié ou le dépassement de la limite dense lèvent
  `ModelError` ; les valeurs sous-normales, non finies, un résidu ou un bilan
  hors tolérance lèvent `SolveFailed`.
- **Limite dense : 300 nœuds libres** pour les cinq modules (`DENSE_NODE_LIMIT
  = 300` ou `DENSE_DOF_LIMIT = 300`). Les maillages et les entrées ne sont
  jamais modifiés.

### Q4 (`catory.thermal_q4`)

```text
solve_thermal_q4(
    mesh: MeshQ4, *,
    conductivity_W_mK,          # alias k_W_mK
    thickness_m=1.0,
    fixed_temperatures=(),      # alias fixed_temperatures_K, dirichlet_temperatures
    heat_source_W_m3=0.0,
    nodal_fluxes_W=None,        # alias nodal_heat_loads_W
) -> ThermalQ4Result
```

Formulation bilinéaire Q4, quadrature de Gauss 2x2 (4 points) pour la
conductivité, la capacité cohérente et la source ; exacte sur un Q4 affine
(parallélogramme), pas sur un Q4 distordu. `ThermalQ4Result` expose
`temperatures_K`, `reactions_W`, `element_fluxes_W_m2` (paires `(qx, qy)`),
`relative_residual`, `energy_balance_W`, `thickness_m`, `n_nodes`,
`n_elements`, `n_free_dofs` et `to_dict()`. `write_vtu(mesh, path)` exige le
`MeshQ4` correspondant et écrit le type de cellule 9 avec `temperature_K`,
`reaction_W` (1 composante) et `heat_flux_W_m2` (X, Y).

Le transitoire `solve_thermal_transient_q4` résout `C T_dot + K T = f` avec
`backward_euler` (theta = 1) ou `crank_nicolson` (theta = 0.5) ; la matrice
effective `C / dt + theta K` est factorisée une fois et réutilisée. Capacité
cohérente ou concentrée par somme des lignes (row-sum, strictement positive)
de la matrice cohérente. Arguments clés : `conductivity_W_mK` (alias
`k_W_mK`), `density_kg_m3` (alias `rho_kg_m3`), `specific_heat_J_kgK` (alias
`cp_J_kgK`), `thickness_m=1.0`, `fixed_temperatures=()` (alias
`fixed_temperatures_K`, `dirichlet_temperatures`), `initial_temperatures=None`
(alias `initial_temperatures_K`, `initial_temperature_K`),
`heat_source_W_m3=0.0`, `nodal_fluxes_W=None` (alias `nodal_heat_loads_W`),
`dt_s`, `n_steps` (`1..2000`), `scheme="backward_euler"`,
`capacity_formulation="consistent"`. Le pas 0 à `t = 0` est inclus, soit
`n_steps + 1` pas. `ThermalQ4TransientResult` expose `steps`, `dt_s`,
`scheme`, `capacity_formulation`, `n_nodes`, `n_elements`, `n_free_dofs` et
`to_dict()` ; chaque `ThermalQ4TransientStep` expose `step`, `time_s`,
`temperatures_K`, `min_temperature_K`, `max_temperature_K` et
`relative_residual`. Il n'y a pas de `write_vtu` sur les résultats transitoires
Q4.

### H8 (`catory.thermal_h8`)

```text
solve_thermal_h8(
    mesh: MeshH8, *,
    conductivity_W_mK,
    fixed_temperatures_K=(),
    heat_source_W_m3=0.0,
    nodal_fluxes_W=None,
) -> ThermalH8Result
```

Formulation trilinéaire H8, quadrature de Gauss 2x2x2 (8 points), exacte sur
un H8 affine (parallélépipède), pas sur un H8 distordu. `ThermalH8Result`
expose `temperatures_K`, `reactions_W`, `element_fluxes_W_m2` (triplets
`(qx, qy, qz)`), `relative_residual`, `energy_balance_W`, `n_nodes`,
`n_elements`, `n_free_dofs` et `to_dict()`. `write_vtu(mesh, path)` exige le
`MeshH8` correspondant et écrit le type de cellule 12 avec `temperature_K`,
`reaction_W` et `heat_flux_W_m2` (X, Y, Z).

Le transitoire `solve_thermal_transient_h8` accepte `conductivity_W_mK`,
`density_kg_m3`, `specific_heat_J_kgK`, `fixed_temperatures_K=()`,
`initial_temperatures_K=0.0` (scalaire, mapping ou séquence),
`heat_source_W_m3=0.0`, `nodal_fluxes_W=None`, `dt_s`, `n_steps` (`1..2000`),
`scheme="backward_euler"`, `capacity_formulation="consistent"` (capacité
concentrée par row-sum). Le résultat inclut le pas 0 (`n_steps + 1` pas) et
expose `steps`, `dt_s`, `scheme`, `capacity_formulation`, `n_nodes`,
`n_elements`, `n_free_dofs` ; chaque pas expose `step`, `time_s`,
`temperatures_K`, `min_temperature_K`, `max_temperature_K` et
`relative_residual`. Il n'y a pas de `write_vtu` sur les résultats transitoires
H8.

### T6 (`catory.thermal_t6`)

```text
solve_thermal_t6(
    mesh: MeshT6, *,
    conductivity_W_mK: float,
    fixed_temperatures_K,
    thickness_m: float = 1.0,
    heat_source_W_m3=0.0,
    nodal_heat_loads_W=None,
) -> ThermalT6Result
```

Formulation quadratique T6 avec certification globale exacte du jacobien sur
le triangle fermé (minimum quadratique exact). La conductivité utilise la
règle de Hammer à 3 points (degré 2, exacte pour un T6 droit ; sur un T6
affine le module utilise en plus sa forme fermée exacte), la capacité cohérente
et les intégrales de source utilisent Dunavant à 6 points (degré 4, exact pour
les produits de degré 4 d'un T6 droit) ; sur un T6 courbe, ces règles sont
appliquées sans exactitude polynomiale revendiquée. `ThermalT6Result` expose
`n_nodes`, `n_elements`, `n_free_nodes`, `thickness_m`, `conductivity_W_mK`,
`temperatures_K`, `nodal_heat_reactions_W`, `element_fluxes_W_m2` (paires
`(qx, qy)`), `heat_balance_error_W`, `relative_residual` et `to_dict()`.
`write_vtu(mesh, path)` exige le `MeshT6` correspondant, écrit le type de
cellule 22 et les champs `temperature_K`, `reaction_W` et `heat_flux_W_m2`
(X, Y).

Le transitoire `solve_thermal_transient_t6` accepte `conductivity_W_mK`,
`density_kg_m3`, `specific_heat_J_kgK`, `dt_s`, `n_steps` (`1..2000`),
`initial_temperatures_K` (scalaire ou séquence de longueur `n_nodes`),
`fixed_temperatures_K=None`, `thickness_m=1.0`, `heat_source_W_m3=0.0`,
`nodal_heat_loads_W=None`, `scheme="backward_euler"`,
`capacity_formulation="consistent"`. La capacité concentrée utilise le HRZ
strictement positif (et non le row-sum, dont les sommes de ligne des coins
s'annulent sur un T6 droit). Le résultat expose `n_nodes`, `n_elements`,
`n_free_nodes`, `thickness_m`, `conductivity_W_mK`, `density_kg_m3`,
`specific_heat_J_kgK`, `capacity_formulation`, `scheme`, `dt_s`, `n_steps`,
`max_relative_residual`, `steps` et `to_dict()` ; chaque pas
`ThermalT6TransientStep` expose `step_index`, `time_s`, `temperatures_K`,
`element_fluxes_W_m2` et `relative_residual`. Il n'y a pas de `write_vtu` sur
les résultats transitoires T6.

```python
import catory

mesh = catory.t3_to_t6(catory.rectangle(1.0, 0.1, 4, 1))
fixed = {}
for node, (x, _) in enumerate(mesh.points):
    if abs(x) <= 1e-12:
        fixed[node] = 300.0
    elif abs(x - 1.0) <= 1e-12:
        fixed[node] = 400.0

steady = catory.solve_thermal_t6(
    mesh, conductivity_W_mK=1.0, thickness_m=0.01,
    fixed_temperatures_K=fixed)
print(steady.relative_residual, steady.element_fluxes_W_m2[0])

initial = [300.0 + 100.0 * x for x, _ in mesh.points]
transient = catory.solve_thermal_transient_t6(
    mesh, conductivity_W_mK=1.0, density_kg_m3=1.0,
    specific_heat_J_kgK=1.0, thickness_m=0.01,
    dt_s=1e-3, n_steps=5,
    initial_temperatures_K=initial,
    fixed_temperatures_K=fixed,
    scheme="backward_euler", capacity_formulation="consistent")
print(len(transient.steps), transient.steps[-1].time_s,
      transient.max_relative_residual)
```

### Q8 (`catory.thermal_q8`)

```text
solve_thermal_q8(
    mesh: MeshQ8, *,
    conductivity_W_mK,
    fixed_temperatures_K,
    thickness_m=1.0,
    heat_source_W_m3=0.0,
    nodal_heat_loads_W=None,
) -> ThermalQ8Result
```

Formulation sérendipité Q8 avec certification globale exacte du jacobien par
Bernstein-Bézier bicubique 4x4 et de Casteljau. Rigidité, capacité et source
utilisent Gauss 3x3 (exact jusqu'au degré 5 pour un Q8 affine, pas pour un Q8
courbe). `ThermalQ8Result` expose `n_nodes`, `n_elements`, `n_free_nodes`,
`thickness_m`, `conductivity_W_mK`, `temperatures_K`,
`nodal_heat_reactions_W`, `element_fluxes_W_m2`, `heat_balance_error_W`,
`relative_residual` et `to_dict()`. `write_vtu(mesh, path)` exige le `MeshQ8`
correspondant et écrit le type de cellule 23 avec `temperature_K`,
`reaction_W` et `heat_flux_W_m2` (X, Y).

Le transitoire `solve_thermal_transient_q8` reprend les paramètres du
transitoire T6 avec `thickness_m=1.0` (et accepte les températures initiales
comme scalaire, mapping ou séquence), capacité cohérente ou HRZ strictement
positive. Le résultat expose les mêmes champs que celui de T6 (`n_free_nodes`,
`thickness_m` inclus) et chaque pas `ThermalQ8TransientStep` expose
`step_index`, `time_s`, `temperatures_K`, `element_fluxes_W_m2`,
`relative_residual`. Particularité :
`ThermalQ8TransientStep.write_vtu(mesh, path)` et
`ThermalQ8TransientResult.write_vtu(mesh, path)` écrivent respectivement un
pas ou le dernier pas en VTU type 23 (champs `temperature_K` et
`heat_flux_W_m2`, sans réaction).

### T10 (`catory.thermal_t10`)

```text
solve_thermal_t10(
    mesh: MeshT10, *,
    conductivity_W_mK: float,
    fixed_temperatures_K,
    heat_source_W_m3=0.0,
    nodal_heat_loads_W=None,
) -> ThermalT10Result
```

Formulation T10 3D sans épaisseur, avec certification globale exacte du
jacobien par Bernstein-Bézier cubique tétraédrique 20x20 et subdivision 1-vers-
8. La conductivité utilise Hammer-Stroud à 4 points (degré 2, exact pour un
T10 droit), la capacité cohérente et les sources utilisent Keast à 14 points
(degré 5, exact pour les produits de degré 4 d'un T10 droit) ; pas
d'exactitude revendiquée sur un T10 courbe. `ThermalT10Result` expose
`n_nodes`, `n_elements`, `n_free_nodes`, `conductivity_W_mK`,
`temperatures_K`, `nodal_heat_reactions_W`, `element_fluxes_W_m2` (triplets
`(qx, qy, qz)`), `heat_balance_error_W`, `relative_residual` et `to_dict()`
(pas de `thickness_m`). `write_vtu(mesh, path)` exige le `MeshT10`
correspondant et écrit le type de cellule 24 avec `temperature_K`,
`reaction_W` et `heat_flux_W_m2` (X, Y, Z).

Le transitoire `solve_thermal_transient_t10` reprend les arguments du
transitoire T6 sans `thickness_m`, avec capacité cohérente ou HRZ strictement
positive ; le résultat n'expose pas `thickness_m`. Chaque pas expose
`step_index`, `time_s`, `temperatures_K`, `element_fluxes_W_m2` et
`relative_residual`. Il n'y a pas de `write_vtu` sur les résultats transitoires
T10.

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

## Qualité géométrique Q4, H8, T6, Q8 et T10 (`quality_elements.py`)

`catory.quality_elements` complète `mesh_quality` (T3/T4) pour couvrir les
cinq éléments d'ordre supérieur restants, sans modifier le maillage et sans
appeler de binaire Blood. Cinq diagnostics spécialisés et un dispatcheur sont
exportés : `mesh_quality_q4(mesh)`, `mesh_quality_h8(mesh)`,
`mesh_quality_t6(mesh)`, `mesh_quality_q8(mesh)`, `mesh_quality_t10(mesh)` et
`mesh_quality_element(mesh)` (qui exige un `MeshQ4`, `MeshH8`, `MeshT6`,
`MeshQ8` ou `MeshT10` et lève `ModelError` sinon). Un maillage vide, des
coordonnées non finies, des nœuds répétés ou une géométrie non calculable en
binary64 lèvent `ModelError` ; un élément localement inversé ou dégénéré n'est
pas levé mais signalé `is_valid=False` avec `jacobian_ratio <= 0.0`.

Chaque élément est recentré en arithmétique rationnelle exacte (`Fraction`),
puis normalisé par une puissance de deux par axe issue de son étendue. Les
métriques sont ainsi invariantes par translation (même à grande coordonnée) et
sans débordement/sous-débordement intermédiaire sur les échelles extrêmes.

- Longueurs : `min_edge_m` et `max_edge_m` portent sur les arêtes de coins
  (4 pour Q4, 12 pour H8, 3 pour T6, 4 pour Q8, 6 pour T10) ;
  `aspect_ratio = max_edge / min_edge` (0 si l'arête minimale est nulle, 1 à
  `1e-12` près pour l'élément régulier).
- Angles : `min_corner_angle_deg`/`max_corner_angle_deg` sont les angles
  intérieurs aux coins en 2D et les angles aux coins des faces de référence en
  3D (H8 : 6 faces, T10 : 4 faces). Pour T6/Q8/T10, la direction de tangente
  aux coins est reconstruite depuis le milieu d'arête :
  `4 * milieu - 3 * sommet - voisin`.
- `max_midnode_offset_ratio` est l'écart maximal
  `|milieu - (sommet_a + sommet_b)/2| / longueur_arete` sur les arêtes des
  éléments quadratiques T6/Q8/T10 ; il vaut 0 pour Q4 et H8.
- `measure` est l'aire ou le volume intégré par la règle de quadrature de
  l'élément : Gauss 2x2 (Q4), Gauss 2x2x2 (H8), Hammer 3 points (T6), Gauss
  3x3 (Q8), Keast 5 points de degré 3 (T10) ; ces règles intègrent exactement
  le déterminant jacobien polynomial de chaque famille (y compris sur un
  élément distordu ou courbé valide, aux arrondis flottants près). La
  mesure doit être finie et, si elle est non nulle, au moins
  `sys.float_info.min` en binary64 ; sinon `ModelError`. Une valeur proche
  d'une fraction simple de dénominateur <= 24 à `1e-12` relatif est
  arrondie à cette fraction. `total_measure` est la somme `fsum` des mesures
  et son débordement lève `ModelError`.
- Certification du jacobien : le rapport `jacobian_ratio` compare le minimum
  et le maximum certifiés de `det J` sur la cellule de référence fermée, et un
  élément est valide si `det J > 1e-12 * max(det J)` partout (avec en plus
  `max(det J) > 0`). **Q4** : les déterminants aux 4 coins sont calculés
  exactement en fractions, le déterminant bilinéaire atteignant ses bornes
  aux coins. **H8** : `det J` quadratique tensoriel est converti en base de
  Bernstein 3x3x3 puis borné par subdivision adaptative best-first. **T6** :
  le polynôme quadratique `det J` est reconstruit puis borné globalement sur
  le triangle fermé (sommets, extrema des arêtes et point stationnaire
  intérieur). **Q8** : `det J` bicubique est converti en Bernstein-Bézier
  4x4 et borné par subdivision de Casteljau adaptative (profondeur 20, 4096
  patchs, tolérance `1e-11`). **T10** : `det J` cubique est converti en
  Bernstein 20x20 et borné par subdivision 1-vers-8 (profondeur 18, 2048
  patchs, tolérance `1e-10`).

`HigherOrderElementQuality` (gelé) expose `element_index`, `element_type`,
`measure`, `min_edge_m`, `max_edge_m`, `aspect_ratio`,
`min_corner_angle_deg`, `max_corner_angle_deg`, `jacobian_ratio`,
`max_midnode_offset_ratio`, `is_valid` et `to_dict()`.
`HigherOrderMeshQuality` (gelé) expose `element_type`, `dimension`, `n_nodes`,
`n_elements`, `n_invalid_elements`, `total_measure`, `min_aspect_ratio`,
`max_aspect_ratio`, `median_aspect_ratio`, `min_jacobian_ratio`,
`max_midnode_offset_ratio`, `worst_element_index` (rapport jacobien minimal,
puis aspect maximal, puis indice), `elements` et `to_dict()`. Les `to_dict()`
sont strictement sérialisables en JSON (compteurs entiers bornés, nombres
finis, booléens stricts).

```python
import catory

q4 = catory.rectangle_q4(1.0, 1.0, 1, 1)
t6 = catory.t3_to_t6(catory.rectangle(1.0, 1.0, 1, 1))
q8 = catory.q4_to_q8(q4)
h8 = catory.box_h8(1.0, 1.0, 1.0, 1, 1, 1)
t10 = catory.t4_to_t10(catory.box(1.0, 1.0, 1.0, 1, 1, 1))
for mesh in (q4, t6, q8, h8, t10):
    report = catory.mesh_quality_element(mesh)
    print(report.element_type, report.n_invalid_elements,
          report.min_jacobian_ratio, report.total_measure)
```

## Import Gmsh ASCII v2.2 et v4.1 pour Q4, H8, T6, Q8 et T10 (`gmsh_elements.py`)

`catory.gmsh_elements` complète `gmsh.py` (T3/T4) pour les cinq éléments
d'ordre supérieur. Les lecteurs exportés sont `read_gmsh_q4(path)`,
`read_gmsh_h8(path)`, `read_gmsh_t6(path)`, `read_gmsh_q8(path)` et
`read_gmsh_t10(path)` ; chacun retourne un `GmshHigherOrderMesh` gelé exposant
`mesh` (instance `MeshQ4`, `MeshH8`, `MeshT6`, `MeshQ8` ou `MeshT10`),
`element_type`, `cell_groups`, `boundary_node_groups` et `to_dict()` (résumé
strictement JSON).

| Élément Catory | Type Gmsh | Nœuds | Conversion / permutation |
| --- | ---: | ---: | --- |
| Q4 | 3 | 4 | identité |
| H8 | 5 | 8 | identité (face basse puis face haute) |
| T6 | 9 | 6 | identité (sommets puis `m01, m12, m20`) |
| Q8 | 16 | 8 | identité (sommets puis `m01, m12, m23, m30`) |
| T10 | 11 | 10 | Gmsh écrit le nœud 8 = `m23` et le nœud 9 = `m13` ; le lecteur échange les positions 8 et 9 pour obtenir l'ordre Catory `m01, m12, m20, m03, m13, m23` |

Versions ASCII `2.2` et `4.1` uniquement (le drapeau binaire et les fichiers
non UTF-8/NUL sont refusés), sections `$MeshFormat`, `$Nodes`, `$Elements`
obligatoires et `$PhysicalNames`/`$Entities` optionnelles en 2.2, `$Entities`
obligatoire en 4.1 ; les entités périodiques et les nœuds paramétriques sont
refusés. Seuls les nœuds référencés par les éléments cibles sont conservés,
compactés par identifiant Gmsh croissant, et la connectivité est remappée. Un
maillage 2D doit être plan (`|z| <= 1e-12`). Les éléments de dimension
inférieure deviennent des groupes nodaux de frontière ; les éléments cibles
forment les cellules et des groupes de cellules par indice d'élément (ordre de
rencontre du fichier, triés uniques). Les noms viennent de `$PhysicalNames`,
sinon du tag numérique ; un tag physique 0 est ignoré, plusieurs tags
physiques par entité sont admis, un nom de même dimension associé à des tags
distincts ou un nom partagé entre groupe de cellules et groupe de frontière
lève `ModelError`, de même qu'une cellule dupliquée (même ensemble de nœuds) ou
une frontière référençant un nœud absent des cellules cibles.

Lecture sécurisée non bloquante : ouverture par descripteur avec
`O_NOFOLLOW` (liens symboliques en composante finale du chemin refusés),
`O_NONBLOCK` (FIFO/périphériques refusés sans blocage), `O_CLOEXEC`, fichier
régulier uniquement, chemins vides,
préfixés `//` ou contenant un caractère de contrôle refusés. Limites explicites
levées par `ModelError` : fichier `<= 64 Mio`, `<= 1_000_000` nœuds et
`<= 1_000_000` éléments, `<= 1024` tags physiques par entité, jetons entiers
d'au plus 18 chiffres (signe exclu), jetons réels d'au plus 64 caractères
finis, `MAX_GROUP_MEMBERSHIPS = 2_000_000` appartenances développées dans les
groupes physiques, et bornes de tags/sections 4.1 vérifiées.

```python
import tempfile
from pathlib import Path
import catory

text = """$MeshFormat
2.2 0 8
$EndMeshFormat
$PhysicalNames
2
1 1 "left"
2 2 "plate"
$EndPhysicalNames
$Nodes
4
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
$EndNodes
$Elements
2
1 1 1 1 1 4
2 3 1 2 1 2 3 4
$EndElements
"""
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "plate.msh"
    path.write_text(text, encoding="utf-8")
    result = catory.read_gmsh_q4(path)
print(result.element_type, result.cell_groups,
      result.boundary_node_groups)
```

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

### Dynamique transitoire Q4, H8, T6, Q8 et T10

Les deux modules `dynamics_q4_h8` (Q4/H8, types VTK 9/12) et
`dynamics_quadratic` (T6/Q8/T10, types VTK 22/23/24) couvrent ces cinq solveurs
et sont documentés en détail dans [DYNAMICS.md](DYNAMICS.md). Ils résolvent
`M_ff a + C_ff v + K_ff u = f(t)` avec `C_ff = rayleigh_alpha M_ff +
rayleigh_beta K_ff` par Newmark à accélération moyenne incrémental
(`beta = 1/4`, `gamma = 1/2`, pas constant), masse cohérente ou concentrée
(row-sum pour Q4/H8, HRZ pour T6/Q8/T10), appuis homogènes nuls, champs
initiaux et chargements constants, `nodal_forces` ou `force_history`. Le
résultat contient le pas 0 à `t = 0` et `n_steps` pas suivants ; chaque pas est
contrôlé par un résidu dynamique relatif `<= 1e-8`. Les objets résultats
(`Q4H8TransientResult`, `T6DynamicsResult`, `Q8DynamicsResult`,
`T10DynamicsResult`) et leurs pas (`Q4H8DynamicStep`, `T6DynamicsStep`,
`Q8DynamicsStep`, `T10DynamicsStep`) exposent un `to_dict()` JSON strict ; les
objets résultats exposent en outre les méthodes atomiques
`write_vtu(mesh, path, step_index=-1)` et `write_pvd(mesh, path)` (un VTU par pas, y compris le pas 0, types de cellule
9/12/22/23/24, champs nodaux `displacement_m`, `velocity_m_s`,
`acceleration_m_s2` et `FieldData` des énergies et du temps). Contrairement à
`TransientResult2D`/`TransientResult3D` (T3/T4), `write_pvd` de ces cinq
solveurs n'accepte pas `cell_groups`. Limites : `240` DDL libres pour Q4/H8,
`120` DDL libres pour T6/Q8/T10 et `1 <= n_steps <= 2000`.

### Réponse harmonique des sept éléments continus

La FRF en régime permanent `Z(omega) U = F` avec
`Z(omega) = K_ff - omega² M_ff + i (omega (alpha M_ff + beta K_ff) + eta K_ff)`
pour `omega > 0` (et la limite statique exacte `Z(0) = K_ff` à fréquence nulle,
même lorsque `structural_damping > 0`)
est résolue par `solve_harmonic_2d`/`solve_harmonic_3d` (T3/T4),
`solve_harmonic_q4`/`solve_harmonic_h8` (Q4/H8, masse cohérente ou row-sum,
types VTK 9/12) et
`solve_harmonic_t6`/`solve_harmonic_q8`/`solve_harmonic_t10` (T6/Q8/T10,
masse cohérente ou HRZ, types VTK 22/23/24). Les sept solveurs sont documentés
dans [HARMONIC.md](HARMONIC.md), partagent la limite de `120` DDL libres et
`500` fréquences, et n'exportent pas de VTU/PVD.

## Raffinement uniforme et conversions conformes (`mesh_refine.py`)

`catory.mesh_refine` (réexporté par `catory`) fournit le raffinement uniforme
T3, T4, Q4 et H8 et deux conversions conformes entre familles. Les fonctions
sont en Python standard, ne modifient jamais le maillage d'entrée et lèvent
`ModelError` sur une entrée invalide. Tous les milieux de bord, centres de face
et centres d'élément sont calculés en `Fraction` exactes puis arrondis une
seule fois en binary64 ; un milieu non représentable à mieux que `1e-12` de
l'étendue locale (par exemple près de `2**52`) ou hors plage finie est refusé
plutôt que de déformer la géométrie. `MAX_REFINEMENT_LEVELS = 4` borne
`levels` (entier strict de `1` à `4`), et `MAX_OUTPUT_CELLS = 200_000` borne
le nombre de cellules final, contrôlé avant tout calcul.

- `refine_t3(mesh, levels=1) -> Mesh` : raffinement rouge uniforme 1-vers-4
  d'un T3 2D ; les milieux d'arêtes partagées sont mutualisés, les triangles
  enfants sont strictement positifs et chaque facette limite est divisée en
  deux sous-facettes orientées (les arêtes intérieures n'entrent pas dans les
  groupes limites).
- `refine_t4(mesh, levels=1) -> Mesh` : raffinement conforme de Bey 1-vers-8
  d'un T4 3D ; quatre coins et quatre tétraèdres issus de l'octaèdre intérieur
  coupé selon sa plus courte diagonale (départage déterministe par indices de
  milieux), faces limites subdivisées en quatre sous-triangles orientés.
- `refine_q4(mesh, levels=1) -> MeshQ4` : raffinement uniforme 1-vers-4 d'un
  Q4 ; milieux d'arêtes partagés et un nœud central par élément (moyenne exacte
  des quatre coins), enfants Q4 strictement positifs.
- `refine_h8(mesh, levels=1) -> MeshH8` : raffinement uniforme 1-vers-8 d'un
  H8 ; milieux d'arêtes et centres de face mutualisés, un centre propre par
  hexaèdre, et certification globale du jacobien par base de Bernstein sur
  l'entrée, chaque enfant et le maillage final (éléments inversés, pliés ou
  dégénérés refusés).
- `q4_to_t3(mesh) -> Mesh` : deux T3 contre-rotatifs (CCW) par Q4 le long de
  la plus courte diagonale (`(0, 2)` en cas d'égalité), avec repli sur l'autre
  diagonale si la première produit un triangle non positif (quadrilatère
  concave) ; somme d'aires exacte conservée, contrôle exact des coins par
  `Fraction` et refus si aucune diagonale ne donne deux triangles strictement
  positifs.
- `h8_to_t4(mesh) -> Mesh` : douze T4 positifs par H8, formés du centre exact
  de l'hexaèdre et des deux triangles de chacune de ses six faces ; chaque face
  est coupée selon la diagonale incidente à son plus petit indice global de
  sommet, donc deux hexaèdres adjacents choisissent la même diagonale sur leur
  face commune (maillage conforme sans conflit de parité). Le volume est
  conservé exactement pour les faces planes ; un tétraèdre enfant d'orientation
  négative est réorienté positivement et un tétraèdre de volume nul est refusé.

```python
import catory

t3 = catory.refine_t3(catory.rectangle(1.0, 1.0, 1, 1), 2)
q4 = catory.refine_q4(catory.rectangle_q4(1.0, 1.0, 1, 1), 1)
h8 = catory.refine_h8(catory.box_h8(1.0, 1.0, 1.0, 1, 1, 1), 1)
tri = catory.q4_to_t3(q4)
tet = catory.h8_to_t4(h8)
print(len(t3.cells), len(q4.cells), len(h8.cells),
      len(tri.cells), len(tet.cells))
```

## Limites communes

Ces modules sont conçus pour la validation, le prototypage et les petits ou
moyens maillages (facteurs denses en `O(n^2)` mémoire, factorisation en
`O(n^3)`) sans dépendance externe. Les limites de DDL/nœuds libres sont
explicites : `120` DDL libres et `500` fréquences pour tous les solveurs
harmoniques continus, `120` DDL libres et `2000` pas pour la dynamique
transitoire T6/Q8/T10, `240` pour tous les solveurs modaux et de flambement
continus, la dynamique transitoire T3/T4 (jusqu'à `100000` pas) et la dynamique
transitoire Q4/H8 (`2000` pas), `300` pour l'élasticité statique T6, Q4 et Q8
et pour les cinq solveurs thermiques denses, `360` pour l'élasticité statique
T10 et H8. Aucun de ces solveurs Python denses ne remplace les solveurs Blood
compilés pour les grands maillages ; il n'y a ni estimation d'erreur, ni
maillage adaptatif, ni parallélisation. Les diagnostics de qualité couvrent
T3/T4 (`mesh_quality`) et Q4/H8/T6/Q8/T10 (`quality_elements`) sans influencer
automatiquement les solveurs. Les exemples et tests correspondants sont dans
`python/tests/test_modal_2d.py`,
`test_modal_3d.py`, `test_modal_q4.py`, `test_modal_h8.py`,
`test_modal_t6.py`, `test_modal_q8.py`, `test_modal_t10.py`,
`test_buckling_2d.py`, `test_buckling_3d.py`, `test_buckling_q4.py`,
`test_buckling_q8.py`, `test_buckling_t6.py`, `test_buckling_t10.py`,
`test_buckling_h8.py`, `test_t6.py`, `test_t10.py`, `test_h8.py`,
`test_q4.py`, `test_q8.py`, `test_thermal_q4.py`, `test_thermal_h8.py`,
`test_thermal_t6.py`, `test_thermal_q8.py`, `test_thermal_t10.py`,
`test_harmonic.py`, `test_harmonic_q4_h8.py`, `test_harmonic_quadratic.py`,
`test_axisymmetric.py`, `test_mesh_quality.py`, `test_quality_elements.py`,
`test_gmsh_elements.py`, `test_dynamics_2d.py`,
`test_dynamics_3d.py`, `test_dynamics_pvd.py`, `test_dynamics_q4_h8.py` et
`test_dynamics_quadratic.py`.
