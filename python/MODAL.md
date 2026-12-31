# Analyse modale des éléments continus et renvoi structures

Les modules `catory.modal`, `modal3d`, `modal_q4`, `modal_h8`, `modal_t6`,
`modal_q8` et `modal_t10` sont des solveurs denses écrits uniquement avec la
bibliothèque standard Python. Ils assemblent la matrice de raideur élastique
linéaire et une matrice de masse cohérente ou concentrée, éliminent les degrés
de liberté fixes, puis résolvent

```
K_ff phi = omega^2 M_ff phi
```

par factorisation de Cholesky de `M_ff`, diagonalisation cyclique de Jacobi de
`A = L^-1 K_ff L^-T` et transformée inverse `phi = L^-T y`. Ils ne font appel à
aucun binaire Blood et ne modifient jamais le maillage.

Solveurs couverts par ce guide :

- **2D T3** : `solve_modal_2d`, `modal_2d_from_model` (`ModeShape`,
  `ModalResult`).
- **2D Q4** : `solve_modal_q4` (`Q4ModeShape`, `Q4ModalResult`).
- **2D T6** : `solve_modal_t6` (`T6ModeShape`, `T6ModalResult`).
- **2D Q8** : `solve_modal_q8` (`Q8ModeShape`, `Q8ModalResult`).
- **3D T4** : `solve_modal_3d`, `modal_3d_from_model` (`ModeShape3D`,
  `ModalResult3D`).
- **3D H8** : `solve_modal_h8` (`H8ModeShape`, `H8ModalResult`).
- **3D T10** : `solve_modal_t10` (`T10ModeShape`, `T10ModalResult`).

Les portiques et treillis 2D/3D ont leurs propres solveurs modaux
(`solve_frame_modal_2d`, `solve_frame_modal_3d`, `solve_truss_modal_2d`,
`solve_truss_modal_3d`), documentés dans [STRUCTURES.md](STRUCTURES.md).

Unités SI : m, Pa, kg/m³, s, Hz, rad/s, kg. Les indices Python commencent à 0.
Les quadratures et le jacobien des éléments continus sont détaillés dans
[ELEMENTS.md](ELEMENTS.md).

## 2D T3

```python
import catory

mesh = catory.rectangle(1.0, 0.05, 20, 2)
result = catory.solve_modal_2d(
    mesh,
    young_Pa=210e9,
    poisson=0.3,
    density_kg_m3=7850.0,
    thickness_m=0.01,
    plane_strain=False,
    fixed_dofs=[(node, "x") for node, (x, _) in enumerate(mesh.points)
                if x <= 1e-15]
               + [(node, "y") for node, (x, _) in enumerate(mesh.points)
                  if x <= 1e-15],
    n_modes=6,
    mass_formulation="consistent",   # ou "lumped"
    tol=1e-12,
)
print(result.modes[0].frequency_hz, result.modes[0].omega_rad_s)
print(result.total_mass_kg, result.n_free_dofs)
result.write_vtu(mesh, "mode1.vtu", mode_index=1)
```

`fixed_dofs` accepte un dictionnaire `{(node, axis): 0.0}` ou un itérable de
paires `(node, axis)`. L'axe vaut `"x"`, `"y"` (ou `0`, `1` en 2D). Une valeur
prescrite non nulle est refusée par `ModelError` : l'analyse modale n'accepte
que des appuis homogènes. `modal_2d_from_model(model, *, density_kg_m3,
n_modes=6, mass_formulation="consistent", tol=1e-12)` reprend le maillage,
`young`, `poisson`, `thickness`, `plane_strain` et les appuis nuls d'un
`PlaneModel` élastique linéaire. Il refuse un modèle axisymétrique, un modèle
avec plasticité, Mazars/AT2, hyperélasticité, friction ou dilatation thermique,
un matériau par cellule (`assign_material`), ainsi que des déplacements
prescrits non nuls. Les charges éventuelles du modèle ne sont pas utilisées.

## 3D T4

```python
import catory

mesh = catory.box(1.0, 0.1, 0.1, 10, 1, 1)
xmin = set(mesh.nodes("xmin"))
fixed = [(node, "y") for node in range(len(mesh.points))]
fixed += [(node, "z") for node in range(len(mesh.points))]
fixed += [(node, "x") for node in xmin]
result = catory.solve_modal_3d(
    mesh,
    young_Pa=210e9,
    poisson=0.3,
    density_kg_m3=7850.0,
    fixed_dofs=fixed,
    n_modes=6,
    mass_formulation="consistent",
    tol=1e-12,
)
result.write_vtu(mesh, "mode1_3d.vtu", mode_index=1)
```

En 3D, les axes sont `"x"`, `"y"`, `"z"` (ou `0`, `1`, `2`).
`modal_3d_from_model(model, *, density_kg_m3, n_modes=6,
mass_formulation="consistent", tol=1e-12)` reprend un `SolidModel` élastique
linéaire homogène avec appuis nuls. Il refuse plasticité, hyperélasticité,
friction, dilatation thermique et matériaux par cellule.

Les tétraèdres T4 sont acceptés dans les deux orientations (volume non nul) ;
les triangles T3 2D doivent avoir une aire strictement positive.

## 3D H8 : `solve_modal_h8`

```python
import catory

mesh = catory.box_h8(1.0, 0.1, 0.1, 4, 1, 1)
fixed = []
for node, (x, _y, _z) in enumerate(mesh.points):
    fixed.append((node, "y"))
    fixed.append((node, "z"))
    if abs(x) <= 1e-15:
        fixed.append((node, "x"))
result = catory.solve_modal_h8(
    mesh, young_Pa=210e9, poisson=0.3, density_kg_m3=7850.0,
    fixed_dofs=fixed, n_modes=4, mass_formulation="consistent",
)
print([round(mode.frequency_hz, 3) for mode in result.modes])
result.write_vtu(mesh, "h8_mode1.vtu", mode_index=1)
```

`solve_modal_h8(mesh, *, young_Pa, poisson, density_kg_m3, fixed_dofs=(),
n_modes=6, mass_formulation="consistent", tol=1e-12) -> H8ModalResult`
résout `K_ff phi = omega² M_ff phi` sur un maillage `MeshH8` de type
`VTK_HEXAHEDRON = 12` (voir [ELEMENTS.md](ELEMENTS.md)). La rigidité utilise
l'intégration de Gauss 2x2x2 de la loi de Hooke isotrope ; la masse cohérente intègre `rho N^T N` avec la même quadrature 2x2x2, et la
masse concentrée est la somme des lignes de la masse cohérente de chaque
élément (égale à `masse / 8` par nœud sur un parallélépipède régulier, mais
**pas** une répartition uniforme `masse / 8` sur un H8 distordu : c'est la
row-sum élémentaire qui fait foi). La géométrie est recentrée et normalisée par
la longueur caractéristique de chaque élément, ce qui préserve l'invariance par
translation (y compris `2**52`).

`fixed_dofs` accepte un mapping `{(node, axis): 0.0}` ou un itérable de paires
`(node, axis)` ; seuls des déplacements **homogènes nuls** sont admis, axes
`"x"`, `"y"`, `"z"` ou `0`, `1`, `2`. Chaque composante connexe doit bloquer
ses 6 modes de corps rigide (`ModelError` sinon). `young_Pa > 0`,
`density_kg_m3 > 0`, `-1 < poisson < 0.5` avec marges `1 + poisson >= 1e-6` et
`1 - 2 poisson >= 1e-6`, `0 < tol <= 1`, `1 <= n_modes <= n_free_dofs`.
**Limite dense : 240 DDL libres** (`DENSE_DOF_LIMIT = 240`). Une raideur
sous-normale, un mécanisme, une matrice semi-définie, une géométrie dégénérée
ou inversée ou une entrée invalide lèvent `ModelError` ; un résidu relatif ou
une M-orthonormalité supérieurs à `1e-10`, ou un problème numérique, lèvent
`SolveFailed`. La tolérance de Jacobi est plafonnée à `min(tol, 1e-12)`.

Chaque `H8ModeShape` est normalisé en masse (`phi^T M phi = 1`), de signe
déterministe (plus grande composante libre positive) et les modes sont triés
par fréquence croissante. `H8ModalResult` expose `modes`, `mass_formulation`,
`n_nodes`, `n_elements`, `n_free_dofs`, `total_mass_kg`,
`max_m_orthogonality_error` et `to_dict()`. Chaque mode expose `mode_index`
(1-based), `frequency_hz`, `omega_rad_s`, `displacements` (une ligne
`(ux, uy, uz)` par nœud), `max_amplitude_m`, `relative_residual` et
`to_dict()`.

`result.write_vtu(mesh, path, *, mode_index=1)` exige le `MeshH8`
correspondant et écrit le type de cellule 12 avec l'array nodal
`mode_displacement_m` (X, Y, Z) et les `FieldData` `mode_index`,
`frequency_hz`, `omega_rad_s` ; `mode_index` est un entier 1-based dans
`1..len(modes)`. Les liens symboliques et `/tmp/catory-heavy.lock` sont
refusés.

## Q4 : `solve_modal_q4`

```text
solve_modal_q4(
    mesh: MeshQ4, *,
    young_Pa, poisson, density_kg_m3,
    thickness_m=1.0, plane_strain=False,
    fixed_dofs=(), n_modes=6,
    mass_formulation="consistent", tol=1e-12, max_sweeps=60,
) -> Q4ModalResult
```

Formulation bilinéaire Q4 (`VTK_QUAD = 9`) : rigidité et masse cohérente par
Gauss 2x2 (4 points, exact sur un Q4 affine/parallélogramme). La masse
concentrée est la **row-sum** strictement positive de la masse cohérente
élémentaire ; elle conserve la masse totale et vaut `masse / 4` par nœud sur un
parallélogramme, sans être une répartition uniforme imposée sur un Q4 distordu.
Le jacobien est contrôlé aux 4 coins, au centroïde et aux 4 points de Gauss.
`Q4ModalResult` expose `modes`, `total_mass_kg`, `mass_formulation`,
`plane_strain`, `thickness_m`, `n_nodes`, `n_elements`, `n_free_dofs`,
`n_requested_modes`, `max_relative_residual`, `max_orthogonality_error` et
`to_dict()`. Chaque `Q4ModeShape` expose `mode_index` (1-based),
`frequency_Hz`, `angular_frequency_rad_s`, `period_s`, `generalized_mass_kg`,
`generalized_stiffness_N_m`, `relative_residual` et `displacements`
(paires `(ux, uy)`). `write_vtu(mesh, path, *, mode_index=1)` exige le
`MeshQ4` correspondant, écrit le type 9 et l'array `mode_displacement_m`
(X, Y, Z avec Z nul) avec les `FieldData` `mode_index`, `frequency_Hz`,
`angular_frequency_rad_s`, `period_s`, `generalized_mass_kg`,
`generalized_stiffness_N_m`, `relative_residual` (et les alias `frequency_hz`,
`omega_rad_s`).

## T6 : `solve_modal_t6`

```text
solve_modal_t6(
    mesh: MeshT6, *,
    young_Pa, poisson, density_kg_m3,
    thickness_m=1.0, plane_strain=False,
    fixed_dofs=(), n_modes=6,
    mass_formulation="consistent", tol=1e-12, max_sweeps=60,
) -> T6ModalResult
```

La rigidité T6 utilise la règle de Hammer à 3 points (degré 2, exacte pour un
T6 droit). La masse cohérente intègre `thickness * rho * N^T N` avec la règle
de Dunavant à 6 points de degré 4 (exacte pour les produits de degré 4 d'un T6
droit). La masse concentrée utilise le **HRZ** (Hinton-Rock-Zienkiewicz) :
chaque masse nodale est strictement positive et la masse totale
`rho * thickness * area` est conservée ; le row-sum simple n'est pas utilisable
sur T6 car les sommes de ligne des nœuds de coin s'annulent sur un élément
droit. Le contrôle du jacobien couvre 3 sommets, 3 milieux d'arêtes, le
centroïde, les 3 points de Hammer et les 6 points de Dunavant (voir la
certification globale exacte utilisée par `solve_thermal_t6` et
`solve_buckling_t6` dans [ELEMENTS.md](ELEMENTS.md)). Le résultat
`T6ModalResult` et chaque `T6ModeShape` ont la même structure de champs que Q4
(`frequency_Hz`, `angular_frequency_rad_s`, `period_s`,
`generalized_mass_kg`, `generalized_stiffness_N_m`, `relative_residual`) ;
`write_vtu(mesh, path, *, mode_index=1)` écrit le type 22.

## Q8 : `solve_modal_q8`

```text
solve_modal_q8(
    mesh: MeshQ8, *,
    young_Pa, poisson, density_kg_m3,
    thickness_m=1.0, plane_strain=False,
    fixed_dofs=(), n_modes=6,
    mass_formulation="consistent", tol=1e-12, max_sweeps=60,
) -> Q8ModalResult
```

Rigidité et masse cohérente Q8 par Gauss 3x3 (9 points, exact jusqu'au degré 5
pour un Q8 affine/parallélogramme ; sur un Q8 courbe la même règle est
appliquée sans exactitude polynomiale supplémentaire). La masse concentrée est
le **HRZ** strictement positif de la masse cohérente : le row-sum Q8 donne des
poids négatifs `-1/12` aux coins et n'est pas utilisé. Le jacobien Q8 est
certifié globalement positif sur le carré de référence par Bernstein-Bézier
bicubique 4x4 et subdivision de de Casteljau (détail dans
[ELEMENTS.md](ELEMENTS.md)). `Q8ModalResult` et `Q8ModeShape` exposent les
mêmes champs que Q4/T6 ; `write_vtu(mesh, path, *, mode_index=1)` écrit le
type 23.

```python
import catory

mesh = catory.q4_to_q8(catory.rectangle_q4(1.0, 0.1, 4, 1))
fixed = []
for node, (x, _) in enumerate(mesh.points):
    fixed.append((node, "y"))
    if abs(x) <= 1e-12:
        fixed.append((node, "x"))
result = catory.solve_modal_q8(
    mesh,
    young_Pa=210e9,
    poisson=0.3,
    density_kg_m3=7850.0,
    thickness_m=0.01,
    fixed_dofs=fixed,
    n_modes=3,
    mass_formulation="consistent",
)
print([round(mode.frequency_Hz, 3) for mode in result.modes])
print(result.total_mass_kg, result.max_orthogonality_error)
result.write_vtu(mesh, "q8_mode1.vtu", mode_index=1)
```

## T10 : `solve_modal_t10`

```text
solve_modal_t10(
    mesh: MeshT10, *,
    young_Pa, poisson, density_kg_m3,
    fixed_dofs=(), n_modes=6,
    mass_formulation="consistent", tol=1e-12, max_sweeps=60,
) -> T10ModalResult
```

Élément 3D T10 sans épaisseur ni option `plane_strain`. La rigidité utilise
Hammer-Stroud à 4 points (degré 2, exact pour un T10 droit) ; la masse cohérente
utilise Keast à 14 points de degré 5 (exact pour les produits de degré 4 d'un
T10 droit). La masse concentrée est le **HRZ** strictement positif (le row-sum
donnerait des poids de coin négatifs `-1/20` et n'est pas utilisé). Le jacobien
est contrôlé aux 10 nœuds, au centroïde, aux 4 points de Hammer-Stroud et aux
14 points de Keast ; la certification globale de Bernstein-Bézier cubique
20x20 est utilisée par `solve_buckling_t10` et les solveurs thermiques T10
(voir [ELEMENTS.md](ELEMENTS.md)). `T10ModalResult` expose `modes`,
`total_mass_kg`, `mass_formulation`, `n_nodes`, `n_elements`, `n_free_dofs`,
`n_requested_modes`, `max_relative_residual`, `max_orthogonality_error` et
`to_dict()` (pas de `plane_strain` ni `thickness_m`) ; `T10ModeShape` expose
`mode_index`, `frequency_Hz`, `angular_frequency_rad_s`, `period_s`,
`generalized_mass_kg`, `generalized_stiffness_N_m`, `relative_residual` et
`displacements` (triplets `(ux, uy, uz)`). `write_vtu(mesh, path, *,
mode_index=1)` écrit le type 24.

Tous les solveurs Q4/T6/Q8/T10 partagent : `fixed_dofs` homogène nul
(mapping `{...: 0.0}` ou paires), axes `"x"`/`"y"` (ou `"z"`, `"rx"`…) selon
la dimension, chaque composante connexe doit bloquer ses modes de corps rigide
(`ModelError` sinon), `young_Pa > 0`, `density_kg_m3 > 0`, `thickness_m > 0` en
2D, `0 < tol <= 1`, `1 <= n_modes <= n_free_dofs`, `1 <= max_sweeps <= 1e9`
(là où le paramètre existe), **limite dense 240 DDL libres**, résidu relatif et
M-orthonormalité vérifiés à `1e-10` (`SolveFailed` sinon), tolérance de Jacobi
plafonnée à `min(tol, 1e-12)`. Les bornes de Poisson sont vérifiées près des
limites singulières : en contrainte plane `1 + nu >= 1e-6` et `1 - nu >= 1e-6`,
en déformation plane `1 + nu >= 1e-6` et `1 - 2 nu >= 1e-6`, en 3D solide
`-1 < nu < 0.5` avec `1 + nu >= 1e-6` et `1 - 2 nu >= 1e-6`.

## Masses et normalisation

`mass_formulation="consistent"` (défaut) utilise la matrice de masse cohérente
intégrée avec la quadrature de l'élément. Pour les éléments linéaires :

- T3 de masse `rho * thickness * area` : `masse / 6` sur la diagonale et
  `masse / 12` hors diagonale par direction ; `"lumped"` place `masse / 3` par
  degré de liberté sur la diagonale.
- T4 de masse `rho * volume` : `masse / 10` sur la diagonale et `masse / 20`
  hors diagonale ; `"lumped"` place `masse / 4` par degré de liberté sur la
  diagonale.

Pour les éléments d'ordre supérieur et Q4/H8 :

| Élément | Masse cohérente | Masse `"lumped"` |
| --- | --- | --- |
| Q4 | Gauss 2x2 (4 points) | row-sum strictement positive de la masse cohérente élémentaire ; égale à `masse / 4` par nœud sur un parallélogramme, pas une répartition uniforme imposée sur un Q4 distordu |
| H8 | Gauss 2x2x2 (8 points) | row-sum strictement positive ; égale à `masse / 8` par nœud sur un parallélépipède régulier, **pas** `masse / 8` sur un H8 distordu |
| T6 | Dunavant 6 points, degré 4 (T6 droit) | HRZ strictement positif, masse `rho * thickness * area` conservée ; row-sum non utilisé (sommes de ligne des coins nulles) |
| Q8 | Gauss 3x3, degré 5 (Q8 affine) | HRZ strictement positif, masse `rho * thickness * area` conservée ; row-sum non utilisé (poids de coin `-1/12`) |
| T10 | Keast 14 points, degré 5 (T10 droit) | HRZ strictement positif, masse `rho * volume` conservée ; row-sum non utilisé (poids de coin `-1/20`) |

Pour HRZ, la masse nodale est `m_i = M_cohérent[i, i] * (m_élément /
sum_diag)` par axe de translation, ce qui garde chaque nœud strictement positif
et conserve la masse totale de l'élément. `total_mass_kg` est la masse totale
`rho * thickness * aire` (2D) ou `rho * volume` (3D), identique quelle que soit
la formulation.

Chaque mode retourné est normalisé en masse : `phi^T M_ff phi = 1` (donc
`modal_mass_kg == 1.0` pour T3/T4 et `generalized_mass_kg == 1.0` pour
Q4/T6/Q8/T10). Les champs `displacements` portent la forme modale ainsi
normalisée ; le signe est fixé de façon déterministe pour que la plus grande
composante libre (en valeur absolue) soit positive. Les modes sont triés par
fréquence croissante (`frequency_hz = omega / (2 pi)` ou `frequency_Hz`,
`eigenvalue = omega^2`).

## Résultats et export VTU

`ModalResult` (2D T3) expose `modes`, `n_nodes`, `n_elements`, `n_free_dofs`,
`plane_strain`, `mass_formulation`, `total_mass_kg` et `to_dict()` (JSON
strict, sans NaN ni infini). `ModalResult3D` expose les mêmes champs sauf
`plane_strain`. Chaque `ModeShape`/`ModeShape3D` expose `mode_index` (1-based),
`frequency_hz`, `omega_rad_s`, `eigenvalue`, `displacements`,
`max_displacement_m`, `modal_mass_kg`, `relative_residual` et `to_dict()`.

`Q4ModalResult`, `T6ModalResult` et `Q8ModalResult` exposent `modes`,
`total_mass_kg`, `mass_formulation`, `plane_strain`, `thickness_m`,
`n_nodes`, `n_elements`, `n_free_dofs`, `n_requested_modes`,
`max_relative_residual`, `max_orthogonality_error` et `to_dict()`.
`T10ModalResult` expose les mêmes champs sans `plane_strain` ni `thickness_m`.
Leurs `mode` (Q4/T6/Q8/T10) exposent `mode_index`, `frequency_Hz`,
`angular_frequency_rad_s`, `period_s`, `generalized_mass_kg`,
`generalized_stiffness_N_m`, `relative_residual`, `displacements` et
`to_dict()`. `H8ModalResult` et `H8ModeShape` gardent les noms `frequency_hz`,
`omega_rad_s`, `max_amplitude_m`, `total_mass_kg` et
`max_m_orthogonality_error` décrits ci-dessus.

Exports VTU :

- `ModalResult.write_vtu(mesh, path, mode_index=1, *, cell_groups=None)` et
  l'équivalent 3D T4 exigent un `catory.Mesh` de même dimension/tailles et
  écrivent l'array nodal `mode_displacement_m` (X, Y, Z, Z nul en 2D) avec
  `mode_index`, `frequency_hz`, `omega_rad_s`, `eigenvalue` dans `FieldData`.
- `Q4ModalResult`, `T6ModalResult`, `Q8ModalResult`, `T10ModalResult` et
  `H8ModalResult` exposent `write_vtu(mesh, path, *, mode_index=1)` ; le
  maillage doit être le `MeshQ4`/`MeshT6`/`MeshQ8`/`MeshT10`/`MeshH8`
  correspondant de mêmes tailles. Le type de cellule est 9, 22, 23, 24 ou 12 ;
  les champs sont `mode_displacement_m` et les `FieldData` `mode_index`,
  `frequency_hz`/`frequency_Hz` et `omega_rad_s`/`angular_frequency_rad_s`
  (avec `period_s`, `generalized_mass_kg`, `generalized_stiffness_N_m`,
  `relative_residual` pour Q4/T6/Q8/T10).
- `mode_index` est un entier 1-based dans `1..len(modes)`. Les liens
  symboliques sur le chemin ou ses ancêtres, les cibles non régulières et la
  cible partagée `/tmp/catory-heavy.lock` sont refusés explicitement.

## Renvoi : portiques et treillis

Les éléments de barre/poutre et de treillis ne sont pas des maillages continus :
ils sont couverts dans [STRUCTURES.md](STRUCTURES.md) par :

- `solve_frame_modal_2d` et `solve_frame_modal_3d` (membres
  `FrameModalMember2D`/`FrameModalMember3D`, 240 DDL libres) ;
- `solve_truss_modal_2d` et `solve_truss_modal_3d` (membres
  `TrussModalMember`, 240 DDL libres).

Ces modules partagent la même approche dense Cholesky + Jacobi, mais leurs
résultats utilisent notamment `frequency_hz`, `omega_rad_s`, `period_s`,
`max_amplitude_m` et `total_mass_kg` et n'ont pas d'export VTU.

## Limites et refus

- **Limite dense : 240 degrés de liberté libres** (`DENSE_DOF_LIMIT = 240`)
  pour les sept solveurs continus T3, T4, Q4, H8, T6, Q8, T10. Au-delà,
  `ModelError` ; un solveur creux serait nécessaire.
- Matériau : `young_Pa > 0`, `density_kg_m3 > 0`, `thickness_m > 0` (2D),
  `0 < tol <= 1` ; bornes de Poisson vérifiées près des limites singulières
  (`1 + nu >= 1e-6`, et `1 - nu >= 1e-6` en contrainte plane, `1 - 2 nu >=
  1e-6` en déformation plane ou en 3D).
- Maillage : `n_modes >= 1` et `n_modes <= n_free_dofs`, au moins un degré de
  liberté libre ; éléments dégénérés, aires/volumes non finis ou nuls refusés ;
  certification ou contrôles du jacobien décrits dans [ELEMENTS.md](ELEMENTS.md).
  `K_ff` doit être strictement définie positive : un mécanisme ou un mode de
  corps rigide non contraint lève `ModelError`.
- Après résolution, le résidu relatif `||K phi - lambda M phi|| / (||K phi|| +
  lambda ||M phi||)` doit être `<= 1e-10` et l'orthonormalité masse par paires
  `phi_i^T M phi_j = delta_ij` à `1e-10` près ; sinon `SolveFailed`.
- Portée : validation, prototypage et petits maillages sans dépendance
  externe ; le coût est cubique en nombre de DDL libres. Pour Q4/T6/Q8/T10 et
  H8, la tolérance de Jacobi est plafonnée à `min(tol, 1e-12)` ; pour T3/T4,
  `tol` est utilisé directement et les balayages de Jacobi sont plafonnés à
  100 (`SolveFailed` si non convergence). Pas d'amortissement, de pré-contrainte,
  de matériaux hétérogènes par cellule ni de modèle axisymétrique. Les éléments
  continus couverts sont T3, Q4, H8, T6, Q8, T4 et T10 ; les portiques et
  treillis sont renvoyés à [STRUCTURES.md](STRUCTURES.md).
