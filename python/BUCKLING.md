# Flambement linéaire des éléments continus et renvoi structures

Les modules `catory.buckling2d`, `buckling3d`, `buckling_q4`, `buckling_h8`,
`buckling_t6`, `buckling_q8` et `buckling_t10` sont des solveurs denses en
bibliothèque standard Python. Pour une charge nodale de référence
`nodal_forces`, ils calculent d'abord l'état de pré-flambement élastique
linéaire

```
K_ff u_0 = f_ff
```

puis les contraintes constantes par élément, la matrice de raideur géométrique
exacte `K_g_ff` assemblée à partir de ces contraintes, et le problème aux
valeurs propres généralisé

```
(K_ff + lambda K_g_ff) phi = 0
```

Avec `mu = 1 / lambda`, le problème devient `(-L^-1 K_g_ff L^-T) y = mu y` où
`K_ff = L L^T` ; il est diagonalisé par rotations de Jacobi cycliques puis
retransformé par `phi = L^-T y`. Les facteurs de charge positifs correspondent
à une compression dans la direction du chargement appliqué. Les modes sont triés
par facteur de charge croissant. Aucun binaire Blood n'est appelé et le
maillage n'est jamais modifié.

- **2D T3** : `solve_buckling_2d` (`BucklingMode2D`, `BucklingResult2D`).
- **2D Q4** : `solve_buckling_q4` (`Q4BucklingMode`, `Q4BucklingResult`).
- **2D T6** : `solve_buckling_t6` (`T6BucklingMode`, `T6BucklingResult`).
- **2D Q8** : `solve_buckling_q8` (`Q8BucklingMode`, `Q8BucklingResult`).
- **3D T4** : `solve_buckling_3d` (`BucklingMode3D`, `BucklingResult3D`).
- **3D H8** : `solve_buckling_h8` (`H8BucklingMode`, `H8BucklingResult`).
- **3D T10** : `solve_buckling_t10` (`T10BucklingMode`, `T10BucklingResult`).

Les portiques et treillis 2D/3D ont leurs propres solveurs de flambement
(`solve_frame_buckling_2d`, `solve_frame_buckling_3d`,
`solve_truss_buckling_2d`, `solve_truss_buckling_3d`), documentés dans
[STRUCTURES.md](STRUCTURES.md).

Unités SI : m, Pa, N, N·m. Les indices Python commencent à 0. Les quadratures
et la certification du jacobien sont détaillées dans [ELEMENTS.md](ELEMENTS.md).

## 2D T3

```python
import catory

mesh = catory.rectangle(1.0, 0.05, 20, 2)
fixed = [(node, "x") for node, (x, _) in enumerate(mesh.points)
         if x <= 1e-15]
fixed += [(node, "y") for node, (x, _) in enumerate(mesh.points)
          if x <= 1e-15]
forces = {(node, "x"): -10.0 for node, (x, _) in enumerate(mesh.points)
          if abs(x - 1.0) <= 1e-15}

result = catory.solve_buckling_2d(
    mesh,
    young_Pa=210e9,
    poisson=0.3,
    thickness_m=0.01,
    plane_strain=False,
    fixed_dofs=fixed,
    nodal_forces=forces,
    n_modes=4,
    tol=1e-12,
)
print(result.modes[0].load_factor)
print(result.prebuckling_displacements[0])
result.write_vtu(mesh, "buckling_mode1.vtu", mode_index=1)
```

`solve_buckling_2d(mesh, *, young_Pa, poisson, thickness_m=1.0,
plane_strain=False, fixed_dofs=(), nodal_forces, n_modes=4, tol=1e-12)` :

- `fixed_dofs` : dictionnaire `{(node, axis): 0.0}` ou itérable de paires
  `(node, axis)` ; seuls les déplacements prescrits homogènes nuls sont
  acceptés (`ModelError` sinon). Axes `"x"`, `"y"` ou `0`, `1`.
- `nodal_forces` : dictionnaire non vide `{(node, axis): valeur}` en N. Le
  vecteur des forces sur les degrés de liberté libres doit comporter au moins
  une composante non nulle (sa somme peut être nulle) ; une force n'agissant
  que sur des DDL fixes ou un vecteur nul est refusé.
- `plane_strain=False` : contrainte plane par défaut ; `True` sélectionne la
  déformation plane. `thickness_m > 0`.
- Le maillage T3 doit avoir une aire strictement positive par élément.

## 3D T4

```python
import catory

mesh = catory.box(1.0, 0.1, 0.1, 10, 1, 1)
xmin = set(mesh.nodes("xmin"))
fixed = [(node, "y") for node in range(len(mesh.points))]
fixed += [(node, "z") for node in range(len(mesh.points))]
fixed += [(node, "x") for node in xmin]
forces = {(node, "x"): -10.0 for node in mesh.nodes("xmax")}

result = catory.solve_buckling_3d(
    mesh,
    young_Pa=210e9,
    poisson=0.3,
    fixed_dofs=fixed,
    nodal_forces=forces,
    n_modes=4,
    tol=1e-12,
)
result.write_vtu(mesh, "buckling_mode1_3d.vtu", mode_index=1)
```

`solve_buckling_3d(mesh, *, young_Pa, poisson, fixed_dofs=(),
nodal_forces, n_modes=4, tol=1e-12)` n'a ni épaisseur ni option de contrainte
plane. Les axes sont `"x"`, `"y"`, `"z"` (ou `0`, `1`, `2`). Les tétraèdres T4
sont acceptés dans les deux orientations pour autant que leur volume soit non
nul.

## Q4 : `solve_buckling_q4`

```text
solve_buckling_q4(
    mesh: MeshQ4, *,
    young_Pa, poisson,
    thickness_m=1.0, plane_strain=False,
    fixed_dofs=(), nodal_forces=None,
    n_modes=4, tol=1e-10, max_sweeps=60,
) -> Q4BucklingResult
```

L'état de pré-flambement est la réponse élastique linéaire de
`solve_q4(mesh, ..., nodal_forces)`. La raideur géométrique est intégrée avec
Gauss 2x2 à partir des contraintes de pré-flambement aux points de Gauss
(exacte sur un Q4 affine/parallélogramme, pas sur un Q4 distordu), assemblée
comme `G_e (x) I_2` (`K_{g,e} = G_e ⊗ I_2`). `nodal_forces` doit
être un mapping non vide et avoir au moins une composante non nulle sur un DDL
libre. `Q4BucklingResult` expose `modes`, `prebuckling` (un `Q4Result`),
`plane_strain`, `thickness_m`, `n_nodes`, `n_elements`, `n_free_dofs`,
`n_requested_modes`, `max_relative_residual`, `max_orthogonality_error` et
`to_dict()`. Chaque `Q4BucklingMode` expose `mode_index` (1-based),
`load_factor`, `relative_residual` et `displacements` (paires `(ux, uy)`),
normalisé à `max(|phi|) = 1` avec signe déterministe. `write_vtu(mesh, path, *,
mode_index=1)` écrit le type 9 avec `mode_displacement_m` et les `FieldData`
`mode_index`, `load_factor`, `relative_residual` ; l'état de pré-flambement
n'est pas exporté en VTU.

## Q8 : `solve_buckling_q8`

```text
solve_buckling_q8(
    mesh: MeshQ8, *,
    young_Pa, poisson,
    thickness_m=1.0, plane_strain=False,
    fixed_dofs=(), nodal_forces=None,
    n_modes=4, tol=1e-10, max_sweeps=60,
) -> Q8BucklingResult
```

Pré-flambement via `solve_q8` ; raideur géométrique intégrée par quadrature
standard de Gauss-Legendre 3x3 (exacte jusqu'au degré polynomial 5 dans chaque
coordonnée, sans garantie générale d'exactitude sur un champ quadratique
quelconque ni sur un Q8 courbe) à partir des contraintes Q8 aux points de
Gauss ; jacobien Q8 certifié globalement par Bernstein-Bézier bicubique 4x4 et
de Casteljau. `nodal_forces` doit être un
mapping non vide avec au moins une force libre non nulle. `Q8BucklingResult`
expose les mêmes champs que Q4 avec `prebuckling` de type `Q8Result` et
`displacements` par nœud ; `write_vtu` écrit le type 23 avec les mêmes champs
que Q4.

## T6 : `solve_buckling_t6`

```text
solve_buckling_t6(
    mesh: MeshT6, *,
    young_Pa, poisson,
    thickness_m=1.0, plane_strain=False,
    fixed_dofs=(), nodal_forces=None,
    n_modes=4, tol=1e-10, max_sweeps=60,
) -> T6BucklingResult
```

Pré-flambement élastique linéaire via `solve_t6` (sur un maillage recentré sans
modifier l'entrée ; un repli interne résout la même matrice `K_ff` si les
échelles extrêmes dépassent la plage de `solve_t6`). La raideur géométrique
est intégrée avec la règle de Dunavant à 6 points de degré 4, exacte pour
l'intégrande de degré 3 d'un T6 droit, à partir des déplacements de
pré-flambement ; le jacobien T6 est certifié globalement (minimum quadratique
exact sur le triangle fermé). `nodal_forces` doit être un mapping non vide avec
au moins une force libre non nulle. `T6BucklingResult` expose les mêmes champs
que Q4 avec `prebuckling` de type `T6Result` ; `write_vtu` écrit le type 22
avec `mode_displacement_m` (Z nul) et `mode_index`, `load_factor`,
`relative_residual` dans `FieldData`.

```python
import catory

mesh = catory.t3_to_t6(catory.rectangle(1.0, 0.05, 4, 1))
fixed = [(node, axis) for node, (x, _) in enumerate(mesh.points)
         if abs(x) <= 1e-12 for axis in ("x", "y")]
right = sorted((node for node, (x, _) in enumerate(mesh.points)
                if abs(x - 1.0) <= 1e-12),
               key=lambda node: mesh.points[node][1])
weights = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
forces = {(node, "x"): -1000.0 * weight
          for node, weight in zip(right, weights)}
result = catory.solve_buckling_t6(
    mesh,
    young_Pa=210e9,
    poisson=0.3,
    thickness_m=0.01,
    fixed_dofs=fixed,
    nodal_forces=forces,
    n_modes=2,
)
print([round(mode.load_factor, 6) for mode in result.modes])
print(result.prebuckling.relative_residual)
```

## H8 : `solve_buckling_h8`

```text
solve_buckling_h8(
    mesh: MeshH8, *,
    young_Pa, poisson,
    fixed_dofs=(), nodal_forces=None,
    n_modes=4, tol=1e-10, max_sweeps=60,
) -> H8BucklingResult
```

Élément 3D sans épaisseur ni option de déformation plane. Pré-flambement via
`solve_h8` ; raideur géométrique intégrée par Gauss 2x2x2 à partir du tenseur de
contraintes de pré-flambement aux points de Gauss (exacte sur un H8 affine /
parallélépipède, sans exactitude revendiquée sur un H8 distordu). `nodal_forces` peut être
omis ou `None` mais doit contenir au moins une force non nulle sur un DDL libre
(`ModelError` sinon, « the mesh has no external load »). `H8BucklingResult`
expose `modes`, `prebuckling` (`H8Result`), `n_nodes`, `n_elements`,
`n_free_dofs`, `n_requested_modes`, `max_relative_residual`,
`max_orthogonality_error` et `to_dict()` (pas de `plane_strain` ni
`thickness_m`). Chaque `H8BucklingMode` expose `mode_index`, `load_factor`,
`relative_residual`, `displacements` (triplets). `write_vtu` écrit le type 12
avec les mêmes `FieldData` (`mode_index`, `load_factor`, `relative_residual`).

## T10 : `solve_buckling_t10`

```text
solve_buckling_t10(
    mesh: MeshT10, *,
    young_Pa, poisson,
    fixed_dofs=(), nodal_forces=None,
    n_modes=4, tol=1e-10, max_sweeps=60,
) -> T10BucklingResult
```

Élément 3D sans épaisseur. Pré-flambement via `solve_t10` (sur copie recentrée)
; raideur géométrique intégrée par Keast à 14 points de degré 5, à partir du
tenseur de contraintes aux points de quadrature (exacte pour l'intégrande de
degré 3 d'un T10 droit, pas d'exactitude revendiquée sur un T10 courbe) ;
jacobien T10 certifié globalement par Bernstein-Bézier cubique 20x20 et
subdivision 1-vers-8. Un état
de pré-flambement en traction pure est refusé explicitement par `ModelError`
(« pure tension has no positive buckling mode »). `nodal_forces` peut être
omis/`None` mais doit avoir au moins une force libre non nulle.
`T10BucklingResult` expose les mêmes champs que H8 avec `prebuckling` de type
`T10Result` ; `write_vtu` écrit le type 24.

Pour tous les solveurs Q4/Q8/T6/H8/T10 : `fixed_dofs` n'accepte que des appuis
**homogènes nuls** (`ModelError` sinon), axes `"x"`/`"y"`/`"z"` ou indices
selon la dimension ; chaque composante connexe doit bloquer ses modes de corps
rigide ; `n_modes` positif et `<= n_free_dofs`, `0 < tol <= 1`, tolérance de
Jacobi plafonnée à `min(tol, 1e-12)`. Seuls les modes de `mu > 1e-12 max |mu|`
sont retenus et donnent `lambda > 0` trié par ordre croissant ; s'il existe
moins de `n_modes` modes positifs, `ModelError` est levé. Chaque mode est
affiné, vérifié avec résidu relatif et K-orthogonalité `<= 1e-10` (`SolveFailed`
sinon), normalisé à `max(|phi|) = 1` avec signe déterministe. **Limite dense :
240 DDL libres** pour les sept solveurs continus. `MeshQ4`/`MeshT6`/`MeshQ8`/
`MeshT10`/`MeshH8` attendus ; le maillage n'est jamais modifié.

## Pré-contrainte et raideur géométrique

La pré-contrainte n'est pas fournie directement : elle résulte de la réponse
élastique linéaire `u_0` à `nodal_forces` (état statique éléments finis de
l'élément considéré). `K_ff` doit être définie positive (la factorisation de
Cholesky refuse mécanismes et modes de corps rigide non contraints par
`ModelError`). Pour les éléments linéaires T3/T4, les contraintes sont
constantes par élément. Pour Q4/Q8/H8/T6/T10, les contraintes sont évaluées aux
points de quadrature à partir du champ de déplacement de pré-flambement, puis
intégrées dans `K_g_ff` avec la règle de quadrature de l'élément (Gauss 2x2,
Gauss 3x3, Gauss 2x2x2, Dunavant 6 points ou Keast 14 points respectivement).

Seuls les modes de `mu > 0` (donc `lambda > 0`) sont retenus, au-dessus d'un
seuil de `1e-12 * max(|mu|)`. S'il existe moins de `n_modes` modes positifs,
`ModelError` est levé (« fewer than n_modes positive buckling modes exist »).
Un chargement de traction peut donc ne produire aucun facteur critique positif.
Les facteurs sont affinés par quotient de Rayleigh et correction de Newton
bordée (jusqu'à 3 itérations), puis vérifiés avec un résidu relatif `<= 1e-10`
(`SolveFailed` sinon ; un résidu statique de pré-flambement `> 1e-10` lève
aussi `SolveFailed`).

## Résultats et export VTU

`BucklingResult2D` (T3 2D) expose `modes`, `prebuckling_displacements`,
`n_nodes`, `n_elements`, `n_free_dofs`, `plane_strain` et `to_dict()`.
`BucklingResult3D` (T4 3D) expose les mêmes champs sauf `plane_strain`. Chaque
`BucklingMode2D`/`BucklingMode3D` expose `mode_index` (1-based), `load_factor`,
`displacements`, `max_displacement_m`, `relative_residual` et `to_dict()`. Les
déplacements de mode sont normalisés à `max(|phi|) = 1` sur les DDL libres,
avec signe fixé par la plus grande composante positive ; `max_displacement_m`
est le maximum de la norme euclidienne nodale (`hypot`) sur tous les nœuds.

Pour Q4/Q8/T6, `*BucklingResult` expose `modes`, `prebuckling` (le résultat
statique `Q4Result`/`Q8Result`/`T6Result`), `plane_strain`, `thickness_m`,
`n_nodes`, `n_elements`, `n_free_dofs`, `n_requested_modes`,
`max_relative_residual`, `max_orthogonality_error` et `to_dict()`. Pour H8/T10,
les mêmes champs sont présents sauf `plane_strain` et `thickness_m`. Leurs modes
exposent `mode_index` (1-based), `load_factor`, `relative_residual`,
`displacements` (paires ou triplets) et `to_dict()`. Les déplacements de
pré-flambement ne sont pas exportés en VTU.

`result.write_vtu(mesh, path, mode_index=1, *, cell_groups=None)` pour T3/T4
écrit un VTU non structuré avec `mode_displacement_m` (X, Y, Z, Z nul en 2D) et
les champs `mode_index`, `load_factor`, `max_displacement_m`,
`relative_residual` dans `FieldData`. Pour Q4/Q8/T6/H8/T10, la signature est
`write_vtu(mesh, path, *, mode_index=1)` ; le maillage doit être le maillage
typé correspondant et les `FieldData` contiennent `mode_index`, `load_factor`,
`relative_residual`. Le type de cellule est 9 (Q4), 22 (T6), 23 (Q8), 12 (H8)
ou 24 (T10). Les liens symboliques et `/tmp/catory-heavy.lock` sont refusés.
`mode_index` est entier 1-based dans `1..len(modes)`.

## Renvoi : portiques et treillis

Les éléments de barre/poutre et de treillis sont couverts dans
[STRUCTURES.md](STRUCTURES.md) par `solve_frame_buckling_2d`,
`solve_frame_buckling_3d`, `solve_truss_buckling_2d` et
`solve_truss_buckling_3d` (240 DDL libres, appuis homogènes nuls, charges
nodales et charges réparties pour les portiques, refus de la traction pure pour
les treillis, pas d'export VTU).

## Limites et refus

- **Limite dense : 240 degrés de liberté libres** (`DENSE_DOF_LIMIT = 240`)
  pour les sept solveurs continus T3, T4, Q4, H8, T6, Q8 et T10 ; au-delà,
  `ModelError`.
- `young_Pa > 0`, bornes de Poisson vérifiées près des limites singulières
  (`1 + nu >= 1e-6`, et `1 - nu >= 1e-6` en contrainte plane ou `1 - 2 nu >=
  1e-6` en déformation plane et en 3D), `thickness_m > 0` en 2D, `n_modes >= 1`,
  `n_modes <= n_free_dofs`, `0 < tol <= 1`, au moins un DDL libre.
- Flambement linéaire autour d'un état de pré-flambement élastique linéaire
  uniquement : pas de plasticité, de grands déplacements, de défauts
  géométriques, de matériaux hétérogènes, de chargement non conservatif ni de
  dynamique. La matrice `K_g` est construite à partir des contraintes de
  pré-flambement (constantes par élément pour T3/T4, évaluées aux points de
  quadrature pour Q4/Q8/H8/T6/T10).
- Portée : validation, prototypage et petits maillages sans dépendance
  externe ; résolution dense en mémoire `O(n_free^2)`. Les quadratures et
  certifications de jacobien sont décrites dans [ELEMENTS.md](ELEMENTS.md).
