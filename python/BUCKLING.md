# Flambement linéaire 2D T3 et 3D T4 (`buckling2d`, `buckling3d`)

Les modules `catory.buckling2d` et `catory.buckling3d` sont des solveurs denses
en bibliothèque standard Python. Pour une charge nodale de référence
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
- **3D T4** : `solve_buckling_3d` (`BucklingMode3D`, `BucklingResult3D`).

Unités SI : m, Pa, N, N·m. Les indices Python commencent à 0.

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

## Pré-contrainte et raideur géométrique

La pré-contrainte n'est pas fournie directement : elle résulte de la réponse
élastique linéaire `u_0` à `nodal_forces`. `K_ff` doit être définie positive
(la factorisation de Cholesky refuse mécanismes et modes de corps rigide non
contraints par `ModelError`). Les contraintes constantes de chaque élément
sont déduites de `u_0`, puis `K_g_ff` est assemblée avec la même géométrie
(exactement pour un état de contrainte constant par élément).

Seuls les modes de `mu > 0` (donc `lambda > 0`) sont retenus, au-dessus d'un
seuil de `1e-12 * max(|mu|)`. S'il existe moins de `n_modes` modes positifs,
`ModelError` est levé (« fewer than n_modes positive buckling modes exist »).
Un chargement de traction peut donc ne produire aucun facteur critique positif.
Les facteurs sont affinés par quotient de Rayleigh et correction de Newton
bordée (jusqu'à 3 itérations), puis vérifiés avec un résidu relatif `<= 1e-10`
(`SolveFailed` sinon ; un résidu statique de pré-flambement `> 1e-10` lève
aussi `SolveFailed`).

## Résultats et export VTU

`BucklingResult2D` expose `modes`, `prebuckling_displacements`,
`n_nodes`, `n_elements`, `n_free_dofs`, `plane_strain` et `to_dict()`.
`BucklingResult3D` expose les mêmes champs sauf `plane_strain`. Chaque
`BucklingMode2D`/`BucklingMode3D` expose `mode_index` (1-based),
`load_factor`, `displacements`, `max_displacement_m`, `relative_residual` et
`to_dict()`. Les déplacements de mode sont normalisés à
`max(|phi|) = 1` sur les DDL libres, avec signe fixé par la plus grande
composante positive ; `max_displacement_m` est le maximum de la norme
euclidienne nodale (`hypot`) sur tous les nœuds. Les déplacements de
pré-flambement ne sont pas exportés en VTU.

`result.write_vtu(mesh, path, mode_index=1, *, cell_groups=None)` écrit un VTU
non structuré avec l'array nodal `mode_displacement_m` (X, Y, Z, Z nul en 2D)
et les champs `mode_index`, `load_factor`, `max_displacement_m`,
`relative_residual` dans `FieldData`. Le maillage doit être un `catory.Mesh` de
même dimension et de mêmes tailles que le résultat ; les liens symboliques sont
refusés. `mode_index` est entier 1-based dans `1..len(modes)`.

## Limites et refus

- **Limite dense : 240 degrés de liberté libres** (`DENSE_DOF_LIMIT = 240`)
  pour les deux solveurs ; au-delà, `ModelError`.
- `young_Pa > 0`, `-1 < poisson < 0.5` avec marge `>= 1e-6` aux bornes
  singulières, `thickness_m > 0` en 2D, `n_modes >= 1`,
  `n_modes <= n_free_dofs`, `0 < tol <= 1`, au moins un DDL libre.
- Flambement linéaire autour d'un état de pré-flambement élastique linéaire
  uniquement : pas de plasticité, de grands déplacements, de défauts
  géométriques, de matériaux hétérogènes, de chargement non conservatif, de
  dynamique ni d'éléments T6/T10/H8. La matrice `K_g` est construite à partir
  des contraintes de l'élément entier supposées constantes.
- Portée : validation, prototypage et petits maillages sans dépendance
  externe ; résolution dense en mémoire `O(n_free^2)`.
