# Analyse modale 2D T3 et 3D T4 (`modal`, `modal3d`)

Les modules `catory.modal` et `catory.modal3d` sont des solveurs denses écrits
uniquement avec la bibliothèque standard Python. Ils assemblent la matrice de
raideur élastique linéaire exacte et une matrice de masse cohérente ou
concentrée, éliminent les degrés de liberté fixes, puis résolvent

```
K_ff phi = omega^2 M_ff phi
```

par factorisation de Cholesky de `M_ff`, diagonalisation cyclique de Jacobi de
`A = L^-1 K_ff L^-T` et transformée inverse `phi = L^-T y`. Ils ne font appel à
aucun binaire Blood et ne modifient jamais le maillage.

- **2D T3** : `solve_modal_2d`, `modal_2d_from_model` (`ModeShape`,
  `ModalResult`).
- **3D T4** : `solve_modal_3d`, `modal_3d_from_model` (`ModeShape3D`,
  `ModalResult3D`).

Unités SI : m, Pa, kg/m³, s, Hz, rad/s, kg. Les indices Python commencent à 0.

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
élément (égale à `masse / 8` par nœud sur un parallélépipède régulier). La
géométrie est recentrée et normalisée par la longueur caractéristique de chaque
élément, ce qui préserve l'invariance par translation (y compris `2**52`).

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

## Masses et normalisation

`mass_formulation="consistent"` (défaut) utilise la matrice de masse
cohérente : pour un triangle T3 de masse `rho * thickness * area`, les termes
nodaux valent `masse / 6` sur la diagonale et `masse / 12` hors diagonale par
direction ; pour un tétraèdre T4 de masse `rho * volume`, ils valent
`masse / 10` et `masse / 20`. `"lumped"` concentre `masse / 3` par degré de
liberté (T3) ou `masse / 4` (T4) sur la diagonale. `total_mass_kg` est la masse
totale `rho * thickness * aire` (2D) ou `rho * volume` (3D), identique quelle
que soit la formulation.

Chaque mode retourné est normalisé en masse : `phi^T M_ff phi = 1`, donc
`modal_mass_kg == 1.0`. Les champs `displacements` et `max_displacement_m`
portent la forme modale ainsi normalisée ; le signe est fixé de façon
déterministe pour que la plus grande composante libre soit positive. Les modes
sont triés par fréquence croissante (`frequency_hz = omega / (2 pi)`,
`eigenvalue = omega^2`).

## Résultats et export VTU

`ModalResult` (2D) expose `modes`, `n_nodes`, `n_elements`, `n_free_dofs`,
`plane_strain`, `mass_formulation`, `total_mass_kg` et `to_dict()` (JSON
strict, sans NaN ni infini). `ModalResult3D` expose les mêmes champs sauf
`plane_strain`. Chaque `ModeShape`/`ModeShape3D` expose `mode_index` (1-based),
`frequency_hz`, `omega_rad_s`, `eigenvalue`, `displacements`,
`max_displacement_m`, `modal_mass_kg`, `relative_residual` et `to_dict()`.

`result.write_vtu(mesh, path, mode_index=1, *, cell_groups=None)` écrit un VTU
non structuré du maillage T3/T4 avec l'array nodal `mode_displacement_m` (X, Y,
Z, Z nul en 2D) et les métadonnées `mode_index`, `frequency_hz`,
`omega_rad_s`, `eigenvalue` dans `FieldData`. `mode_index` est un entier
1-based dans `1..len(modes)`. Le maillage fourni doit être un `catory.Mesh` de
même dimension, même nombre de nœuds et d'éléments que le résultat. Les liens
symboliques sur le chemin ou ses ancêtres sont refusés.

## Limites et refus

- **Limite dense : 240 degrés de liberté libres** (`DENSE_DOF_LIMIT = 240`)
  pour les deux solveurs. Au-delà, `ModelError` ; un solveur creux serait
  nécessaire.
- Matériau : `young_Pa > 0`, `density_kg_m3 > 0`, `thickness_m > 0` (2D),
  `-1 < poisson < 0.5` avec marge `>= 1e-6` par rapport aux bornes singulières
  `-1` et `0.5`, `0 < tol <= 1`.
- Maillage : `n_modes >= 1` et `n_modes <= n_free_dofs`, au moins un degré de
  liberté libre ; éléments dégénérés, aires/volumes non finis ou nuls refusés.
  `K_ff` doit être strictement définie positive : un mécanisme ou un mode de
  corps rigide non contraint lève `ModelError`.
- Après résolution, le résidu relatif `||K phi - lambda M phi|| / (||K phi|| +
  lambda ||M phi||)` doit être `<= 1e-10` et l'orthonormalité masse par paires
  `phi_i^T M phi_j = delta_ij` à `1e-10` près ; sinon `SolveFailed`.
- Portée : validation, prototypage et petits maillages sans dépendance
  externe ; le coût est cubique en nombre de DDL libres et le nombre de
  balayages de Jacobi est plafonné à 100 (`SolveFailed` si non convergence).
  Pas d'amortissement, de pré-contrainte, de matériaux hétérogènes par cellule,
  d'éléments T6/T10 (le solveur H8 dispose de `solve_modal_h8` ci-dessus) ni
  de modèle axisymétrique.
