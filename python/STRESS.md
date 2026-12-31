# Post-traitement des contraintes (`catory.stress`)

Le module `catory.stress` fournit des utilitaires purs Python standard pour
calculer les contraintes principales 2D et 3D, les invariants et les directions
principales, extraire les contraintes principales de tous les résultats
Catory, et moyenner les tenseurs de contraintes aux nœuds. Unités SI : toutes
les contraintes et invariants de contrainte sont en Pa, les contraintes
déviatoriques au carré/cube (`j2_Pa2`, `j3_Pa3`) respectivement en Pa² et Pa³,
les angles en rad et les directions sont sans dimension. Indices Python à 0.
Toutes les erreurs d'entrée lèvent `ModelError` (le module ne lève jamais
`SolveFailed`).

## Tenseurs 2D : `principal_stresses_2d`

```text
principal_stresses_2d(sxx, syy, sxy, *, szz=0.0) -> PrincipalStress2D
```

Calcule les contraintes principales et invariants du tenseur 2D
`[[sxx, sxy, sxy, syy]]` complété par la contrainte hors plan `szz` (par
défaut `0.0`, cas de la contrainte plane). Les quatre entrées doivent être des
nombres finis (un booléen, une chaîne ou NaN/inf lèvent `ModelError`) ; les
calculs sont normalisés pour rester exacts et sans débordement ni
sous-débordement de `1e-300 Pa` à `1e307 Pa`.

`PrincipalStress2D` (gelé) expose :

| Champ / propriété | Unité / contenu |
| --- | --- |
| `sigma_1_Pa >= sigma_2_Pa >= sigma_3_Pa` | les trois valeurs propres triées sur l'état 3D complet (bloc dans le plan + `szz`) |
| `principal_in_plane` (propriété) | paire `(s_max, s_min)` des deux valeurs propres **dans le plan** |
| `angle_rad` | orientation de la contrainte principale maximale dans le plan : `0.5 atan2(2 sxy, sxx - syy)`, ramenée dans `(-pi/2, pi/2]` |
| `von_mises_Pa` | contrainte équivalente de von Mises sur le tenseur 3D (`szz` inclus) |
| `tresca_Pa` | `sigma_1_Pa - sigma_3_Pa` |
| `hydrostatic_Pa` | contrainte moyenne `(sxx + syy + szz) / 3` |
| `mean_stress_Pa` | identique à `hydrostatic_Pa` (alias) |
| `octahedral_shear_Pa` (propriété) | `sqrt(2/3) * von_mises_Pa`, en Pa |
| `to_dict()` | JSON strict (sans NaN ni infini), incluant `principal_in_plane` et `octahedral_shear_Pa` |

Le tri sur les trois valeurs (et non seulement sur le plan) assure que
`tresca_Pa` reflète l'écart maximal des contraintes principales 3D même lorsque
`szz` est comprise entre les deux valeurs propres du plan ; `sigma_1_Pa` peut
alors provenir de `szz` tandis que `principal_in_plane` reste la paire dans le
plan. La moyenne hydrostatique et le déviateur sont séparés en arithmétique
rationnelle exacte (`fractions.Fraction`), et `tresca_Pa` est évaluée à partir
des valeurs propres déviatoriques (égale à `sigma_1_Pa - sigma_3_Pa` en
arithmétique exacte, sans annulation catastrophique sous forte pression
hydrostatique : par exemple `1e20 Pa` de pression avec `1 Pa` de cisaillement
donne `tresca_Pa = 2 Pa` alors que la soustraction directe des flottants
`sigma_1_Pa - sigma_3_Pa` s'annule).

## Tenseur 3D : `principal_stresses_3d`

```text
principal_stresses_3d(sxx, syy, szz, sxy, syz, sxz) -> PrincipalStress3D
```

Ordre des composantes : `(sxx, syy, szz, sxy, syz, sxz)` en Pa (convention des
résultats Catory : cisaillements `xy`, `yz`, `xz`). Les six entrées doivent
être finies. Les valeurs propres et vecteurs propres sont obtenus par rotations
de Jacobi symétriques sur un tenseur déviatorique normalisé, puis vérifiés par
le résidu de chaque paire propre et par l'orthonormalité et l'orientation des
vecteurs.

`PrincipalStress3D` (gelé) expose :

| Champ / propriété | Unité / contenu |
| --- | --- |
| `sigma_1_Pa >= sigma_2_Pa >= sigma_3_Pa` | contraintes principales triées |
| `principal_stresses` (propriété) | tuple `(sigma_1_Pa, sigma_2_Pa, sigma_3_Pa)` |
| `directions` | tuple `(v1, v2, v3)` de vecteurs propres orthonormés correspondants |
| `von_mises_Pa` | contrainte équivalente de von Mises |
| `tresca_Pa` | `sigma_1_Pa - sigma_3_Pa` |
| `hydrostatic_Pa` | contrainte moyenne `(sxx + syy + szz) / 3` |
| `mean_stress_Pa` | identique à `hydrostatic_Pa` |
| `i1_Pa` | première invariante `trace = sxx + syy + szz`, en Pa |
| `j2_Pa2` | deuxième invariant du déviateur `J2 = (1/2) s:s = (1/3) von_mises²`, en Pa² ; `None` si hors plage f64 |
| `j3_Pa3` | troisième invariant du déviateur `J3 = det(s)`, en Pa³ ; `None` si hors plage f64 |
| `triaxiality` | `hydrostatic_Pa / von_mises_Pa` ; `0.0` pour le tenseur nul ; `None` pour un état purement hydrostatique non nul ou un rapport hors plage |
| `octahedral_shear_Pa` (propriété) | `sqrt(2/3) * von_mises_Pa`, en Pa |
| `to_dict()` | JSON strict (sans NaN ni infini) |

**Séparation hydrostatique/déviateur exacte** : la partie hydrostatique
`mean = trace / 3`, la trace `i1` et les composantes déviatoriques
`s = sigma - mean I` sont calculées en rationnels exacts
(`fractions.Fraction`) avant toute normalisation. Le tenseur déviatorique est
ensuite normalisé par sa plus grande composante en valeur absolue pour la
diagonalisation de Jacobi. Ainsi, un grand état hydrostatique superposé à un
petit cisaillement ne fait perdre ni la trace ni les invariants déviatoriques
par annulation de flottants ; à très grande échelle (`1e307 Pa`), les
invariants quadratiques et cubiques qui ne tiennent pas en f64 sont
explicitement renvoyés à `None` (`j2_Pa2`, `j3_Pa3`) plutôt que de déborder,
tandis que `von_mises_Pa`, `tresca_Pa`, `hydrostatic_Pa`, `mean_stress_Pa` et
`octahedral_shear_Pa` restent finis.

Convention des directions : chaque vecteur propre a sa composante dominante
rendue positive ; l'ensemble est ensuite orienté de façon à vérifier
`det(v1, v2, v3) = +1`. En cas de conflit entre les deux conventions, le
caractère droitier l'emporte en retournant `v3`. Pour un tenseur isotrope non
nul, `directions` vaut la base canonique `((1,0,0), (0,1,0), (0,0,1))` et
`triaxiality` vaut `None` ; pour le tenseur nul, `directions` est la base
canonique et `triaxiality` vaut `0.0`.

## Extraction par élément : `element_principal_stresses`

```text
element_principal_stresses(result) -> tuple
```

Retourne un tuple de `PrincipalStress2D` ou `PrincipalStress3D`, un par élément,
dans l'ordre des éléments. Les entrées acceptées sont :

- `MechanicalResult` (2D ou 3D) : lit `stress` (3 composantes par élément en
  2D, 6 en 3D), `mesh.dim` s'il est disponible, et les champs hors plan
  `stress_zz` (déformation plane) ou `stress_tt` (axisymétrique, utilisé si
  `stress_zz` est vide). Un `MechanicalResult` sans `mesh.dim` déduit la
  dimension de la largeur des lignes (3 ou 6 composantes).
- `T6Result` : `element_stresses_Pa` de largeur 4
  `(sxx, syy, sxy, von_mises)` ; les contraintes principales sont calculées avec
  `szz = 0` (la contrainte hors plan n'est pas stockée par le solveur T6).
- `T10Result` et `H8Result` : `element_stresses_Pa` de largeur 7
  `(sxx, syy, szz, sxy, syz, sxz, von_mises)`.
- `Q4Result` et `Q8Result` : `element_stresses_Pa` de largeur 4
  `(sxx, syy, sxy, von_mises)`, évaluées au centroïde. Comme pour T6, la
  contrainte principale hors plan n'est pas disponible : `element_principal_stresses`
  utilise `szz = 0` pour le tenseur principal, même si le solveur Q4/Q8 a
  utilisé `szz = nu (sxx + syy)` pour calculer la valeur de von Mises en
  déformation plane.
- Objet générique exposant un attribut `element_stresses_Pa`, `stresses` ou
  `element_stresses`.
- Séquence brute de lignes de contraintes : largeur 3 ou 4 interprétée en 2D,
  largeur 6 ou 7 en 3D ; dans une largeur 4 (2D) ou 7 (3D), la dernière valeur
  est la contrainte de von Mises fournie par le solveur : elle est validée
  (nombre fini) mais ignorée pour le calcul principal. Une séquence plate de
  scalaires est traitée comme une seule ligne, dont la largeur (3/4 en 2D,
  6/7 en 3D) détermine la dimension. Une séquence vide `()` retourne `()`.

Toutes les lignes doivent avoir la même largeur, et chaque valeur doit être un
nombre fini. Les largeurs non supportées, les lignes mixtes lignes/scalaires,
les valeurs non finies et un type de résultat non supporté lèvent `ModelError`.
Aucune allocation VTU ni dépendance n'est requise.

## Moyenne nodale : `nodal_stress_average`

```text
nodal_stress_average(mesh, element_stresses) -> tuple
```

Calcule une moyenne pondérée par l'aire (2D) ou le volume (3D) des tenseurs de
contraintes aux nœuds, à partir des contraintes par élément. Retourne un tuple
par nœud, dans l'ordre des nœuds du maillage, de 3 composantes
`(sxx, syy, sxy)` en 2D ou de 6 composantes `(sxx, syy, szz, sxy, syz, sxz)` en
3D (la valeur de von Mises en position 4 ou 7 est validée puis ignorée).

Maillages et lignes supportés :

| Dimension | Cellules acceptées | Largeur des lignes |
| --- | --- | --- |
| 2D | triangles T3 (3 nœuds) et T6 (6 nœuds) | 3 ou 4 |
| 3D | tétraèdres T4 (4 nœuds), T10 (10 nœuds) et hexaèdres H8 (8 nœuds) | 6 ou 7 |

**Q4 et Q8 ne sont pas acceptés par `nodal_stress_average`** (une cellule 2D à
4 nœuds lève `ModelError` : seuls T3 et T6 sont supportés en 2D). Pour Q4/Q8,
utiliser `element_principal_stresses` par élément ou convertir les contraintes
vers une structure supportée. Le maillage peut être un `catory.Mesh` ou tout
objet exposant `points` et `cells` (et, s'il est présent, `dim` cohérent avec
la dimension des points). Tous les nœuds doivent appartenir à au moins un
élément non dégénéré ; un nœud isolé, un élément dégénéré ou un nombre de
lignes différent du nombre de cellules lèvent `ModelError`. La géométrie est
normalisée avant le calcul des aires/volumes et chaque composante est
normalisée avant la moyenne pondérée, pour éviter débordements et
sous-débordements sur des maillages ou contraintes extrêmes.

## Exemples exécutables

```python
import catory

# Tenseur 2D avec contrainte hors plan : tri sur les trois valeurs.
state = catory.principal_stresses_2d(120.0, 0.0, 0.0, szz=30.0)
print(state.sigma_1_Pa, state.sigma_2_Pa, state.sigma_3_Pa)
print(state.principal_in_plane, state.angle_rad, state.von_mises_Pa)
print(state.tresca_Pa, state.hydrostatic_Pa, state.octahedral_shear_Pa)

# Tenseur 3D : invariantes exactes et directions principales.
stress3 = catory.principal_stresses_3d(
    120.0, 0.0, 0.0, 0.0, 0.0, 0.0)
print(stress3.principal_stresses)
print(stress3.hydrostatic_Pa, stress3.i1_Pa,
      stress3.j2_Pa2, stress3.j3_Pa3, stress3.triaxiality)
print(stress3.directions)

# Extraction par élément et moyenne nodale sur un maillage T3.
mesh = catory.rectangle(1.0, 1.0, 1, 1)
rows = [(10.0, -5.0, 2.0), (4.0, 1.0, -1.0)]
principal = catory.element_principal_stresses(rows)
print(principal[0].sigma_1_Pa, principal[0].von_mises_Pa)
averaged = catory.nodal_stress_average(mesh, rows)
print(len(averaged), averaged[0])
```

Compatibilité avec un résultat Q4 résolu (contrainte au centroïde, `szz = 0`
pour les valeurs principales) :

```python
import catory

mesh = catory.rectangle_q4(1.0, 1.0, 1, 1)
result = catory.solve_q4(
    mesh, young_Pa=210e9, poisson=0.3,
    fixed_dofs=[(0, "x"), (0, "y"), (3, "x")],
    nodal_forces={(1, "x"): 1.0},
)
principal = catory.element_principal_stresses(result)
print(len(principal), principal[0].sigma_1_Pa, principal[0].von_mises_Pa)
```

Pour un résultat `MechanicalResult` en déformation plane, le champ `stress_zz`
est automatiquement utilisé ; pour un résultat axisymétrique, `stress_tt` sert
de contrainte hors plan si `stress_zz` est vide. Les contraintes brutes restent
en Pa et les objets `PrincipalStress2D`/`PrincipalStress3D` sont immuables et
sérialisables en JSON strict via `to_dict()`.
