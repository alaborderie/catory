# Réponse harmonique en régime permanent (`catory.harmonic`)

Le module `catory.harmonic` résout la réponse fréquentielle (FRF) en régime
permanent de maillages élastiques linéaires 2D T3 et 3D T4 via
`solve_harmonic_2d` et `solve_harmonic_3d`. Il est écrit uniquement avec la
bibliothèque standard Python, ne fait appel à aucun binaire Blood et ne modifie
jamais le maillage fourni. Indices Python à 0, unités SI : longueurs en m,
modules et contraintes en Pa, masse volumique en kg/m³, masses en kg,
fréquences en Hz, pulsations en rad/s.

Les portiques et treillis disposent de leurs propres solveurs harmoniques
dédiés, documentés dans [STRUCTURES.md](STRUCTURES.md) :
`solve_frame_harmonic_2d`/`solve_frame_harmonic_3d` (`catory.frame_harmonic`,
membres `FrameModalMember2D`/`FrameModalMember3D`, 120 DDL libres, 500
fréquences, résidu `<= 1e-8`) et
`solve_truss_harmonic_2d`/`solve_truss_harmonic_3d` (`catory.truss_dynamics`,
membres `TrussModalMember`, 120 DDL libres, 500 fréquences, résidu `<= 1e-10`).
Ils partagent l'équation `Z(omega) U = F` avec amortissement de Rayleigh et
structurel et chargement complexe, mais utilisent les formulations de membres
de portiques/treillis et non un maillage continu T3/T4.

Les commandes `ui/editor` ajoutent deux sous-commandes facultatives :

```sh
python3 ui/editor/run.py harmonic MODEL.json --density RHO \
  --freq F1,F2,... | --fmin FMIN --fmax FMAX --nfreq N \
  [--rayleigh-alpha A] [--rayleigh-beta B] \
  [--structural-damping ETA] [--mass consistent|lumped] [--json]
python3 ui/editor/run.py stress MODEL.json --result RESULT.txt|json [--json]
```

`harmonic` convertit le modèle éditeur 2D T3 en `catory.Mesh` et délègue à
`catory.solve_harmonic_2d` (via `ui.editor.run_harmonic_analysis`) ; il refuse
notamment l'axisymétrie, les matériaux hétérogènes, les déplacements prescrits
non nuls, les chargements thermiques, les modèles sans DDL libre ou au-delà de
120 DDL libres, et les résonances exactes non amorties. `stress` post-traite un
résultat statique `ui/editor` (`CATORY-EDITOR-RESULT` ou JSON) avec
`ui.editor.run_stress_analysis` et `catory.principal_stresses_2d`/`3d` pour
produire contraintes principales, von Mises, Tresca, pression hydrostatique,
cisaillement maximal, angle principal et moyenne nodale pondérée par aire. Le
détail des options et refus est dans
[ui/editor/README.md](../ui/editor/README.md).

## Équation résolue

Pour un chargement harmonique complexe `F = F_réel + i F_imag` (forces nodales
en N) à la fréquence `f` (Hz), avec `omega = 2 pi f` (rad/s), le module assemble
la rigidité élastique `K` (T3 en contrainte ou déformation plane, T4 en 3D
isotrope) et la masse `M` (cohérente ou concentrée), réduit aux degrés de
liberté libres, puis résout à chaque fréquence :

```
(K - omega² M + i (omega C + eta K)) U(omega) = F
```

avec :

- amortissement de Rayleigh `C = alpha M + beta K` où
  `rayleigh_alpha = alpha` (s⁻¹) et `rayleigh_beta = beta` (s) sont finis et
  `>= 0` ;
- amortissement structural (hystérétique) `eta = structural_damping`
  (sans dimension), fini et `>= 0`, qui ajoute `i eta K` à la matrice
  dynamique ;
- chargement complexe `F = nodal_forces_real + i nodal_forces_imag`, où
  `nodal_forces_imag=None` vaut un vecteur imaginaire nul.

La réponse complexe `U` vérifie l'équation ci-dessus ; la convention de phase
correspond à `u(t) = Re(U e^{i omega t})` (à résonance avec un chargement réel
positif et un faible amortissement, le déplacement est en retard de phase
d'environ 90°). À `f = 0`, la matrice dynamique vaut `K` et la résolution reste
valable, y compris avec une composante imaginaire de la force ; les
déplacements imaginaires sont alors nuls si `F_imag = 0` et `eta = 0`.

## Signatures

```text
solve_harmonic_2d(
    mesh: Mesh,
    *,
    young_Pa: float,
    poisson: float,
    density_kg_m3: float,
    thickness_m: float = 1.0,
    plane_strain: bool = False,
    fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
    nodal_forces_real: Mapping[tuple[int, str], float],
    nodal_forces_imag: Mapping[tuple[int, str], float] | None = None,
    frequencies_Hz: Sequence[float],
    mass_formulation: str = "consistent",
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    structural_damping: float = 0.0,
) -> HarmonicResult

solve_harmonic_3d(
    mesh: Mesh,
    *,
    young_Pa: float,
    poisson: float,
    density_kg_m3: float,
    fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
    nodal_forces_real: Mapping[tuple[int, str], float],
    nodal_forces_imag: Mapping[tuple[int, str], float] | None = None,
    frequencies_Hz: Sequence[float],
    mass_formulation: str = "consistent",
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    structural_damping: float = 0.0,
) -> HarmonicResult
```

`solve_harmonic_2d` attend un `catory.Mesh` 2D T3 : chaque cellule est un
triangle d'aire strictement positive (orientation positive requise) ; le champ
`thickness_m` (m) est strictement positif et s'applique en contrainte plane
(`plane_strain=False`, défaut) ou en déformation plane. `solve_harmonic_3d`
attend un `catory.Mesh` 3D T4 : chaque cellule est un tétraèdre de volume non
dégénéré non nul ; il n'a ni épaisseur ni option `plane_strain`.

### Maillage, appuis et chargements

- 2D : deux DDL par nœud `(ux, uy)` ; axes `"x"`, `"y"` ou `0`, `1`.
- 3D : trois DDL par nœud `(ux, uy, uz)` ; axes `"x"`, `"y"`, `"z"` ou
  `0`, `1`, `2`.
- `fixed_dofs` est un mapping `{(node, axis): 0.0}` ou un itérable de paires
  `(node, axis)`. **Seuls des déplacements prescrits homogènes nuls sont
  admis** : toute valeur non nulle lève `ModelError`.
- `nodal_forces_real` est un mapping obligatoire `{(node, axis): valeur}` en N ;
  `nodal_forces_imag` est optionnel (`None` = zéro). Les forces imposées sur
  un DDL fixé sont ignorées dans le vecteur libre ; les contributions répétées
  sur une même clé de mapping ne peuvent pas exister en Python, le vecteur est
  construit par axe libre.
- `frequencies_Hz` : séquence de 1 à **500** fréquences réelles finies `>= 0`
  (`_MAX_FREQUENCIES = 500`). Les fréquences sont retournées dans l'ordre
  demandé, sans tri ni déduplication. Un tableau vide, plus de 500 valeurs,
  une fréquence négative, non finie ou un débordement de `omega²` lèvent
  `ModelError`.
- `mass_formulation` vaut `"consistent"` (défaut) ou `"lumped"`. En 2D T3, la
  masse cohérente place `masse/6` sur la diagonale et `masse/12` hors
  diagonale par direction (masse de l'élément `rho * thickness * aire`) ; la
  masse concentrée place `masse/3` par DDL sur la diagonale. En 3D T4, les
  coefficients cohérents sont `masse/10` et `masse/20`, et `masse/4` en
  concentré (masse de l'élément `rho * volume`).
- `total_mass_kg = rho * thickness * aire totale` (2D) ou `rho * volume total`
  (3D), identique pour les deux formulations de masse. Un total nul, non fini
  ou hors plage f64 lève `ModelError`.

### Validation et limites

- `young_Pa > 0` ; `-1 < poisson < 0.5` avec marges explicites
  `1 + poisson >= 1e-6` et `1 - 2 poisson >= 1e-6` ; `density_kg_m3 > 0` ;
  `thickness_m > 0` en 2D ; `rayleigh_alpha`, `rayleigh_beta`,
  `structural_damping` finis et `>= 0`.
- **Limite dense : 120 DDL libres** (`DENSE_DOF_LIMIT = 120`). Il faut au
  moins un DDL libre et au plus 120 DDL libres après élimination des appuis ;
  au-delà, `ModelError`.
- La matrice `K_ff` doit être strictement définie positive : un mécanisme, un
  mode de corps rigide non contraint, un élément dégénéré ou une matrice non
  définie positive lèvent `ModelError` (Cholesky normalisée de contrôle avant
  toute résolution fréquentielle).
- À chaque fréquence, la matrice dynamique complexe est prénormalisée par sa
  plus grande entrée en module, factorisée par élimination de Gauss avec
  pivotage partiel, raffinée une fois, puis le résidu relatif
  `||D U - F||_2 / (||D U||_2 + ||F||_2)` est contrôlé à `1e-10`.

### Détection exacte des résonances

Le solveur ne recherche pas automatiquement les pics : l'utilisateur fournit la
liste de fréquences. En revanche, une **résonance exacte sans amortissement**
est détectée explicitement : à une fréquence propre du système non amorti
(`alpha = beta = eta = 0`), la matrice `K - omega² M` est singulière ; si le
module du pivot de Gauss tombe sous `1e-13` (`_PIVOT_LIMIT`), le solveur lève
`SolveFailed` (« dynamic matrix is singular at frequency ... ») au lieu de
retourner une amplitude aberrante. Avec un amortissement strictement positif
(Rayleigh ou structural), la même fréquence est régulière et résoluble ; la
réponse passe par un pic de module et une phase proche de `-90°` pour un
chargement réel positif. Pour localiser les résonances, on peut calculer les
fréquences propres avec `solve_modal_2d`/`solve_modal_3d` (voir
[MODAL.md](MODAL.md)) puis balayer autour avec un amortissement non nul.

Un chargement sous-normal perdu face à une raideur très grande, un
sous-débordement ou débordement de la solution complexe, une matrice dynamique
singulière ou un résidu relatif `> 1e-10` lèvent `SolveFailed`. Les entrées
invalides (types, valeurs non finies, mauvais maillage, mauvaise dimension,
axes inconnus, appuis non homogènes, forces mal formées, limite de DDL ou de
fréquences dépassée) lèvent `ModelError`.

## Résultats

`HarmonicResult` (gelé) expose :

| Champ | Contenu |
| --- | --- |
| `dim` | `2` ou `3` |
| `steps` | tuple de `HarmonicStep`, un par fréquence demandée |
| `n_nodes`, `n_elements`, `n_free_dofs` | compteurs entiers |
| `mass_formulation` | `"consistent"` ou `"lumped"` |
| `rayleigh_alpha`, `rayleigh_beta`, `structural_damping` | amortissements utilisés |
| `total_mass_kg` | masse totale en kg |

`to_dict()` produit un JSON strict (sans NaN ni infini). Chaque `HarmonicStep`
(gelé) expose :

| Champ / propriété | Unité / contenu |
| --- | --- |
| `frequency_Hz` | fréquence d'excitation en Hz |
| `omega_rad_s` | pulsation `2 pi f` en rad/s |
| `displacements_real` | tuple de tuples par nœud, partie réelle en m (nulle sur DDL fixés) |
| `displacements_imag` | tuple de tuples par nœud, partie imaginaire en m (nulle sur DDL fixés) |
| `amplitudes_m` (propriété) | tuple par nœud de `sqrt(sum_i |U_i|²)` en m |
| `max_amplitude_m` | maximum de `amplitudes_m` en m |
| `relative_residual` | résidu relatif de la résolution complexe |
| `to_dict()` | JSON strict incluant `amplitudes_m` |

Il n'existe pas de méthode d'export VTU ou PVD pour ce module : les résultats
sont exposés en Python et via `to_dict()`.

## Exemples exécutables

### Barre 2D excitée autour de sa première fréquence propre

```python
import catory

mesh = catory.rectangle(1.0, 0.01, 10, 1)
fixed = [(node, "y") for node in range(len(mesh.points))]
fixed += [(node, "x") for node, (x, _) in enumerate(mesh.points)
          if abs(x) <= 1e-15]
tips = [node for node, (x, _) in enumerate(mesh.points)
        if abs(x - 1.0) <= 1e-12]
force = {(node, "x"): 1.0 / len(tips) for node in tips}

modal = catory.solve_modal_2d(
    mesh, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
    thickness_m=1.0, fixed_dofs=fixed, n_modes=1)
f1 = modal.modes[0].frequency_hz

result = catory.solve_harmonic_2d(
    mesh, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
    thickness_m=1.0, fixed_dofs=fixed, nodal_forces_real=force,
    frequencies_Hz=[0.0, 0.5 * f1, f1, 2.0 * f1],
    structural_damping=0.05)
print([round(step.max_amplitude_m, 12) for step in result.steps])
peak = result.steps[2]
print(peak.frequency_Hz, peak.omega_rad_s, peak.amplitudes_m[tips[0]])
print(result.dim, result.n_free_dofs, result.total_mass_kg)
```

Ici `f1` est la première fréquence propre du maillage, donc le pas à `f1`
présente naturellement un pic d'amplitude devant `0.5 f1` et `2 f1` grâce à
l'amortissement structural `0.05`.

### Barre 3D avec chargement complexe et amortissement de Rayleigh

```python
import catory

mesh = catory.box(1.0, 0.1, 0.1, 2, 1, 1)
fixed = []
for node, (x, _y, _z) in enumerate(mesh.points):
    fixed.append((node, "y"))
    fixed.append((node, "z"))
    if abs(x) <= 1e-15:
        fixed.append((node, "x"))
tips = [node for node, (x, _y, _z) in enumerate(mesh.points)
        if abs(x - 1.0) <= 1e-12]
result = catory.solve_harmonic_3d(
    mesh, young_Pa=210e9, poisson=0.0, density_kg_m3=7850.0,
    fixed_dofs=fixed,
    nodal_forces_real={(node, "x"): 1.0 / len(tips) for node in tips},
    nodal_forces_imag={(node, "x"): 0.25 / len(tips) for node in tips},
    frequencies_Hz=[0.0, 200.0, 500.0],
    mass_formulation="lumped",
    rayleigh_alpha=5.0,
    rayleigh_beta=1.0e-7,
    structural_damping=0.02,
)
print(result.dim, result.n_free_dofs, result.total_mass_kg)
step = result.steps[1]
print(step.frequency_Hz, step.omega_rad_s, step.max_amplitude_m)
print(step.displacements_real[tips[0]], step.displacements_imag[tips[0]])
print(step.relative_residual)
```

Les trois termes d'amortissement se cumulent dans
`i (omega alpha M + omega beta K + eta K)`. Pour annuler un amortissement,
laisser `rayleigh_alpha=0.0`, `rayleigh_beta=0.0` et
`structural_damping=0.0` ; une fréquence égale à une fréquence propre exacte
lève alors `SolveFailed`.

## Limites

Le module dense `catory.harmonic` est conçu pour la validation, le prototypage
et les petits modèles (mémoire `O(n²)`, coût `O(n³)` par fréquence). Limite
explicite : 120 DDL libres et 500 fréquences par appel ; au-delà, un solveur
creux ou une synthèse modale est requis. Ce module continu couvre uniquement
T3/T4 ; il n'y a ni éléments continus T6/T10/H8 dans `catory.harmonic` (les
éléments d'ordre supérieur restent couverts en statique, modal, flambement et
thermique via [ELEMENTS.md](ELEMENTS.md), [MODAL.md](MODAL.md) et
[BUCKLING.md](BUCKLING.md)), ni amortissement non proportionnel, ni
pré-contrainte, ni intégration temporelle, ni export VTU/PVD. Les portiques et
treillis ont leurs propres solveurs harmoniques dans
[STRUCTURES.md](STRUCTURES.md).
