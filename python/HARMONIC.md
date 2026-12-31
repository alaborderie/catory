# Réponse harmonique en régime permanent (`catory.harmonic`, `catory.harmonic_q4_h8`, `catory.harmonic_quadratic`)

Le paquet expose la réponse fréquentielle (FRF) en régime permanent de
maillages élastiques linéaires des **sept éléments continus** :

- T3 et T4 via `solve_harmonic_2d` et `solve_harmonic_3d`
  (`catory.harmonic`) ;
- Q4 et H8 via `solve_harmonic_q4` et `solve_harmonic_h8`
  (`catory.harmonic_q4_h8`) ;
- T6, Q8 et T10 via `solve_harmonic_t6`, `solve_harmonic_q8` et
  `solve_harmonic_t10` (`catory.harmonic_quadratic`).

Tous ces modules sont écrits uniquement avec la bibliothèque standard Python,
ne font appel à aucun binaire Blood et ne modifient jamais le maillage fourni.
Ils partagent l'équation `Z(omega) U = F`, les amortissements de Rayleigh et
structurel et les limites de 120 DDL libres et 500 fréquences. Indices Python
à 0, unités SI : longueurs en m, modules et contraintes en Pa, masse volumique
en kg/m³, masses en kg, fréquences en Hz, pulsations en rad/s.

Les portiques et treillis disposent de leurs propres solveurs harmoniques
dédiés, documentés dans [STRUCTURES.md](STRUCTURES.md) :
`solve_frame_harmonic_2d`/`solve_frame_harmonic_3d` (`catory.frame_harmonic`,
membres `FrameModalMember2D`/`FrameModalMember3D`, 120 DDL libres, 500
fréquences, résidu `<= 1e-8`) et
`solve_truss_harmonic_2d`/`solve_truss_harmonic_3d` (`catory.truss_dynamics`,
membres `TrussModalMember`, 120 DDL libres, 500 fréquences, résidu `<= 1e-10`).
Ils partagent l'équation `Z(omega) U = F` avec amortissement de Rayleigh et
structurel et chargement complexe, mais utilisent les formulations de membres
de portiques/treillis et non un maillage continu.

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

## Éléments Q4 et H8 (`catory.harmonic_q4_h8`)

Le module `catory.harmonic_q4_h8` résout la FRF des maillages Q4
(quadrilatères bilinéaires 2D, `VTK_QUAD = 9`) et H8 (hexaèdres trilinéaires
3D, `VTK_HEXAHEDRON = 12`). La rigidité et la masse réutilisent les
formulations Q4 (Gauss 2x2) et H8 (Gauss 2x2x2) des modules
`catory.modal_q4` et `catory.modal_h8` :
`mass_formulation="consistent"` (défaut) ou `"lumped"` par **somme des lignes**
(row-sum) de la masse cohérente élémentaire ; la masse concentrée reste
strictement positive et conserve la masse élémentaire. Le maillage, les
appuis, les forces et les matrices ne sont jamais modifiés.

```text
solve_harmonic_q4(
    mesh: MeshQ4,
    *,
    young_Pa: float,
    poisson: float,
    density_kg_m3: float,
    fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
    frequencies_Hz: Sequence[float],
    nodal_forces: Mapping[tuple[int, str], float | complex],
    thickness_m: float = 1.0,
    plane_strain: bool = False,
    mass_formulation: str = "consistent",
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    structural_damping: float = 0.0,
) -> Q4H8HarmonicResult

solve_harmonic_h8(
    mesh: MeshH8,
    *,
    young_Pa: float,
    poisson: float,
    density_kg_m3: float,
    fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
    frequencies_Hz: Sequence[float],
    nodal_forces: Mapping[tuple[int, str], float | complex],
    mass_formulation: str = "consistent",
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    structural_damping: float = 0.0,
) -> Q4H8HarmonicResult
```

- `mesh` doit être un `MeshQ4` (2D) ou un `MeshH8` (3D) valide. Q4 accepte
  `thickness_m > 0` et `plane_strain=False` (contrainte plane, défaut) ou
  `True` (déformation plane) ; H8 est 3D sans épaisseur ni `plane_strain`.
- `nodal_forces` est un mapping obligatoire `{(node, axis): valeur}` en N ;
  chaque valeur est réelle ou complexe finie (`float | complex`). Les
  composantes sur DDL fixés sont ignorées et les contributions sur un même DDL
  libre sont sommées ; il faut au moins une composante non nulle sur un DDL
  libre (`ModelError` sinon).
- `fixed_dofs` accepte un mapping homogène nul ou une séquence de paires
  `(node, axis)` ; toute valeur prescrite non nulle lève `ModelError`. Les axes
  sont `"x"`, `"y"` ou `0`, `1` en 2D, `"x"`, `"y"`, `"z"` ou `0`, `1`, `2` en
  3D.
- `frequencies_Hz` contient 1 à **500** fréquences réelles finies `>= 0` ; la
  pulsation `omega = 2 pi f` et `omega²` doivent rester finies. Les fréquences
  sont traitées dans l'ordre demandé. Les matrices `K_ff` et `M_ff` sont
  vérifiées définies positives par Cholesky normalisé, les modes de corps
  rigide doivent être bloqués par composante connexe, et les mécanismes,
  éléments non positifs ou matrices semi-définies lèvent `ModelError`.
- **Limite dense : 120 DDL libres** (`DENSE_DOF_LIMIT = 120`) ; chaque
  fréquence est résolue par élimination de Gauss avec pivotage partiel,
  raffinement et résidu relatif contrôlé à `1e-10`. Une résonance exacte non
  amortie, une valeur sous-normale ou un débordement lèvent `SolveFailed`.
- Le résultat gelé est un `Q4H8HarmonicResult` (alias `HarmonicQ4H8Result`)
  dont les pas sont des `Q4H8HarmonicStep` (alias `HarmonicQ4H8Step`),
  sous-classes de `HarmonicResult`/`HarmonicStep` avec les mêmes champs et
  `to_dict()` JSON strict que ci-dessus. Il n'y a pas d'export VTU/PVD.

### Exemple Q4 exécutable

```python
import catory

mesh = catory.rectangle_q4(1.0, 0.1, 2, 1)
fixed = [(node, axis)
         for node, (x, _y) in enumerate(mesh.points)
         if abs(x) <= 1e-12 for axis in ("x", "y")]
tip = [node for node, (x, _y) in enumerate(mesh.points)
       if abs(x - 1.0) <= 1e-12]
result = catory.solve_harmonic_q4(
    mesh, young_Pa=210e9, poisson=0.3, density_kg_m3=7850.0,
    thickness_m=0.01, fixed_dofs=fixed,
    nodal_forces={(node, "x"): complex(1.0, 0.25) for node in tip},
    frequencies_Hz=[0.0, 50.0, 100.0],
    mass_formulation="lumped", rayleigh_alpha=5.0,
    rayleigh_beta=1e-7, structural_damping=0.02)
step = result.steps[-1]
print(result.dim, result.n_free_dofs, result.total_mass_kg)
print(step.frequency_Hz, step.max_amplitude_m, step.relative_residual)
```

### Exemple H8 exécutable

```python
import catory

mesh = catory.box_h8(1.0, 0.1, 0.1, 2, 1, 1)
fixed = [(node, axis)
         for node, (x, _y, _z) in enumerate(mesh.points)
         if abs(x) <= 1e-12 for axis in ("x", "y", "z")]
tip = [node for node, (x, _y, _z) in enumerate(mesh.points)
       if abs(x - 1.0) <= 1e-12]
result = catory.solve_harmonic_h8(
    mesh, young_Pa=210e9, poisson=0.3, density_kg_m3=7850.0,
    fixed_dofs=fixed,
    nodal_forces={(node, "x"): 1.0 / len(tip) for node in tip},
    frequencies_Hz=[0.0, 50.0, 100.0],
    mass_formulation="consistent", rayleigh_alpha=2.0,
    rayleigh_beta=1e-7, structural_damping=0.01)
step = result.steps[-1]
print(result.dim, result.n_free_dofs, result.total_mass_kg)
print(step.frequency_Hz, step.omega_rad_s, step.max_amplitude_m)
```

## Éléments quadratiques T6, Q8 et T10 (`catory.harmonic_quadratic`)

Le module `catory.harmonic_quadratic` résout la FRF des maillages T6
(triangles quadratiques 2D, `VTK_QUADRATIC_TRIANGLE = 22`), Q8
(quadrilatères sérendipité 2D, `VTK_QUADRATIC_QUAD = 23`) et T10 (tétraèdres
quadratiques 3D, `VTK_QUADRATIC_TETRA = 24`). La géométrie, la rigidité et la
masse réutilisent `catory.modal_t6`, `catory.modal_q8` et `catory.modal_t10` :
`mass_formulation="consistent"` (défaut) ou `"lumped"` par **HRZ**
(Hinton-Rock-Zienkiewicz), qui met à l'échelle les entrées diagonales de la
masse cohérente pour conserver exactement la masse élémentaire par axe et
garantir des masses nodales strictement positives (la somme des lignes peut
s'annuler aux coins du T6 ou devenir négative aux coins du Q8).

```text
solve_harmonic_t6(
    mesh: MeshT6,
    *,
    young_Pa: float,
    poisson: float,
    density_kg_m3: float,
    frequencies_Hz: Sequence[float],
    fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
    nodal_forces: Mapping[tuple[int, str], float | complex] | None = None,
    plane_stress: bool = True,
    thickness_m: float = 1.0,
    mass_formulation: str = "consistent",
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    structural_damping: float = 0.0,
) -> T6HarmonicResult

solve_harmonic_q8(
    mesh: MeshQ8,
    *,
    young_Pa: float,
    poisson: float,
    density_kg_m3: float,
    frequencies_Hz: Sequence[float],
    fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
    nodal_forces: Mapping[tuple[int, str], float | complex] | None = None,
    plane_stress: bool = True,
    thickness_m: float = 1.0,
    mass_formulation: str = "consistent",
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    structural_damping: float = 0.0,
) -> Q8HarmonicResult

solve_harmonic_t10(
    mesh: MeshT10,
    *,
    young_Pa: float,
    poisson: float,
    density_kg_m3: float,
    frequencies_Hz: Sequence[float],
    fixed_dofs: Mapping[tuple[int, str], float] | Sequence[tuple[int, str]] = (),
    nodal_forces: Mapping[tuple[int, str], float | complex] | None = None,
    mass_formulation: str = "consistent",
    rayleigh_alpha: float = 0.0,
    rayleigh_beta: float = 0.0,
    structural_damping: float = 0.0,
) -> T10HarmonicResult
```

- `mesh` doit être un `MeshT6`, `MeshQ8` ou `MeshT10` valide. T6 et Q8 sont
  2D avec `thickness_m > 0` et `plane_stress=True` (contrainte plane, défaut)
  ou `False` (déformation plane, soit `plane_strain = not plane_stress`) ; T10
  est 3D sans épaisseur ni option de plan. `young_Pa > 0`,
  `density_kg_m3 > 0`, `thickness_m > 0` en 2D ; les bornes de Poisson sont
  contrôlées avec marges `1e-6` (`-1 < poisson < 1` en contrainte plane,
  `-1 < poisson < 0.5` en déformation plane et en 3D).
- `nodal_forces` est un mapping `{(node, axis): valeur}` en N à valeurs réelles
  ou complexes finies ; la signature accepte `None` mais `None`, un mapping
  vide ou sans composante non nulle sur un DDL libre lèvent `ModelError`. Les
  forces sur DDL fixés sont ignorées et les contributions sur un même DDL libre
  sont sommées.
- `fixed_dofs` n'admet que des déplacements homogènes nuls (mapping ou séquence
  de paires) ; les axes sont `"x"`, `"y"` ou `0`, `1` en 2D et `"x"`, `"y"`,
  `"z"` ou `0`, `1`, `2` en 3D.
- `frequencies_Hz` contient 1 à **500** fréquences réelles finies `>= 0` dont
  `omega` et `omega²` restent finis ; l'ordre est conservé. **Limite dense :
  120 DDL libres** (`MAX_FREE_DOFS = 120`, `DENSE_DOF_LIMIT = 120`). Les
  mécanismes et modes de corps rigide non contraints lèvent `ModelError` ;
  les résonances exactes non amorties, valeurs sous-normales, débordements et
  résidus relatifs `> 1e-10` lèvent `SolveFailed`.
- **Certification du jacobien courbe** : avant l'assemblage, T6 certifie que le
  déterminant quadratique `det J` est strictement positif partout sur le
  triangle fermé par son minimum polynomial exact ; Q8 certifie la positivité
  sur le carré fermé par représentation Bernstein-Bézier bicubique 4x4 et
  subdivision adaptative de de Casteljau ; T10 certifie la positivité sur le
  tétraèdre fermé par représentation Bernstein-Bézier cubique 20x20 et
  subdivision 1-vers-8. Un élément dégénéré, inversé ou non certifié lève
  `ModelError` ; aucune exactitude polynomiale de quadrature n'est revendiquée
  sur un élément courbe (voir [ELEMENTS.md](ELEMENTS.md)).
- Les résultats gelés `T6HarmonicResult`/`T6HarmonicStep`,
  `Q8HarmonicResult`/`Q8HarmonicStep` et
  `T10HarmonicResult`/`T10HarmonicStep` (alias `HarmonicT6Result`/
  `HarmonicT6Step`, `HarmonicQ8Result`/`HarmonicQ8Step` et
  `HarmonicT10Result`/`HarmonicT10Step`) étendent
  `HarmonicResult`/`HarmonicStep` avec les mêmes champs et un `to_dict()` JSON
  strict. Il n'y a pas d'export VTU/PVD.

### Exemple T6 exécutable

```python
import catory

mesh = catory.t3_to_t6(catory.rectangle(1.0, 0.1, 1, 1))
fixed = [(node, axis)
         for node, (x, _y) in enumerate(mesh.points)
         if abs(x) <= 1e-12 for axis in ("x", "y")]
tip = [node for node, (x, _y) in enumerate(mesh.points)
       if abs(x - 1.0) <= 1e-12]
result = catory.solve_harmonic_t6(
    mesh, young_Pa=210e9, poisson=0.3, density_kg_m3=7850.0,
    thickness_m=0.01, fixed_dofs=fixed,
    nodal_forces={(node, "x"): complex(1.0, -0.5) for node in tip},
    frequencies_Hz=[0.0, 50.0, 120.0],
    mass_formulation="lumped", rayleigh_alpha=5.0,
    rayleigh_beta=1e-7, structural_damping=0.02)
step = result.steps[-1]
print(result.dim, result.n_free_dofs, result.total_mass_kg)
print(step.frequency_Hz, step.max_amplitude_m, step.relative_residual)
```

### Exemple Q8 exécutable

```python
import catory

mesh = catory.q4_to_q8(catory.rectangle_q4(1.0, 0.1, 1, 1))
fixed = [(node, axis)
         for node, (x, _y) in enumerate(mesh.points)
         if abs(x) <= 1e-12 for axis in ("x", "y")]
tip = [node for node, (x, _y) in enumerate(mesh.points)
       if abs(x - 1.0) <= 1e-12]
result = catory.solve_harmonic_q8(
    mesh, young_Pa=210e9, poisson=0.3, density_kg_m3=7850.0,
    thickness_m=0.01, plane_stress=False, fixed_dofs=fixed,
    nodal_forces={(node, "x"): 1.0 / len(tip) for node in tip},
    frequencies_Hz=[0.0, 50.0, 100.0],
    mass_formulation="consistent", structural_damping=0.02)
step = result.steps[-1]
print(result.dim, result.n_free_dofs, step.frequency_Hz,
      step.max_amplitude_m)
```

### Exemple T10 exécutable

```python
import catory

mesh = catory.t4_to_t10(catory.box(1.0, 0.1, 0.1, 1, 1, 1))
fixed = [(node, axis)
         for node, (x, _y, _z) in enumerate(mesh.points)
         if abs(x) <= 1e-12 for axis in ("x", "y", "z")]
tip = [node for node, (x, _y, _z) in enumerate(mesh.points)
       if abs(x - 1.0) <= 1e-12]
result = catory.solve_harmonic_t10(
    mesh, young_Pa=210e9, poisson=0.3, density_kg_m3=7850.0,
    fixed_dofs=fixed,
    nodal_forces={(node, "x"): 1.0 / len(tip) for node in tip},
    frequencies_Hz=[0.0, 50.0, 100.0],
    mass_formulation="lumped", rayleigh_alpha=2.0,
    rayleigh_beta=1e-7, structural_damping=0.01)
step = result.steps[-1]
print(result.dim, result.n_free_dofs, result.total_mass_kg)
print(step.frequency_Hz, step.max_amplitude_m, step.relative_residual)
```

## Limites

Les trois modules denses (`catory.harmonic`, `catory.harmonic_q4_h8` et
`catory.harmonic_quadratic`) sont conçus pour la validation, le prototypage et
les petits modèles (mémoire `O(n²)`, coût `O(n³)` par fréquence). Limite
explicite commune : 120 DDL libres et 500 fréquences par appel ; au-delà, un
solveur creux ou une synthèse modale est requis. Les sept éléments continus
(T3, T4, Q4, H8, T6, Q8, T10) sont couverts par la FRF ; les éléments d'ordre
supérieur restent également couverts en statique, modal, flambement, thermique
et dynamique transitoire via [ELEMENTS.md](ELEMENTS.md), [MODAL.md](MODAL.md),
[BUCKLING.md](BUCKLING.md) et [DYNAMICS.md](DYNAMICS.md). Il n'y a ni
amortissement non proportionnel, ni pré-contrainte, ni intégration temporelle,
ni export VTU/PVD pour les résultats harmoniques. Les portiques et treillis ont
leurs propres solveurs harmoniques dans [STRUCTURES.md](STRUCTURES.md).
