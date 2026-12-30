# Dynamique longitudinale 1D (`dynamics`)

Le paquet Python expose le binaire Blood `dynamics` (barre élastique linéaire
1D, masse consistante, Newmark accélération moyenne `beta = 1/4`,
`gamma = 1/2`, pas de temps constant). Tout l'assemblage, l'intégration
temporelle et les bilans sont calculés par le binaire. Côté Python, les valeurs
sont immuables et composables : une géométrie `DynamicBar` peut être réutilisée
pour plusieurs historiques, et les champs nodaux d'un pas peuvent servir de
conditions initiales à un autre calcul.

Unités SI : m, m², Pa, kg/m³, N, s, m/s, m/s², J. Les indices Python des pas,
nœuds et éléments commencent à 0, comme les enregistrements du binaire ; le
nœud 0 est fixe.

## Construction et calcul

```python
import catory

bar = catory.DynamicBar([
    catory.DynamicElement(1.0, 1.0e-4, 210e9, 7800.0),
    (1.2, 2.0e-4, 70e9, 2700.0),          # tuple équivalent
])
forces = [0.0, 500.0, 1000.0, 500.0]      # N, à t = 0, dt, 2 dt, 3 dt
history = bar.history(
    forces,
    dt_s=1.0e-4,
    initial_displacements={1: 1.0e-6},    # m, nœud libre 1
    initial_velocities=[0.0, 0.01],       # m/s, nœuds libres 1..2
)
print(bar.to_text(forces, 1.0e-4))        # fichier texte du binaire
step = history.final_step
print(step.time_s, step.reaction_left_n, step.external_work_j)
print(step.node_displacements_m, step.element_strains)
```

`DynamicElement` valide `length_m > 0`, `area_m2 > 0`, `young_pa > 0`,
`density_kg_m3 > 0`, le volume strictement positif et dans la plage normale des
f64. `DynamicBar` accepte 1 à 100000 éléments en série, de gauche à droite,
avec des positions strictement croissantes. Les nombres doivent être finis et
soit nuls soit dans la plage normale f64 ; `dt_s` doit être strictement positif
et l'historique de force contient au moins une valeur. `history` passe par
`engine.run` et lève `BinaryNotFoundError`, `InputRejected`, `SolveFailed` ou
`SolverError` selon le binaire, avec le chemin et la ligne du modèle si
disponibles.

Les champs initiaux `initial_displacements` (m) et `initial_velocities` (m/s)
acceptent `None`, un dictionnaire `{indice_nœud: valeur}` pour les nœuds libres
1..n, une séquence de n valeurs pour les nœuds libres 1..n, ou une séquence de
n + 1 valeurs incluant le nœud fixe 0 (qui doit valoir 0). Le nœud 0 ne peut
pas recevoir de valeur non nulle. Chaque pas des résultats contient tous les
nœuds `nodes` (index, `x_m`, `displacement_m`, `velocity_m_s`,
`acceleration_m_s2`) et tous les éléments `elements` (index, `strain`,
`stress_pa`), ainsi que les propriétés pratiques `node_displacements_m`,
`node_velocities_m_s`, `node_accelerations_m_s2`, `element_strains` et
`element_stresses_pa`.

## Passage depuis `PlasticChain`

`DynamicBar.from_plastic_chain(chain, densities_kg_m3)` construit une barre
dynamique à partir d'une `PlasticChain` existante :

- la géométrie transférée est `length_m` et `area_m2` de chaque
  `ChainElement` ;
- le module élastique transféré est `element.material.young_pa` ;
- les masses volumiques `densities_kg_m3` (kg/m³) sont fournies séparément,
  une valeur strictement positive par élément.

Le transfert ne transporte aucun état plastique : `initial_yield_pa`,
`hardening_pa`, `PlasticState`, `PlasticHistory`, la déformation plastique
accumulée et les contraintes résiduelles n'ont pas de représentation dans le
modèle dynamique linéaire élastique. Deux chaînes de même géométrie et de même
module `E` mais de limites d'élasticité ou d'écrouissage différents donnent
donc exactement la même `DynamicBar`. Ce passage ne convient qu'à un état
initial élastique (par exemple une géométrie de référence avant chargement), et
pas à la poursuite d'un historique de chargement plastique.

## Reprise au milieu d'un historique

Le binaire ne recharge aucun état interne : chaque lancement repart de `t = 0`
avec les champs initiaux fournis. Les résultats nodaux sont immuables et
directement réutilisables :

```python
restarted = bar.history(
    forces[2:],
    dt_s=1.0e-4,
    initial_displacements=history[2].node_displacements_m,
    initial_velocities=history[2].node_velocities_m_s,
)
# ou, de façon équivalente :
restarted = history.resume(2)
```

La reprise avec les forces `forces[k:]` et les déplacements/vitesses du pas `k`
reproduit les pas suivants de l'historique complet (aux arrondis d'impression
f64 près). Les temps et le travail extérieur redémarrent à zéro : l'identité
d'énergie du nouveau calcul s'écrit par rapport à l'énergie cinétique plus
élastique initiale du pas repris, pas par rapport au repos.

## Contrôles des sorties

Avant de construire les objets immuables, le lecteur vérifie que la sortie est
complète, se termine par un saut de ligne, et que chaque enregistrement `step`,
`node`, `element` a le bon nombre de champs, des entiers canoniques, l'ordre et
les compteurs attendus, des valeurs finies et les positions géométriques. Il
recalcule aussi les incohérences physiques à partir des champs nodaux et
éléments :

- écho du pas de temps, de la force imposée et des champs initiaux au pas 0 ;
- nœud fixe 0 sans déplacement, vitesse ni accélération ;
- déformation `(u_droite - u_gauche) / L` et contrainte `E * déformation` par
  élément ;
- énergies cinétique et élastique totales à partir des vitesses et
  déformations, et énergie de référence au pas 0 ;
- réaction gauche `(m_0 / 6) a_1 - k_0 u_1` et résidu maximal d'équilibre des
  nœuds libres `(M a + K u - f)` ;
- récurrence du travail trapézoïdal et bilan
  `W_k = (T_k + U_k) - (T_0 + U_0)` ;
- absence d'enregistrement supplémentaire ou manquant, et tolérance de
  résidu `1e-7` fois l'échelle locale.

Une sortie malformée ou incohérente lève `OutputError`. Les commentaires `#`
et les lignes vides sont ignorés conformément au contrat du binaire ; les
en-têtes ne portent pas les résultats numériques.

## Exemple VTU

```sh
python3 python/examples/dynamic_bar.py barre_dynamique.vtu
```

L'exemple transfère une géométrie et des modules élastiques depuis une
`PlasticChain`, calcule un historique de force sinusoïdal et écrit au dernier
pas un VTU non structuré 1D : positions aux points, `displacement_m`,
`velocity_m_s`, `acceleration_m_s2`, puis `strain` et `stress_Pa` aux éléments
(lignes à 2 nœuds).

## Vérification de précision (temps et espace dissociés)

Deux vérifications numériques indépendantes séparent la discrétisation
temporelle (schéma de Newmark à accélération moyenne) de la discrétisation
spatiale (éléments linéaires à masse consistante). Elles complètent les tests
de cohérence du wrapper sans modifier le solveur Blood ni l'exemple publié.

### 1. Convergence temporelle seule (`python/tests/test_dynamics.py`)

- **Modèle figé** : la barre hétérogène à deux éléments de
  `python/examples/dynamic_bar.py` (`(1.0, 1e-4, 210e9, 7800.0)` et
  `(1.2, 2e-4, 70e9, 2700.0)`), partant du repos sous la force sinusoïdale en
  bout `F(t) = 500 sin(2000 π t)` sur `[0 ; 2 ms]`.
- **Référence** : solution modale analytique en temps continu du système
  discret à 2 DDL (masse consistante et rigidité exactes des deux éléments),
  évaluée aux 41 instants communs `t_i = i × 50 µs` (`i = 0..40`).
- **Raffinements et bornes préétablies** : `n = 40, 80, 160, 320` pas
  (`dt = 50, 25, 12.5, 6.25 µs`, facteurs `r = 1, 2, 4, 8`). À chaque pas :
  écho du temps à `1e-14 s` près et bilan d'énergie
  `|(T + U) - W| <= 1e-10 J`. Sur les 41 instants communs, l'erreur relative
  maximale normalisée par le pic de référence est contrôlée pour chacun des
  trois champs (`displacement_m`, `velocity_m_s`, `acceleration_m_s2`) : erreur
  strictement positive, ordre successif `log2(e_{r/2} / e_r)` dans `]1.9 ; 2.1[`
  dès `r >= 4`, et erreur `< 0.005` à `r = 8`.
- **Hypothèses et limites** : cette étude gèle la discrétisation spatiale à
  deux éléments ; elle ne mesure pas l'erreur spatiale de la barre hétérogène.

### 2. Convergence spatiale seule au premier mode libre (`python/tests/test_dynamic_modes.py`)

- **Modèle** : barre uniforme encastrée-libre (`L = 1 m`, `A = 1e-4 m²`,
  `E = 200 GPa`, `ρ = 8000 kg/m³`), sans force ni vitesse initiale, initialisée
  à `t = 0` sur le premier mode continu `u(x, 0) = U sin(k x)` avec
  `U = 1e-5 m` et `k = π / (2 L)` (`ω = k sqrt(E / ρ)`). L'appel
  `history([0.0], dt, initial_displacements=...)` évalue uniquement l'instant
  initial : aucune erreur de phase ni de quadrature temporelle n'intervient.
- **Référence discrète et continue** : sur `n = 4, 8, 16, 32` éléments
  uniformes (`h = L / n`, `θ = k h`), le mode nodal `sin(j θ)` diagonalise le
  couple `(K, M)` à masse consistante avec la valeur propre exacte
  `λ = 12 (E / ρ) sin²(θ / 2) / [h² (2 + cos θ)]`, d'où `a_j = -λ u_j` et la
  réaction gauche incluant l'inertie hors diagonale du premier élément
  `R_h = -(E A / h + λ ρ A h / 6) U sin θ`.
- **Bornes préétablies et témoins** :
  - champ d'accélération nodal comparé à `-λ u_j` avec tolérance absolue
    `1e-9 × ω² U` ;
  - réaction gauche comparée à `R_h` avec tolérance absolue `1e-10 × |R_ref|`
    (`R_ref = -E A U k`) ;
  - erreurs signées par rapport à la solution continue :
    `λ / ω² - 1 > 0` (ordre successif dans `[1.9 ; 2.1]`) et
    `1 - R_h / R_ref > 0` (ordre successif dans `[3.9 ; 4.1]`) ;
  - témoins discriminants : la masse diagonale sous-estime `ω²` (erreur de
    signe opposé) et l'omission du terme inertiel dans la réaction dégrade
    l'erreur d'au moins un facteur 10 ;
  - contrôles analytiques séparés (sans appel au binaire) vérifiant l'assemblage
    `M u`, `K u`, le quotient de Rayleigh et l'équilibre ligne par ligne.
- **Hypothèses et limites** : la convergence d'ordre 4 de la réaction `R_h` à
  `t = 0` est spécifique au premier mode sur grille uniforme ; elle ne
  s'étend ni aux contraintes, ni à d'autres chargements, ni à une réaction
  prise en cours d'intégration temporelle. Les deux études sont des
  vérifications numériques et n'apportent aucune validation expérimentale.

### Commandes

Avec le binaire `dynamics` déjà compilé (via `CATORY_DYNAMICS` ou dans
`dynamics/build/dynamics`) :

```sh
python3 -I -m unittest discover -s python/tests -p test_dynamics.py -v
python3 -I -m unittest discover -s python/tests -p test_dynamic_modes.py -v
```

### Mesures sur le binaire `dynamics`

Exécutées sur le binaire `dynamics` SHA-256
`07d106ed90a77a08e149b026e957ebcb29d32721ba7c4a240d438791b76da614` :
`test_dynamics.py` (16 tests OK, 1,071 s) et `test_dynamic_modes.py` (2 tests
OK, 0,007 s), sans saut ni échec.

Convergence temporelle seule (barre à 2 éléments, 41 instants communs) :

| Raffinement `r` | Pas `n` | `dt` (µs) | Erreur rel. `u` (ordre) | Erreur rel. `v` (ordre) | Erreur rel. `a` (ordre) | Bilan max `\|T+U-W\|` (J) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 40 | 50 | `7.524482e-02` (—) | `1.697199e-01` (—) | `2.265361e-01` (—) | `3.469e-17` |
| 2 | 80 | 25 | `2.022894e-02` (1,8952) | `4.479817e-02` (1,9216) | `5.905649e-02` (1,9396) | `4.163e-17` |
| 4 | 160 | 12,5 | `5.117085e-03` (1,9830) | `1.123257e-02` (1,9958) | `1.501853e-02` (1,9754) | `1.110e-16` |
| 8 | 320 | 6,25 | `1.282461e-03` (1,9964) | `2.808115e-03` (2,0000) | `3.768084e-03` (1,9948) | `1.110e-16` |

Convergence spatiale seule au premier mode libre à `t = 0` :

| Grille `n` | Erreur `λ/ω² - 1` (ordre) | Erreur `1 - R_h/R_ref` (ordre) | Écart max `\|a_j + λ u_j\|` (m/s²) | Écart `\|R - R_h\|` (N) | Témoin diag. `λ_diag/ω² - 1` | Témoin sans inertie `\|R_el/R_ref - 1\|` |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | `+1.291605e-02` (—) | `+1.345669e-04` (—) | `3.126e-13` | `1.137e-13` | `-1.278517e-02` | `2.550464e-02` |
| 8 | `+3.216874e-03` (2,0054) | `+8.295455e-06` (4,0199) | `4.377e-12` | `5.684e-14` | `-3.208636e-03` | `6.413149e-03` |
| 16 | `+8.034483e-04` (2,0014) | `+5.166844e-07` (4,0050) | `3.718e-11` | `5.684e-14` | `-8.029325e-04` | `1.605607e-03` |
| 32 | `+2.008137e-04` (2,0003) | `+3.226500e-08` (4,0012) | `1.398e-10` | `5.684e-14` | `-2.007815e-04` | `4.015469e-04` |

## Limites

Comme le binaire documenté dans `dynamics/README.md`, le modèle reste
linéaire élastique 1D en petites déformations, sans amortissement, plasticité,
grandes déformations, effort réparti, condition libre-libre ni chargement
imposé en déplacement. Le pas est constant, la masse est consistante, l'intégrateur
Newmark est unique, les forces sont nodales à l'extrémité droite et le calcul
rend tout l'historique en mémoire. La reprise se fait uniquement par les champs
nodaux `u` et `v` via un nouveau lancement : il n'existe pas de format d'état
interne ni de suite de calcul incrémentale dans le binaire.
