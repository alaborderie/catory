# Barre hétérogène avec interface cohésive (`damage`)

Le paquet Python expose le binaire Blood `damage` (barre élastique 1D en
série avec une interface cohésive de mode I, déplacement imposé à l'extrémité
droite). Côté Python, aucune physique n'est réimplémentée : les arguments sont
validés, le fichier texte documenté est écrit, le binaire est exécuté via
`engine.run` et sa sortie est relue et contrôlée. Toute la résolution de
l'ouverture, de la loi bilinéaire adoucissante, des énergies et de la
dissipation reste dans le binaire Blood. Il n'existe pas de second solveur
Python.

Unités SI : m pour les longueurs et déplacements, m² pour les sections, Pa
pour les modules et contraintes, Pa/m pour la raideur initiale d'interface,
J/m² pour l'énergie de fracture, N pour les forces et réactions, N/m pour les
raideurs, J pour les énergies et travaux. Les indices Python des nœuds et
sections commencent à 0 ; le numéro de pas commence à 1. Tous les objets sont
des dataclasses gelées : un historique est renvoyé complet et aucun appel ne
modifie un modèle ou un historique précédent.

## Construction et calcul

```python
import catory

interface = catory.CohesiveInterface(
    position_m=0.5,                    # m, strictement dans la barre
    area_m2=1.0e-4,                    # m²
    stiffness_pa_per_m=1.0e13,         # K, Pa/m
    strength_pa=30.0e6,                # t_u, Pa
    fracture_energy_j_m2=10000.0,      # Gc, J/m²
)
bar = catory.CohesiveBar([
    catory.CohesiveElement(1.0, 1.0e-4, 200e9),  # L, A, E
    (0.5, 2.0e-4, 100e9),                        # triplet équivalent
], interface)
history = bar.history([0.0, 1e-4, 3e-4, 2e-4, -5e-5, 2e-4, 4e-4])
step = history.final_step
print(step.force_n, step.opening_m, step.damage, step.stored_energy_j)
print(step.interface.cumulative_dissipation_j, step.exact_work_j)
print(bar.to_text([0.0, 1e-4]))       # modèle texte du binaire
```

`CohesiveElement` valide `length_m > 0`, `area_m2 > 0` et `young_pa > 0`
dans la plage f64 normale, avec un volume `length_m * area_m2` fini et normal ;
la propriété `volume_m3` renvoie `L A` et `axial_stiffness_n_m` renvoie
`E A / L`. `CohesiveInterface` valide les cinq grandeurs strictement
positives et normales ; la position doit ensuite vérifier
`0 < position_m < longueur totale`. Les conditions de la loi
`wc = 2 Gc / strength > w0 = strength / K` et de stabilité en déplacement
`C_el A strength / (wc - w0) < 1` sont contrôlées par le binaire, qui refuse
les paramètres instables en `InputRejected`.

`CohesiveBar(elements, interface)` accepte 1 à 100000 éléments
`CohesiveElement` ou triplets `(length_m, area_m2, young_pa)` ordonnés de
l'extrémité gauche fixe vers la droite, et une `CohesiveInterface` (ou le
5-uplet `(position_m, area_m2, stiffness_pa_per_m, strength_pa,
fracture_energy_j_m2)`). Il expose `elements`, `interface`, `total_length_m`,
`node_positions_m` et `interface_node_index`. `node_positions_m` est la
géométrie résolue du binaire : si l'interface tombe dans un élément, celui-ci
est scindé en deux sections élastiques de mêmes aire et module au droit de
l'interface ; les deux nœuds d'interface partagent la même coordonnée `x`
mais restent deux nœuds distincts, d'indices `interface_node_index` et
`interface_node_index + 1`. Si l'interface est à faible distance d'un nœud
existant (tolérance d'arrondi documentée du binaire), ce nœud est utilisé.

`to_text(displacements)` écrit les lignes `material`, `element`, `interface`
et `displacement`. Les éléments de même `young_pa` partagent une ligne
`material`. `displacements` est un itérable non vide de cibles absolues en m,
finies et normales (zéro ou valeur normale f64) ; les valeurs négatives, le
déchargement, la fermeture en compression et les cibles répétées sont
acceptés.

`history(displacements, binary=None, workdir=None, timeout=None)` exécute
`damage MODEL_FILE` et renvoie un `CohesiveHistory` immuable, avec `len`,
l'itération, l'indexation, le découpage, `displacements` et `final_step`. Avec
`workdir`, `model.txt` et `results.txt` y restent. Le binaire est cherché par
`binary`, `$CATORY_DAMAGE`, `$CATORY_HOME/damage/build/damage`, puis
`<dépôt>/damage/build/damage` ; le construire avec `make -C damage damage`.

## Réutilisation de géométrie, de module et de déplacements

Aucun état n'est transféré entre modèles :

- `CohesiveBar.from_plastic_chain(chain, interface)` copie uniquement
  `length_m`, `area_m2` et `material.young_pa` de chaque `ChainElement`, dans
  l'ordre. Limites d'élasticité, écrouissage, `PlasticState`, déformation
  plastique et historique plastique ne sont pas représentés.
- `CohesiveBar.from_finite_strain_bar(bar, interface)` (alias
  `from_finite_strain`) copie uniquement `length_m`, `area_m2` et `young_pa`
  de chaque `FiniteStrainElement`. Extensions, contraintes nominales,
  énergies et historique hyperélastique ne sont pas transférés.
- `bar.replay(history, ...)` accepte un `ChainHistory`, un
  `FiniteStrainHistory` ou un `CohesiveHistory` et rejoue seulement sa suite
  `history.displacements` depuis l'état initial zéro. `bar.history(history.displacements)`
  fait de même directement.

Deux chaînes ou deux barres de même géométrie et de même module `E` produisent
la même `CohesiveBar`, quelles que soient leurs autres propriétés ou leur
histoire passée. Le calcul cohésif repart toujours de `w = 0`, `w_max = 0`,
`d = 0` et sans énergie.

## Reprise en rejouant le passé

L'interface est irréversible et son état dépend du maximum historique
d'ouverture `w_max`. `history.resume(displacements, ...)` concatène la suite
passée `self.displacements` et les nouveaux déplacements, puis relance le
binaire sur toute la séquence : le passé est rejoué et le maximum n'est jamais
perdu. L'historique renvoyé contient les pas passés rejoués puis les nouveaux
pas ; l'historique d'origine et le modèle ne sont pas modifiés. Repartir
directement d'un déplacement déchargé sans rejouer le pic réinitialiserait le
maximum et sous-estimerait l'endommagement.

```python
full = bar.history([0.0, 3e-4, 2e-4, -5e-5])
partial = bar.history([0.0, 3e-4])
resumed = partial.resume([2e-4, -5e-5])
assert resumed.steps == full.steps
```

## Types et champs

| Type | Champs |
| --- | --- |
| `CohesiveElement` | `length_m`, `area_m2`, `young_pa` ; propriétés `volume_m3`, `axial_stiffness_n_m` |
| `CohesiveInterface` | `position_m`, `area_m2`, `stiffness_pa_per_m`, `strength_pa`, `fracture_energy_j_m2` ; propriétés `x_m`, `gc_j_m2`, `peak_opening_m` (`w0`), `rupture_opening_m` (`wc`) |
| `CohesiveNodeState` | `index` (0-based), `x_m`, `displacement_m`, `residual_n` |
| `CohesiveSectionState` | `index` (0-based), `x_left_m`, `x_right_m`, `length_m`, `area_m2`, `young_pa`, `strain`, `stress_pa`, `force_n`, `stiffness_n_m`, `stored_energy_j` ; propriétés `volume_m3`, `energy_j` |
| `CohesiveInterfaceState` | `x_m`, `opening_m`, `max_opening_m` (`w_max`), `traction_pa`, `force_n`, `damage`, `secant_stiffness_n_m`, `tangent_stiffness_n_m`, `stored_energy_j`, `step_dissipation_j`, `cumulative_dissipation_j`, `regime` ; alias `x`, `tangent_n_m`, `energy_j` |
| `CohesiveStep` | `number` (1-based), `displacement_m`, `iterations`, `residual_n`, `force_n`, `reaction_left_n`, `opening_m`, `damage`, `tangent_stiffness_n_m`, `stored_energy_j`, `step_dissipation_j`, `cumulative_dissipation_j`, `exact_work_j`, `regime`, `nodes`, `sections`, `interface` ; propriétés `node_displacements_m`, `section_strains`, `section_stresses_pa`, `section_forces_n`, `elements` (alias de `sections`), `interface_state`, `tangent_n_m`, `work_j` |
| `CohesiveHistory` | `bar`, `steps` ; propriétés `displacements`, `final_step` ; méthode `resume(displacements, ...)` |

Conventions : effort axial et traction positifs en traction, réaction gauche
`reaction_left_n = -force_n`, `tangent_stiffness_n_m` est la pente condensée
`dN/dD > 0` en élastique/déchargement/compression, négative sur la branche
d'adoucissement stable et nulle après rupture complète. `regime` vaut
`compression`, `elastic`, `unloading`, `softening` ou `rupture`. Les énergies
sont `stored_energy_j` (barre + interface réversible), la dissipation
cumulée irréversible `cumulative_dissipation_j` (incrément `step_dissipation_j`)
et le travail exact `exact_work_j = stored_energy_j + cumulative_dissipation_j`.
`max_opening_m` conserve le maximum historique d'ouverture, y compris après
déchargement, compression ou rupture.

## Contrôles de sortie

Avant de construire les objets immuables, le lecteur contrôle que la sortie
est complète, se termine par un saut de ligne, que les enregistrements `step`,
`node`, `section`, `interface` ont le nombre exact de champs, des entiers
canoniques, l'ordre et les compteurs attendus, des valeurs finies et les
positions géométriques résolues (y compris les deux nœuds d'interface de même
coordonnée). Il recalcule indépendamment, à partir des champs de sortie et du
modèle :

- l'écho du déplacement imposé, le nœud fixe à déplacement nul, le nœud droit
  égal à la cible et le saut de déplacement entre les deux nœuds d'interface
  égal à l'ouverture ;
- pour chaque section résolue : bornes, déformation nodale et
  `force / (A E)`, contrainte `E * déformation`, force `A * contrainte`, force
  commune égale à l'effort axial, raideur `A E / L` et énergie stockée
  `force² L / (2 A E)` ;
- la loi d'interface à partir du maximum historique recalculé des ouvertures :
  régime, traction, force `A * traction`, raideur sécante, pente tangente,
  endommagement, énergie stockée et dissipation cumulée segmentée ;
- l'irréversibilité : endommagement et dissipation cumulée non décroissants,
  incrément de dissipation non négatif et cohérent avec la variation de la
  dissipation cumulée ;
- l'équilibre : résidu maximal `|N - N_int|`, tolérances d'équilibre, résidus
  nodaux (fixe, droit, faces d'interface et nœuds internes), réaction gauche,
  effort de barre `k_el (D - w)`, pente globale condensée, somme des énergies
  stockées et travail exact `U + D_cum` ;
- l'égalité des champs résumés du pas et des champs d'interface (ouverture,
  endommagement, dissipation, régime).

Toute divergence lève `OutputError`. Une sortie tronquée, un enregistrement
supplémentaire ou manquant, une ligne vide, un nombre non fini ou un entier
non canonique est refusé. Les erreurs du binaire conservent `returncode`,
`stderr` et `input_line` quand le diagnostic nomme une ligne du modèle
(`InputRejected` statut 2, `SolveFailed` statut 1, `SolverError` pour délai ou
signal, `BinaryNotFoundError` si l'exécutable manque).

## Exemple réel et export VTU

L'exemple [examples/cohesive_bar.py](examples/cohesive_bar.py) construit une
`CohesiveBar` depuis une `PlasticChain` (et vérifie la même barre depuis une
`FiniteStrainBar`), avec une interface à `x = 0.5 m` dans un élément de
0,6 m : le binaire crée deux nœuds distincts à `x = 0.5 m`, une ouverture
égale à leur saut de déplacement et trois sections élastiques. Il rejoue un
cycle de chargement/adoucissement/déchargement/compression/rechargement, puis
vérifie que `resume` rejoue le passé avec le même état final.

```sh
make -C damage damage
PYTHONPATH=python python3 python/examples/cohesive_bar.py
PYTHONPATH=python python3 python/examples/cohesive_bar.py cohesive.vtu
```

Le chemin VTU est optionnel ; s'il est fourni, il est utilisé tel quel et le
fichier est obligatoirement écrit (un argument supplémentaire est refusé avec
le statut 2). Le VTU contient l'état final :

- points : tous les nœuds, dont les deux nœuds distincts à la même coordonnée
  d'interface ; `displacement_m` (m, 3 composantes) et `residual_N` (N) ;
- cellules : les sections élastiques résolues, connectées sans relier les deux
  faces de l'interface ; `strain` (sans unité), `stress_Pa`, `force_N`,
  `stiffness_N_m`, `stored_energy_J`.

Les onze scalaires de l’interface sont attachés à la grille dans
`FieldData`. Ils portent le préfixe `interface_` suivi de `x_m`, `opening_m`,
`max_opening_m`, `traction_Pa`, `force_N`, `damage`, `secant_stiffness_N_m`,
`tangent_N_m`, `stored_energy_J`, `step_dissipation_J` ou
`cumulative_dissipation_J`.

## Tests

```sh
make -C damage damage
PYTHONPATH=python python3 -m unittest python/tests/test_damage.py -v
```

Les tests positifs exécutent le vrai binaire `damage` et comparent à une
référence indépendante de la loi et de l'équilibre condensé : chargement
élastique et unités SI, adoucissement, déchargement, compression, rechargement
sans restauration de la traction, saut d'un pas au-delà du pic puis de la
rupture, dissipation irréversible, géométrie hétérogène avec interface dans un
élément ou sur un nœud, histoires aléatoires reproductibles, reprise par
rejeu du passé, réutilisation depuis `PlasticChain`/`FiniteStrainBar`, exemple
réel et VTU. Les tests négatifs couvrent les validations `ModelError`, les
sorties incohérentes ou mutilées (`OutputError`), les statuts du binaire et
l'argument VTU.

## Limites

Barre 1D en petites déformations, sections élastiques linéaires en série, une
seule interface cohésive de mode I, déplacement imposé seulement à l'extrémité
droite, sans charge répartie, sans force nodale intérieure, sans contact hors
fermeture de l'interface, sans plasticité, viscosité, mixité de modes,
propagation spatiale de fissure, dynamique ni couplage thermique. La géométrie
scindée est reconstruite en Python uniquement pour contrôler la sortie ; le
calcul reste entièrement dans Blood. Le VTU exporte le dernier pas de
l'historique de l'exemple, pas tous les pas.
