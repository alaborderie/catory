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

## Limites

Comme le binaire documenté dans `dynamics/README.md`, le modèle reste
linéaire élastique 1D en petites déformations, sans amortissement, plasticité,
grandes déformations, effort réparti, condition libre-libre ni chargement
imposé en déplacement. Le pas est constant, la masse est consistante, l'intégrateur
Newmark est unique, les forces sont nodales à l'extrémité droite et le calcul
rend tout l'historique en mémoire. La reprise se fait uniquement par les champs
nodaux `u` et `v` via un nouveau lancement : il n'existe pas de format d'état
interne ni de suite de calcul incrémentale dans le binaire.
