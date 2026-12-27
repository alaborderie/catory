# Barre hyperélastique 1D en déformations finies (`finite_strain`)

Le paquet Python expose le binaire Blood `finite_strain` (barre 1D
hyperélastique en série, grandes déformations, déplacement imposé à droite).
Côté Python, aucune physique n'est réimplémentée : les arguments sont validés,
le fichier texte documenté est écrit, le binaire est exécuté via `engine.run`
et sa sortie est relue et contrôlée. Toutes les résolutions (Newton
tridiagonal, recherche de pas, loi constitutive, énergie) restent dans le
binaire Blood.

Unités SI : m, m², Pa, N, N/m, J. Les indices Python des nœuds et éléments
commencent à 0 ; le numéro de pas commence à 1. Tous les objets sont des
dataclasses gelées : un historique est renvoyé complet et aucun appel ne
modifie un modèle ou un historique précédent.

## Construction et calcul

```python
import catory

bar = catory.FiniteStrainBar([
    catory.FiniteStrainElement(1.0, 1.0e-4, 200e9),  # L, A, E
    (1.5, 2.0e-4, 100e9),                            # triplet équivalent
])
history = bar.history([0.0, 0.5, 1.0, -0.4, 0.0])    # m, cible absolue
step = history.final_step
print(step.force_n, step.stored_energy_j, step.trapezoid_work_j)
print(step.nodes[-1].displacement_m, step.elements[0].stretch)
print(bar.to_text([0.0, 0.5]))                        # modèle texte du binaire
```

`FiniteStrainElement` valide `length_m > 0`, `area_m2 > 0` et
`young_pa > 0` (module d'Young de la limite petite déformation) dans la plage
f64 normale, avec un volume `length_m * area_m2` fini et normal ; la propriété
`volume_m3` renvoie `L A`. `FiniteStrainBar` accepte 1 à 100000 éléments
`FiniteStrainElement` ou triplets `(length_m, area_m2, young_pa)`, ordonnés de
l'extrémité gauche fixe vers la droite, et vérifie que la longueur totale
reste finie. Il expose `elements` et `node_positions_m`.

`to_text(displacements)` écrit le modèle documenté (`material`,
`element`, `displacement`). Les éléments de même `young_pa` partagent une
ligne `material`. Il faut au moins un déplacement, fini et normal (zéro ou
valeur normale f64) ; chaque pas impose une cible absolue, les valeurs
négatives, le déchargement et les cibles répétées sont acceptés. Un
déplacement impossible (`D <= -somme L`) est refusé par le binaire en
`InputRejected`.

`history(displacements, binary=None, workdir=None, timeout=None)` exécute
`finite_strain MODEL_FILE` et renvoie un `FiniteStrainHistory` immuable, avec
`len`, l'itération, l'indexation, le découpage, `displacements` et
`final_step`. Avec `workdir`, `model.txt` et `results.txt` y restent. Le
binaire est cherché par `binary`, `$CATORY_FINITE_STRAIN`,
`$CATORY_HOME/finite_strain/build/finite_strain`, puis
`<dépôt>/finite_strain/build/finite_strain` ; le construire avec
`make -C finite_strain finite_strain`.

| Type | Champs |
| --- | --- |
| `FiniteStrainElement` | `length_m`, `area_m2`, `young_pa` ; propriété `volume_m3` |
| `FiniteStrainNodeState` | `index` (0-based), `x_m`, `displacement_m`, `residual_n` |
| `FiniteStrainElementState` | `index` (0-based), `stretch`, `strain` (`F - 1`), `nominal_stress_pa`, `tangent_pa`, `stiffness_n_m`, `force_n`, `current_length_m`, `energy_density_j_m3`, `energy_j` |
| `FiniteStrainStep` | `number` (1-based), `displacement_m`, `iterations`, `residual_n`, `force_n`, `reaction_left_n`, `tangent_stiffness_n_m`, `stored_energy_j`, `trapezoid_work_j`, `nodes`, `elements` ; propriétés `node_displacements_m`, `element_forces_n`, `element_stretches` |
| `FiniteStrainHistory` | `bar`, `steps` ; propriétés `displacements`, `final_step` |

La contrainte nominale `nominal_stress_pa` est rapportée à l'aire de
référence ; `force_n` est la force nominale de l'élément, positive en
traction. `reaction_left_n` est la réaction à l'extrémité fixe, opposée à la
force imposée à droite. `stored_energy_j` est une fonction d'état ; le travail
trapézoïdal cumulé `trapezoid_work_j` n'est qu'un diagnostic pour des pas
non linéaires. Le modèle est hyperélastique et sans hystérésis : la réponse ne
dépend que du déplacement courant.

## Substitution depuis `PlasticChain`

`FiniteStrainBar.from_plastic_chain(chain)` construit une barre finie à partir
d'une `PlasticChain` existante :

- la géométrie transférée est `length_m` et `area_m2` de chaque
  `ChainElement`, dans le même ordre ;
- le module transféré est `element.material.young_pa` ;
- aucun état plastique n'est transféré : `initial_yield_pa`, `hardening_pa`,
  `PlasticState`, `PlasticHistory`, déformation plastique accumulée et
  contraintes résiduelles n'ont pas de représentation dans le modèle
  hyperélastique.

Deux chaînes de même géométrie et de même module `E` mais de limites
d'élasticité ou d'écrouissage différents donnent exactement la même
`FiniteStrainBar`. Le même historique de déplacement se rejoue avec
`bar.history(chain_history.displacements)` ; les deux calculs repartent de
zéro et seul le déplacement imposé est commun. Ce passage ne poursuit pas un
état plastique.

```python
chain = catory.PlasticChain([
    catory.ChainElement(0.5, 100e-6, catory.PlasticMaterial(200e9, 200e6, 20e9)),
    catory.ChainElement(1.5, 200e-6, catory.PlasticMaterial(100e9, 150e6, 10e9)),
])
bar = catory.FiniteStrainBar.from_plastic_chain(chain)
history = bar.history([0.0, 0.002, 0.0055, -0.0031])
```

L'exemple exécutable [examples/finite_strain.py](examples/finite_strain.py)
montre la divergence à grands déplacements sur un élément (traction et
compression) puis la substitution sur la barre à deux sections de
`examples/plastic_bar.py` :

```sh
PYTHONPATH=python python3 python/examples/finite_strain.py
```

## Erreurs et contrôles de sortie

Les erreurs Python sont celles du paquet : `ModelError` (argument invalide
détecté avant le binaire), `BinaryNotFoundError`, `InputRejected` (statut 2),
`SolveFailed` (statut 1), `SolverError` (délai dépassé ou signal) et
`OutputError` (statut 0 mais sortie incomplète ou incohérente). Les erreurs du
binaire conservent `returncode`, `stderr` et `input_line` quand le diagnostic
nomme une ligne du modèle.

Le lecteur contrôle, en plus du contrat de format (commentaires `#`,
en-têtes, nombre et ordre des enregistrements, entiers canoniques, valeurs
finies), les identités documentées : positions des nœuds, déplacement fixe nul
et déplacement droit égal à la cible, `F = 1 + (u_{e+1}-u_e)/L > 0`, loi
`P`, `C`, énergie `W`, force, raideur, longueur courante, énergie élémentaire,
résidus nodaux, équilibre des forces, raideur série `1 / somme(1/k)`, somme
des énergies et travail trapézoïdal cumulé. Toute divergence lève
`OutputError`.

## Limites

Le binaire est une barre 1D hyperélastique en série avec déplacement imposé à
droite : pas de chargement réparti, pas de force nodale intérieure, pas de
plasticité, d'endommagement, de dynamique ni de 3D, et au plus 100000
éléments. La loi exige `F > 0` ; une compression totale proche de
`D = -somme L` reste licite tant que le calcul converge, mais perd de la
précision relative dans la formulation en déplacement et peut être refusée
(`SolveFailed` ou `InputRejected`) près de l'effondrement. Les sorties hors
plage f64 sont refusées par le binaire (`SolveFailed`). Les tests couvrent la
limite linéaire, la divergence à grands déplacements, les entrées et sorties
incohérentes et les exemples réels :

```sh
make -C finite_strain finite_strain
python3 -m unittest python/tests/test_finite_strain.py -v
```
