# Contact unilatéral 1D (`contact`)

Le paquet Python expose le binaire Blood `contact` (barre élastique linéaire
1D en petites déformations, sections en série, butées rigides unilatérales
sans frottement). Tout l'assemblage, la résolution par ensemble actif et les
diagnostics sont calculés par le binaire. Côté Python, les valeurs sont
immuables : une géométrie `ContactBar` peut être réutilisée pour plusieurs
historiques et aucun appel ne modifie un modèle, une précharge ou un
historique précédent.

Unités SI : m pour les longueurs et déplacements, m² pour les sections, Pa
pour les modules et contraintes, N pour les forces et réactions, N/m pour les
raideurs, J pour les énergies et travaux. Les indices Python des nœuds, des
éléments et des butées commencent à 0 ; le nœud 0 est fixe (`u_0 = 0`) et les
nœuds libres sont `1 .. n`. Les pas des résultats sont numérotés à partir de 1
comme les enregistrements du binaire.

## Construction et calcul

```python
import catory

bar = catory.ContactBar(
    [
        catory.ContactElement(0.5, 2.0e-4, 70e9),   # (L_m, A_m2, E_Pa)
        (1.2, 1.0e-4, 210e9),                      # tuple équivalent
    ],
    stops=[(1, 1.0e-4)],                           # (nœud libre, jeu_m)
)
steps = [
    {1: 1000.0, 2: 500.0},                         # N, +x
    {1: 1500.0, 2: 2000.0},                        # fermeture de la butée
    {1: 500.0, 2: 1000.0},                         # décharge et réouverture
    None,                                          # pas sans charge
]
history = bar.history(steps)
print(bar.to_text(steps))                          # fichier texte du binaire
step = history.final_step
print(step.reaction_left_n, step.energy_residual_j)
print(step.node_displacements_m, step.element_forces_n,
      step.contact_forces_n, step.stop_statuses)
```

`ContactElement` valide `length_m > 0`, `area_m2 > 0`, `young_pa > 0`, le
volume `length_m * area_m2` strictement positif et dans la plage normale des
f64. `ContactStop` valide un nœud libre entier `>= 1` et un jeu `gap_m >= 0`
dans la plage normale f64 (zéro autorisé). `ContactBar` accepte 1 à 100000
éléments en série, de gauche à droite, avec des positions strictement
croissantes, et au plus une butée par nœud libre `1 .. n`. Les butées sont
placées du côté `+x` : `u_i <= gap_i`, ouverture `clearance = gap - u >= 0`,
multiplicateur `lambda >= 0`, complémentarité `lambda * clearance = 0`.

Les charges nodales `load_steps` contiennent au moins un pas et au plus 100000
pas. Chaque pas accepte un dictionnaire `{nœud: force_N}`, une séquence de
couples `(nœud, force_N)`, une séquence de `n` forces des nœuds libres `1..n`,
une séquence de `n + 1` forces nodales incluant le nœud fixe 0, ou `None`
(zéro charge). Une charge au nœud 0 est acceptée : elle ne déforme pas la
barre et est reportée dans `reaction_left_n` et `total_load_n`. Les doublons de
nœud dans un même pas, les valeurs non finies, non numériques ou hors plage
normale f64, les nœuds hors `0..n` et les textes sont refusés par `ModelError`
avant tout lancement de binaire.

`history` passe par `engine.run` et lève `BinaryNotFoundError`, `InputRejected`
(statut 2), `SolveFailed` (statut 1) ou `SolverError` selon le binaire, avec le
chemin et la ligne du modèle si disponibles. `workdir` conserve `model.txt` et
`results.txt`. Construire le binaire depuis la racine avec
`make -C contact contact`.

## Résultats et champs

Chaque `ContactStep` porte les charges totales du pas `loads_n`, les
diagnostics et trois collections immuables : `nodes` (`ContactNodeState` :
`index`, `x_m`, `displacement_m`), `elements` (`ContactElementState` :
`index`, `strain`, `stress_pa`, `force_n`, `stored_energy_j`), `stops`
(`ContactStopState` : `index`, `node`, `gap_m`, `displacement_m`,
`clearance_m`, `contact_force_n`, `is_active`, `status`). Les propriétés
pratiques sont `node_displacements_m`, `element_strains`,
`element_stresses_pa`, `element_forces_n`, `contact_forces_n` et
`stop_statuses`. `history.loads_n` conserve les vecteurs nodaux complets et
`history.resume(step_index)` rejoue les pas restants à partir du pas 0-based
indiqué, sans modifier l'historique d'origine.

Conventions du binaire : effort axial positif en traction ;
`reaction_left_n = -N_0 - f_0` est l'effort du bâti sur la barre en `+x` ;
`total_contact_force_n = somme lambda_i` ; `stored_energy_j = somme U_e` ;
`load_work_term_j = somme f_j u_j` ; `contact_term_j = somme lambda_i u_i`.
L'identité énergétique est algébrique et propre au pas :
`energy_residual_j = 2 U - load_work_term_j + contact_term_j` ; ce n'est pas
un travail incrémental de chemin lorsque le statut d'une butée change.

## Contrôles des sorties

Avant de construire les objets immuables, le lecteur vérifie que la sortie est
complète, se termine par un saut de ligne, que les enregistrements `step`,
`node`, `element`, `stop` ont le nombre exact de champs, des entiers
canoniques, l'ordre et les compteurs attendus, des valeurs finies et les
positions géométriques. Les commentaires `#` et les lignes vides sont ignorés
conformément au contrat du binaire. Le lecteur recalcule indépendamment, à
partir des champs nodaux, élémentaires, des butées et des charges demandées :

- les positions des nœuds, le nœud fixe 0 à déplacement nul et l'écho des jeux ;
- déformation `(u_droite - u_gauche) / L`, contrainte `E * déformation`,
  force `k * (u_droite - u_gauche)`, relation force/section/contrainte et
  énergie stockée `0.5 * k * (du)^2` par élément ;
- non-pénétration `clearance >= 0`, complémentarité `lambda * clearance = 0`,
  statut `contact` avec jeu nul ou `open` avec force nulle, multiplicateur
  positif, écho du déplacement de la butée et du nœud ;
- équilibre de chaque nœud libre `(K u)_j - f_j + lambda_j = 0` et équilibre
  global `reaction_left + total_load - total_contact = 0` ;
- énergie stockée totale, travail nodal, terme de contact et identité
  `2 U - load_work_term + contact_term` avec résidu dans la tolérance ;
- diagnostics `iterations` (1 à `64 + 4 * nombre_de_butées`), `active_stops`,
  `max_penetration_m`, `min_gap_m`, `max_complementarity_n_m`,
  `max_equilibrium_residual_n`, `energy_residual_j`, réactions, totaux et
  `min_contact_force_n`.

Une sortie malformée, tronquée, avec enregistrement supplémentaire ou
incohérence physique lève `OutputError` ; les en-têtes `#` ne portent pas les
résultats numériques.

## Passage depuis `PlasticChain` ou `DynamicBar`

`ContactBar.from_plastic_chain(chain, stops=())` et
`ContactBar.from_dynamic_bar(bar, stops=())` réutilisent uniquement la
géométrie ordonnée (`length_m`, `area_m2`) et le module élastique
(`material.young_pa` pour la chaîne plastique, `young_pa` pour la barre
dynamique). Les masses volumiques, vitesses, accélérations, limites
d'élasticité, écrouissages, déformations plastiques, contraintes résiduelles et
historiques ne sont pas transférés : le modèle de contact est linéaire
élastique sans état interne. Deux chaînes ou barres dynamiques de même
géométrie, section et module `E` produisent exactement la même `ContactBar`.

## Reprise de champs pour scénarios compatibles

`ContactBar.history_from_preload(preload, load_steps)` accepte un vrai
`ChainHistory` calculé par `PlasticChain.history` pour une chaîne de mêmes
éléments ordonnés, mêmes longueurs, sections et modules `E`. L'historique doit
rester purement élastique à tous les pas (aucun écoulement, aucune déformation
plastique, aucun état accumulé ni dissipation, y compris après décharge), son
champ nodal final doit être cohérent avec ses déformations, contraintes,
forces et énergies, et respecter les jeux de toutes les butées. Sinon
`ModelError` est levée avant tout lancement de binaire. Le binaire de contact
n'ayant pas d'entrée de déplacement initial et l'équilibre étant indépendant du
chemin, `load_steps` sont des charges nodales totales : maintenir la force
finale de précharge au nœud droit reproduit son champ final lorsque les butées
sont ouvertes, et remettre la charge à zéro ramène la barre au repos. Le champ
de précharge n'est jamais converti en état plastique et aucun état n'est
ignoré silencieusement.

La reprise en cours d'historique de contact utilise
`history.resume(step_index)` : les charges totales restantes sont rejouées et
reproduisent les mêmes champs avec une numérotation des pas repartant à 1.

## Exemple VTU

```sh
make -C contact contact
PYTHONPATH=python python3 python/examples/contact_bar.py barre_contact.vtu
```

L'exemple transfère une géométrie et des modules élastiques depuis une
`PlasticChain`, place une butée rigide au nœud 1, applique une séquence de
charges nodales hétérogènes avec fermeture puis réouverture, et calcule un
historique. Le VTU non structuré 1D écrit au dernier pas contient les positions
aux points, `displacement_m` et `contact_force_N`, puis `strain`, `stress_Pa`,
`force_N` et `stored_energy_J` aux éléments (lignes à 2 nœuds).

## Limites

Modèle linéaire élastique 1D en petites déformations, sans plasticité,
endommagement, déformation thermique, dynamique, grandes déformations ni
frottement. Les butées sont rigides, uniquement du côté `+x`, aux nœuds libres,
avec un jeu fixe et au plus une butée par nœud ; pas de butée élastique, de
contact bilatéral ni de pénalité. L'équilibre de chaque pas est résolu
indépendamment des pas précédents (pas de variable d'histoire de contact). Les
raideurs `E A / L` doivent rester finies et positives ; les contrastes extrêmes
ou les annulations dans les différences de déplacement peuvent perdre de la
précision, les tolérances étant relatives et locales. Limites du binaire :
100000 éléments, 100000 pas, 1000000 lignes de charge et
`64 + 4 * nombre_de_butées` itérations par pas. La reprise se fait par
nouveau lancement avec des charges totales ou par `resume` ; il n'existe pas de
format d'état interne incrémental dans le binaire.
