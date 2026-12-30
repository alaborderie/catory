# Validation du point matériel plastique uniaxial

Étude reproductible du point matériel uniaxial en petite déformation, avec
écrouissage isotrope linéaire, via l'API Python `catory.PlasticMaterial` et le
vrai exécutable Blood `plastic`. Il n'y a ni maillage, ni assemblage, ni
équilibre global, ni second moteur : le calcul constitutif est fait par le
binaire Blood, le client Python écrit le modèle texte et lit ses enregistrements,
et les références sont des formules fermées calculées indépendamment en
arithmétique rationnelle exacte.

## Modèle et références fermées

Pour un module d'Young `E > 0`, une limite initiale `Y > 0` et un module
d'écrouissage `H >= 0`, l'état après un pas de déformation totale imposée
`epsilon` comporte la déformation plastique signée `p`, la déformation
plastique cumulée `alpha >= 0` et la dissipation cumulée `D = Y alpha`. La
contrainte d'essai est `sigma_tr = E (epsilon - p_ancien)` et la limite
courante `sigma_y = Y + H alpha_ancien`. Si `|sigma_tr| <= sigma_y`, le pas est
élastique, la tangente vaut `E` et l'état plastique ne change pas. Sinon,
avec `s = signe(sigma_tr)` :

```text
dgamma = (|sigma_tr| - sigma_y) / (E + H)
p      = p_ancien + s dgamma
alpha  = alpha_ancien + dgamma
sigma  = s (Y + H alpha)
tangente = E H / (E + H)        (0 si H = 0)
```

L'énergie stockée vaut `sigma^2 / (2 E) + H alpha^2 / 2`, la dissipation
cumulée `Y alpha`, et le travail cumulé `integral sigma d epsilon` vérifie à
chaque pas l'identité exacte `travail = énergie stockée + dissipation`. Le
travail est intégré séparément par segments analytiques : dans une branche
monotone, la contrainte est affine entre les seuils exacts
`p_ancien +/- (Y + H alpha_ancien) / E`, où la pente passe de `E` à
`E H / (E + H)` (ou `0` si `H = 0`). La règle du trapèze est exacte sur chaque
segment affine. Sur une branche qui saute un seuil, la quadrature trapézoïdale
directe entre les extrémités est fausse : pour le trajet grossier, le premier
pas `0 -> 0,0032` donne `0,384 MJ/m³` en trapèze direct contre `0,584 MJ/m³`
en segments exacts, et le pas `0,002 -> -0,0014` donne `0,476 MJ/m³` contre
`0,716 MJ/m³`. Toutes les références restent des fractions exactes jusqu'à
l'écriture du rapport ; aucune équation n'est résolue par un second moteur.

## Cas étudiés

Huit cas couvrent le cycle analytique, le trajet grossier, les paliers,
l'inversion, les deux écrouissages et la subdivision des branches.

| Cas | `E` (GPa) | `Y` (MPa) | `H` (GPa) | Déformations totales imposées | Objet |
| --- | ---: | ---: | ---: | --- | --- |
| `cycle_sept_pas` | 200 | 200 | 20 | `[0, 10, 32, 20, 8, -14, 0]` en `1e-4` | Cycle à sept pas, seuils dans les deux sens |
| `trajet_grossier` | 200 | 200 | 20 | `[0, 32, 20, -14, 0]` en `1e-4` | Mêmes extrémités en sautant les seuils |
| `palier_00317` | 210 | 250 | 2 | `[0,00317, 0,00317]` | Palier répété au voisinage d'arrondi |
| `palier_00121` | 210 | 250 | 2 | `[0,00121, 0,00121]` | Palier répété au voisinage d'arrondi |
| `palier_parfait` | 200 | 200 | 0 | `[0,002, 0,003, 0,003]` | Écrouissage nul, palier puis pas répété |
| `inversion_ecrouissage_positif` | 200 | 200 | 20 | `[0,002, 0, -0,002, 0]` | Inversion avec écrouissage |
| `inversion_ecrouissage_nul` | 200 | 200 | 0 | `[0,002, 0, -0,002, 0]` | Même inversion sans écrouissage |
| `subdivision_branches` | 200 | 200 | 20 | chaque branche du cycle en deux sous-pas (13 pas) | Invariance des sommets |

Le cycle à sept pas retrouve exactement les valeurs fermées : contraintes
`[0, 200, 240, 0, -240, -280, 0] MPa`, déformations plastiques signées
`[0, 0, 20, 20, 20, 0, 0]` en `1e-4`, déformations plastiques cumulées
`[0, 0, 20, 20, 20, 40, 40]` en `1e-4`. À chaque sommet le travail vaut
`sigma^2 / (2 E) + H alpha^2 / 2 + Y alpha`. Au retour final à déformation
nulle : énergie stockée `4/25 = 0,16 MJ/m³`, dissipation `4/5 = 0,80 MJ/m³`
et travail `24/25 = 0,96 MJ/m³`. Voici le détail du cycle, exploitable pour un
article (énergies en `MJ/m³`) :

| Pas | `epsilon` (`1e-4`) | `sigma` (MPa) | `p` (`1e-4`) | `alpha` (`1e-4`) | tangente (GPa) | régime | énergie stockée | dissipation | travail cumulé |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 0 | 200 | élastique | 0 | 0 | 0 |
| 2 | 10 | 200 | 0 | 0 | 200 | élastique | 0,10 | 0 | 0,10 |
| 3 | 32 | 240 | 20 | 20 | 18,181818 | plastique | 0,184 | 0,40 | 0,584 |
| 4 | 20 | 0 | 20 | 20 | 200 | élastique | 0,04 | 0,40 | 0,44 |
| 5 | 8 | -240 | 20 | 20 | 200 | élastique | 0,184 | 0,40 | 0,584 |
| 6 | -14 | -280 | 0 | 40 | 18,181818 | plastique | 0,356 | 0,80 | 1,156 |
| 7 | 0 | 0 | 0 | 40 | 200 | élastique | 0,16 | 0,80 | 0,96 |

## Mise en œuvre et données

`measure.py` appelle `catory.PlasticMaterial(...).history(..., binary=...)` avec
le binaire `plastic/build/plastic`. Pour chaque pas il enregistre la référence
fermée (contrainte, déformation plastique, `alpha`, limite courante, tangente,
dissipations, énergie stockée, travail incrémental et cumulé, seuils et segments
de travail) et la mesure du moteur, puis les écarts normalisés par des échelles
de contrainte, déformation, tangente et énergie propres au cas. Les seuils de
verdict sont `1e-12` pour tous les écarts normalisés, `0` pour les désaccords de
régime, `0` pour la dissipation d'un pas de palier répété, `0` pour les
variations de palier (normalisées `1e-12`) et `1e-12` pour les écarts de
subdivision. Le script échoue si une identité rationnelle exacte du travail ou
une métrique dépasse son seuil.

`results.json` est le rapport complet, sans horodatage : il contient les huit
cas, leurs 40 pas détaillés, le résumé des cas, la comparaison des deux
écrouissages, les seuils, le verdict et les empreintes. La rubrique `provenance` donne les chemins des sources
Blood du point, les empreintes SHA-256 des sources et du binaire exécuté,
les versions Blood et Python et les commandes de reproduction.

## Commandes

Pour une relecture sans calcul, consulter le verdict et les écarts dans
[le rapport archivé](results.json). Les commandes de la rubrique
`provenance` décrivent la mesure d’origine.

Pour un rejeu depuis la racine du dépôt, écrire le nouveau rapport dans
un répertoire temporaire. Les tests relancent aussi le binaire et comparent
les mesures au rapport archivé.

```sh
make -C plastic plastic
out=$(mktemp -d) || exit 1
python3 -I plastic/validation/measure.py --json "$out/results.json"
python3 -m unittest discover -s plastic/validation -v
```

Résultat du 27 décembre 2026 sous Linux : `measure.py` termine avec
`plastic validation PASS`, code 0, et les 13 tests passent. Le rapport
`results.json` est reproductible et contient `passed = true`,
`verdict = "PASS"` et `failures = []`.

## Résultats mesurés et verdict

Maximums sur les huit cas et 40 pas, avec le seuil normalisé `1e-12` :

| Grandeur | Écart normalisé maximal |
| --- | ---: |
| contrainte | `3.559e-16` |
| tangente | `1.135e-18` |
| déformation plastique | `1.693e-16` |
| déformation plastique cumulée | `3.386e-16` |
| limite courante | `0.0` |
| énergie stockée | `1.894e-16` |
| dissipation cumulée | `2.308e-16` |
| travail incrémental | `3.787e-16` |
| travail cumulé | `3.787e-16` |
| désaccords de régime | `0` |

Tous les pas ont une identité rationnelle exacte du travail et les régimes
correspondent à la référence. Les paliers répétés à `0,00317` et `0,00121`
restent sur un régime élastique avec une dissipation nulle, une déformation
plastique et une énergie stockées inchangées, et une tangente égale à `E` ;
le palier parfait `H = 0` garde `sigma = 200 MPa`, une tangente plastique nulle
et une énergie stockée constante `100 000 J/m³`. La subdivision des branches
retrouve les sept sommets du cycle avec des écarts normalisés maximaux de
`1.549e-16` en contrainte et `5.421e-17` en état, nuls en tangente et énergie.

Comparaison des deux inversions sur le même trajet `[0,002, 0, -0,002, 0]` :

| Cas | Contrainte maximale en valeur absolue (MPa) | `alpha` final | énergie stockée finale (J/m³) | dissipation finale (J/m³) | travail final (J/m³) | tangente plastique (GPa) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `inversion_ecrouissage_nul` | 200 | 0,003 | 100 000 | 600 000 | 700 000 | 0 |
| `inversion_ecrouissage_positif` | 251,239669 | 0,002561983 | 120 961,683 | 512 396,694 | 633 358,377 | 18,181818 |

Le tableau `case_summary` et les pas détaillés de `results.json` fournissent
les valeurs fermées et mesurées de chaque cas pour chaque historique.

## Tests et falsifications

`test_validation.py` contient 15 tests :

- référence exacte : cycle à sept pas et valeurs fermées, travail du trajet
  grossier découpé aux seuils exacts avec rejet du trapèze direct, paliers sans
  dissipation, invariance des sommets subdivisés, inversion avec et sans
  écrouissage, identités rationnelles exactes de tous les cas ;
- binaire réel : construction complète des huit cas via l'API catory et le
  binaire Blood, verdict vert, paliers vérifiés, valeurs finales du cycle ;
  déterminisme de deux exécutions et accord avec un appel direct de l'API ;
- vérification de chaque pas contre la référence rationnelle et comparaison des données enregistrées avec un rejeu du binaire, hors métadonnées de compilation et de plateforme ;
- provenance et verdicts négatifs : correspondance de `results.json` avec les
  sources courantes, rejet des métriques de cas et de résumé falsifiées, des
  régimes incohérents, des identités non exactes, des cas manquants ou renommés,
  des paliers falsifiés (variation, dissipation, régime, tangente), des écarts
  de subdivision falsifiés, de la comparaison d'écrouissage absente ; un seuil
  à `0,5` fois la borne reste accepté et `2` fois la borne est rejeté ; aucun
  livrable ne contient de référence au document de travail ni de chemin privé.

## Limites

Point matériel seul, uniaxial, petite déformation, écrouissage isotrope
linéaire uniquement ; aucun état triaxial, contrainte plane ou déformation
plane, aucun écrouissage cinématique, adoucissement, viscosité, endommagement,
dilatation thermique ni couplage éléments finis. Les déformations sont imposées
en total, sans contrôle en contrainte. Les tolérances portent sur des écarts
normalisés par cas et comparés à des références fermées exactes ; les paliers
évaluent le comportement d'arrondi du binaire sur les valeurs indiquées, sans
généralisation à d'autres échelles de déformation. Aucun calcul Cast3M, aucun
second moteur, aucune machine virtuelle et aucun lancement différé n'ont été
utilisés.
