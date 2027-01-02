# Validation EF du bicouche thermoélastique T3

On étudie une plaque de
longueur `L = 0,4 m`, de hauteur `H = 0,2 m` et d'épaisseur `t = 0,01 m`,
formée de deux couches horizontales de `0,1 m` de hauteur. On utilise
les binaires Blood réels `plane` et `thermal`, en PCG et en LDLᵀ.

## Scénario et cible analytique

De bas en haut, les matériaux sont :

| Couche | `k` (W/(m K)) | `E` (GPa) | `nu` | `alpha` (1/K) |
| --- | ---: | ---: | ---: | ---: |
| inférieure | 10 | 210 | 0,30 | `12e-6` |
| supérieure | 30 | 70 | 0,33 | `24e-6` |

Températures imposées : `100 °C` en bas, `20 °C` en haut, référence `20 °C`,
flux vertical imposé `+6000 W/m²` en bas. La référence indépendante
`plane/validation/thermoelastic/oracles.py` donne :

- température aux interfaces : `100 °C`, `40 °C`, `20 °C` ;
- flux uniforme `(0, 6000) W/m²` ;
- déformation axiale libre `(11040 - 5880 z) / 13` microdéformations avec
  `z = y / 0,1 m`, soit `849,230769e-6` en `y = 0` et `396,923077e-6` en
  `y = 0,1 m` ;
- contraintes `sigma_xx` aux bornes des couches : inférieure
  `-23,261538` puis `+32,953846 MPa`, supérieure `-5,815385` puis
  `-3,876923 MPa` ; le saut à l'interface vaut `38,769231 MPa` ;
- efforts nodaux analytiques aux extrémités, intégrés **arête par arête**
  avec les deux valeurs `l` et `h` de la couche de l'arête :
  `t d (2 l + h) / 6` et `t d (l + 2 h) / 6`, signés par la normale
  sortante (`-` en `x = 0`, `+` en `x = L`). Les arêtes aboutissant à
  l'interface utilisent chacune les valeurs de leur propre couche : la
  discontinuité n'est jamais moyennée ;
- appuis explicites : `ux = uy = 0` en `(0, 0)` et
  `uy = -B L² / 2 = 0,361846154 mm` en `(L, 0)`, qui retirent seulement les
  trois mouvements rigides. Aucun appui caché n'est ajouté par
  `thermal_expansion` ; un modèle sans ces appuis est refusé par le contrôle
  de mécanisme (code 2).

Le test `AnalyticReference` vérifie aussi les identités analytiques par fractions
exactes (`fractions.Fraction`) : `A * 1e6 = 11040/13`, contraintes exactes
`-302400000/13`, `428400000/13`, `-75600000/13`, `-50400000/13` Pa, sommes
`l + h` et `(3 i + 1) l + (3 i + 2) h` nulles, résultante et moment des
efforts nodaux nuls. Il vérifie qu'un lissage de la discontinuité casse
l'identité de moment de `646,153846 N m`.

## Mise en œuvre

`measure.py` construit quatre maillages conformes `ny = 4, 8, 16, 32` avec
`nx = 2 ny` ; `ny` est pair pour que `y = 0,1 m` soit une ligne de nœuds et
que chaque triangle appartienne entièrement à une couche. Les groupes de
cellules `lower` et `upper` sont des `catory.CellGroup` réutilisables, les
propriétés sont des `catory.Material` partagés entre le modèle thermique et
le modèle mécanique, affectés par `assign_material`. Le champ thermique est
transmis par `PlaneModel.thermal_expansion(field, reference=20, unit="degC")`
sans `alpha` explicite : chaque matériau utilise son propre `alpha`. Les deux
solveurs sont appelés avec `binary=...` sur les exécutables reconstruits. La
substitution de matériaux réutilise le même maillage, les mêmes groupes et
la même fonction `build_models` avec les deux `Material` échangés ; elle
donne une interface exacte à `80 °C` sans réécrire le scénario.

`measure.py` vérifie pour chaque niveau et chaque méthode : température et
flux par rapport à l'oracle, bilan énergétique thermique (source, flux
imposé, réaction, déséquilibre absolu), erreur L2 relative du déplacement
par rapport au déplacement exact multicouche (`oracles.displacement_l2_error`,
quadrature de Dunavant à 6 points), erreur L2 et maximale de contrainte
élémentaire au centroïde, post-traitement indépendant de la contrainte à
partir du déplacement et des matériaux locaux, réactions d'appui, résultantes
et moments des réactions et des efforts appliqués, équilibre annoncé par le
solveur, écarts PCG/LDLᵀ, convergence en déplacement et en contrainte. Les
critères sont regroupés dans `thresholds()` et `check_thermal`,
`check_mechanics`, `check_convergence` ; le script sort avec un code non nul
si un critère échoue.

## Commandes

Depuis la racine du dépôt :

```sh
make -C plane plane
make -C thermal thermal
python3 -I plane/validation/bilayer/measure.py \
  --json plane/validation/bilayer/results.new.json
python3 -m unittest discover -s plane/validation/bilayer -v
PYTHONPATH=python python3 python/examples/bilayer.py bilayer.vtu
```

Résultat du 27 décembre 2026 sous Linux : `measure.py` termine avec
`bilayer validation PASS`, code 0, et les 14 tests passent. Le rapport
`results.json` est reproductible et contient les empreintes des sources
Blood, des binaires `plane` et `thermal`, l'environnement, les seuils et
`passed = true`.

Le rapport a été rejoué le 2 janvier 2027 sur les sources présentes : toutes
les valeurs physiques sont identiques au bit près, seules les empreintes
et la chaîne d’outils changent (clang 21.1.8 d’Ubuntu, Python 3.14.4). Les six rapports précédents sont archivés sous
[`history/bilayer-5e1abe6c.json`](../history/bilayer-5e1abe6c.json),
[`history/bilayer-fa966683.json`](../history/bilayer-fa966683.json),
[`history/bilayer-a8926302.json`](../history/bilayer-a8926302.json),
[`history/bilayer-8a8b5edb.json`](../history/bilayer-8a8b5edb.json),
[`history/bilayer-1c3de4b5.json`](../history/bilayer-1c3de4b5.json) et
[`history/bilayer-fbec1a2e.json`](../history/bilayer-fbec1a2e.json).

## Mesures thermiques

Les deux bords horizontaux sont à température imposée. Il reste
`(2 ny + 1)(ny − 1)` DDL thermiques libres. Les erreurs de température sont en °C
(équivalentes en K pour un écart), les erreurs de flux sont normalisées par
`6000 W/m²`, et le déséquilibre est donné en valeur absolue en W.

| `ny` | DDL libres | itér. CG/LDLᵀ | erreur T CG/LDLᵀ (°C) | erreur flux CG | déséquilibre CG/LDLᵀ (W) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 27 | 3 / 1 | `2.84e-14` / `1.42e-14` | `5.76e-15` | `1.33e-15` / `1.53e-14` |
| 8 | 119 | 7 / 1 | `1.40e-11` / `2.84e-14` | `5.05e-12` | `2.25e-14` / `2.11e-14` |
| 16 | 495 | 18 / 1 | `3.66e-10` / `5.68e-14` | `1.49e-10` | `6.36e-14` / `6.00e-15` |
| 32 | 2015 | 44 / 1 | `4.93e-10` / `2.13e-13` | `4.00e-10` | `4.49e-13` / `1.44e-13` |

La différence de température détermine le flux dans les couches. La charge
ajoutée au bord inférieur déjà à température imposée modifie uniquement la
réaction. Sa puissance vaut `24 W` (`6000 W/m² × 0,4 m × 0,01 m`), la
réaction vaut `-24 W` et le déséquilibre maximal absolu est `4.49e-13 W`,
sous le seuil de `1e-9 W`. L'écart maximal PCG/LDLᵀ de température est
`4.93e-10 °C`.

## Mesures mécaniques et convergence

Erreur L2 relative de déplacement `u`, ordre observé `p_u`, erreur L2 de
contrainte `sigma` en Pa·m et ordre `p_s` (résultats PCG ; LDLᵀ coïncide à
mieux que `3.70e-9` en contrainte normalisée). DDL libres = `2 N - 3`.

| `ny` | DDL libres | `u` relatif | `p_u` | `sigma` L2 (Pa·m) | `p_s` | `sigma` max (MPa) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 87 | `8.638020e-2` | | `3.896911e6` | | `16.1024` |
| 8 | 303 | `2.894956e-2` | 1.577 | `2.102158e6` | 0.890 | `8.9119` |
| 16 | 1119 | `8.608129e-3` | 1.750 | `1.079420e6` | 0.962 | `4.3264` |
| 32 | 4287 | `2.456470e-3` | 1.809 | `5.440223e5` | 0.989 | `2.1380` |

Ordres finaux : `p_u = 1.809`, `p_s = 0.989`, dans les bornes
`[1.65, 2.15]` et `[0.80, 1.20]`. L'erreur L2 de déplacement et l'erreur L2
de contrainte diminuent à chaque raffinement. La contrainte étant constante
par T3, les contraintes exactes sont comparées au centroïde de chaque
triangle. Les moyennes `sigma_xx` des rangées de triangles immédiatement sous
et sur l'interface approchent les limites analytiques sans les lisser :

| `ny` | `sigma_xx` sous l'interface (MPa) | `sigma_xx` au-dessus (MPa) | erreur de saut relative |
| ---: | ---: | ---: | ---: |
| 4 | `20.5036` | `-2.7913` | `0.3991` |
| 8 | `27.2024` | `-4.8790` | `0.1725` |
| 16 | `29.9100` | `-5.5030` | `0.0866` |
| 32 | `31.3423` | `-5.7016` | `0.0445` |

Limites analytiques : `+32.953846 MPa` et `-5.815385 MPa`, saut
`38.769231 MPa`. Pour chaque solveur, le verdict exige au maillage le
plus fin une erreur absolue sur le saut divisée par la valeur absolue du
saut analytique inférieure ou égale à 5 %. Ce seuil concerne ce cas test.

Bilans et réactions (maximum sur les quatre niveaux et les deux méthodes) :

| Grandeur | Maximum |
| --- | ---: |
| écart d'appui prescrit normalisé | `0.0` |
| réaction d'appui maximale normalisée | `7.86e-11` |
| écart de post-traitement de contrainte normalisé | `1.31e-13` |
| bilan des résultantes de réaction normalisé | `9.55e-13` |
| bilan des moments de réaction normalisé | `6.10e-13` |
| bilan des efforts appliqués normalisé (force / moment) | `0.0` / `0.0` |
| équilibre annoncé par le solveur normalisé (force / moment) | `7.86e-11` / `5.77e-11` |
| écart PCG/LDLᵀ normalisé (déplacement / contrainte / réaction) | `2.30e-11` / `3.70e-9` / `1.37e-10` |
| résidu maximal PCG / LDLᵀ | `4.67e-11` / `2.99e-14` |

Les efforts analytiques appliqués sont auto-équilibrés : leur résultante et
leur moment sont nuls à la précision machine. Les réactions d'appui sont de
l'ordre du résidu du solveur, et non un effort imposé.

## Tests, verdicts négatifs et exemple

`test_bilayer.py` contient 14 tests :

- oracle et fractions exactes : valeurs analytiques, saut d'interface, identités
  des efforts et moments, intégration arête par arête et rejet du lissage de
  la discontinuité ;
- géométrie : quatre maillages conformes, partition des groupes, trois appuis
  explicites exacts, fichiers de modèle avec matériaux par cellule, absence
  d'appui caché ;
- substitution : mêmes maillage, groupes et fonction de scénario avec les
  matériaux échangés, interface à `80 °C`, flux `6000 W/m²`, bilan thermique ;
- solveurs réels : passage PCG et LDLᵀ au niveau 8, verdicts thermique et
  mécanique satisfaits ;
- exemple de bout en bout avec écriture VTU ;
- provenance : `results.json` correspond aux sources courantes et passe ;
- verdicts négatifs : rejet des déséquilibres thermiques `+1 W` et `-1 W`,
  des sauts nuls pour chaque solveur, des erreurs de température, flux, bilan, réaction, des écarts PCG/LDLᵀ,
  des résidus, appuis, post-traitement, bilans de réaction et d'efforts
  appliqués, équilibre annoncé, erreurs de convergence, ordres non positifs
  ou hors bornes et seuils finaux. Un déséquilibre `-5e-10 W` reste accepté.

`python/examples/bilayer.py` utilise uniquement `catory` et les solveurs
réels. Il résout le scénario de base (interface `40 °C`) puis les matériaux
échangés (interface `80 °C`) avec la même fonction `run_scenario`, sans
réécrire le maillage, les groupes, les appuis ou les chargements. Il imprime
les valeurs exactes et le saut approché aux rangées voisines de l'interface,
et écrit un VTU si un chemin est fourni.

## Limites

Validation T3 en contrainte plane, conduction stationnaire, couplage
unidirectionnel, matériaux isotropes linéaires, maillages rectangulaires
structurés uniquement, champ thermique linéaire par morceaux. Les quatre
niveaux servent à mesurer des ordres empiriques, sans estimation d'erreur ni
majoration. La contrainte T3 est constante par triangle : les valeurs
ponctuelles exactes à l'interface ne sont pas évaluées directement, mais
approchées par les moyennes des rangées adjacentes et contrôlées par l'erreur de contrainte
et le saut. Aucune mesure 3D, transitoire, million de DDL, Cast3M ou VM n'est
revendiquée ; aucun lancement différé n'a été effectué.
