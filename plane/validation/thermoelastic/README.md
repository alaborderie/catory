# Validation thermoélastique T3 en contrainte plane

Vérifications du couplage thermique stationnaire vers l'élasticité plane T3
`ThermalModel.solve()` -> `PlaneModel.thermal_expansion(result, ...)` sur **le
même maillage**. Les oracles analytiques restent indépendants du code éléments
finis (`oracles.py`, bibliothèque standard seule) et les tests lancent les
binaires Blood réels (`test_thermoelastic.py`). La mesure couplée reproductible
est produite par `measure.py` et enregistrée dans `results.json`.

## État actuel

Sur la base courante :

- `PlaneModel.thermal_expansion(result, *, alpha, reference, unit="K")` est
  implémenté dans le paquet Python et le solveur Blood `plane` accepte
  `expansion` et `temperature` par nœud. Les modèles purement mécaniques sans
  ces données restent inchangés.
- Les 21 tests de `plane/validation/thermoelastic` passent, y compris la classe
  historiquement nommée `FutureThermalExpansionAPI` : son nom et sa docstring
  d'origine sont conservés, mais tous ses tests sont désormais verts.
- `python/examples/thermoelastic.py` s'exécute de bout en bout et écrit un VTU.
- `measure.py` mesure réellement le couplage via `thermal_expansion` sur les
  binaires Blood reconstruits (`plane/build/plane` et `thermal/build/thermal`)
  et écrit `results.json`. Le JSON contient les erreurs, bilans, ordres,
  hypothèses, seuils et empreintes des sources et des binaires.
- `results.json` a été rejoué le 2 janvier 2027 sur les sources présentes :
  toutes les valeurs physiques sont identiques au bit près, seules les
  empreintes et la chaîne d’outils changent (clang 21.1.8 d’Ubuntu, Python 3.14.4). Les six rapports
  précédents sont archivés sous
  [`history/thermoelastic-5e1abe6c.json`](../history/thermoelastic-5e1abe6c.json),
  [`history/thermoelastic-fa966683.json`](../history/thermoelastic-fa966683.json),
  [`history/thermoelastic-a8926302.json`](../history/thermoelastic-a8926302.json),
  [`history/thermoelastic-8a8b5edb.json`](../history/thermoelastic-8a8b5edb.json),
  [`history/thermoelastic-1c3de4b5.json`](../history/thermoelastic-1c3de4b5.json) et
  [`history/thermoelastic-fbec1a2e.json`](../history/thermoelastic-fbec1a2e.json).

### Notice provisoire du couplage T3

Le couplage est **unidirectionnel** : un champ de conduction stationnaire est
transmis directement au modèle mécanique de contrainte plane, sur le même
maillage, avec un seul matériau isotrope, un seul coefficient `alpha` et une
seule référence. Il n'y a ni retour du champ mécanique sur la température, ni
mécanique 3D couplée, ni matériaux multiples, ni transitoire. Les appuis restent
entièrement explicites ; le mutateur n'en ajoute aucun et un modèle muté sans
appuis est refusé par le contrôle de mécanisme.

Pour chaque triangle T3, la température élémentaire est la moyenne des trois
températures nodales, la déformation thermique vaut
`eps_th = alpha * (mean(T) - reference) * I`, le chargement nodal cohérent est
`f_th = integral_A B^T D eps_th t dA` et la contrainte est
`sigma = D (epsilon - eps_th)`. Les unités `K` et `degC` sont acceptées pour le
champ thermique et pour la référence (`unit="K"` par défaut), avec conversion
automatique avant de former `DeltaT = T - reference` en kelvin. Les arguments
invalides lèvent `ModelError` sans modifier le modèle.

Les mesures ci-dessous sont celles du mutateur `thermal_expansion` et des
binaires Blood reconstruits. **Les chiffres du scénario de substitution
préparatoire plus loin dans cette notice ne sont pas des données couplées et ne
sont pas repris ici.**

#### Commande de mesure

Depuis la racine du dépôt :

```sh
make -C plane plane
make -C thermal thermal
python3 -I plane/validation/thermoelastic/measure.py \
  --json plane/validation/thermoelastic/results.new.json
```

Le script échoue avec un code non nul si un seuil, un ordre ou un accord
PCG/LDLᵀ est violé. Les empreintes `solver_sources_sha256`,
`plane_sources_sha256`, `thermal_sources_sha256`, `plane_binary_sha256` et
`thermal_binary_sha256` sont enregistrées dans `environment` ; aucune
comparaison n'est faite avec les résultats historiques de phase 1, qui restent
inchangés.

#### Données de la mesure couplée

Plaque rectangulaire `L = 0,4 m`, `H = 0,2 m`, épaisseur `t = 0,01 m` ; matériau
isotrope `E = 210 GPa`, `nu = 0,3`, `alpha = 12e-6 K^-1`, conductivité
`k = 50 W/(m K)`. Quatre maillages structurés emboîtés `ny = 4, 8, 16, 32`
avec `nx = 2 ny`, triangles rectangles coupés par une diagonale. Dilatation
uniforme : température imposée sur `xmin` à `350 K`, référence `300 K`, soit
`DeltaT = 50 K` (champs thermiques uniformes). Gradient homogène : température
linéaire `T = T_ref + gx x + gy y` imposée sur tout le bord avec
`gx = 20 K/m`, `gy = 30 K/m`.

Appuis explicites :

- **libre** : `ux = uy = 0` en `(0, 0)` et `uy = 0` en `(L, 0)`, soit trois
  composantes imposées ;
- **empêché uniaxial** : `ux = 0` sur `xmin` et `xmax`, `uy = 0` en `(0, 0)`,
  les autres degrés de liberté restent libres ;
- **empêché biaxial** : `ux = uy = 0` sur tout le bord, nœuds intérieurs
  libres ;
- **gradient** : `ux = uy = 0` en `(0, 0)` et
  `uy = -alpha gy L^2 / 2` en `(L, 0)`.

Pour la dilatation uniforme, les erreurs et bilans sont normalisés par
`u_ref = alpha |DeltaT| max(L, H)`,
`sigma_ref = E alpha |DeltaT| / (1 - nu)`,
`F_ref = sigma_ref t max(L, H)` et `M_ref = F_ref max(L, H)`. Pour le gradient
homogène, ils le sont par `u_ref = alpha ||grad T|| L^2`,
`sigma_ref = E alpha ||grad T|| H`, `F_ref = sigma_ref t L` et
`M_ref = F_ref L`. Les grandeurs normalisées sont sans dimension ; la norme L2
de la contrainte résiduelle du gradient garde son unité `Pa m`. Les valeurs
brutes en unités SI figurent aussi dans `results.json`.

Dilatation uniforme, maxima sur les quatre niveaux et les trois cas (`cg` et
`ldlt`) :

| Grandeur | Maximum |
| --- | ---: |
| erreur de déplacement normalisée, PCG | 1,204e-11 |
| erreur de contrainte normalisée, PCG | 9,386e-11 |
| erreur de réaction nodale normalisée, PCG | 6,169e-12 |
| erreur de réaction par face normalisée, PCG | 6,835e-12 |
| bilan des résultantes de réaction normalisé | 1,162e-16 |
| bilan des moments de réaction normalisé | 7,111e-17 |
| bilan annoncé par le solveur, force / moment | 1,276e-11 / 2,968e-12 |
| erreur de déplacement normalisée, LDLᵀ | 8,999e-13 |
| erreur de contrainte normalisée, LDLᵀ | 5,199e-12 |
| erreur de réaction normalisée, LDLᵀ | 5,581e-14 |
| écart maximal PCG/LDLᵀ (u / sigma / R) | 1,210e-11 / 8,995e-11 / 6,169e-12 |

La valeur 6,835e-12 est une erreur normalisée de réaction par face, pas la
réaction elle-même : dans le cas biaxial, la réaction normale intégrée par face
atteint 7,20e5 N (720 kN), soit `F_ref`. Les champs uniformes sont linéaires et
représentés exactement par les T3 : les erreurs sont des arrondis de résolution,
sans ordre de convergence à interpréter. Le champ thermique uniforme est exact
(`temperature_error_K = 0`, `energy_imbalance_W = 0`) et son bilan est contrôlé
en valeur absolue sous `1e-9 W`. Le cas libre vérifie `sigma = 0` et des réactions
nulles ; l'empêché uniaxial vérifie `sigma_xx = -E alpha DeltaT`,
`sigma_yy = sigma_xy = 0` et l'expansion latérale `(1 + nu) alpha DeltaT y` ;
l'empêché biaxial vérifie la compression égale dans les deux directions et les
réactions normales intégrées par face.

Gradient thermique homogène, PCG, quatre niveaux :

| ny | DDL libres | erreur L² relative de u | ordre u | `\|\|sigma_h\|\|_L2` (Pa·m) | ordre sigma | bilan force | bilan moment |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 87 | 8,210586e-2 |  | 4,696482e5 |  | 8,469e-19 | 7,952e-20 |
| 8 | 303 | 2,618180e-2 | 1,649 | 2,443984e5 | 0,942 | 2,615e-18 | 9,714e-19 |
| 16 | 1119 | 7,745849e-3 | 1,757 | 1,237826e5 | 0,981 | 5,376e-19 | 7,536e-19 |
| 32 | 4287 | 2,223644e-3 | 1,800 | 6,213163e4 | 0,994 | 1,600e-19 | 4,978e-20 |

Au niveau 32, l'écart normalisé entre la contrainte du solveur et le
post-traitement thermique indépendant vaut 5,03e-11, l'erreur maximale du champ
thermique linéaire 2,61e-10 K, le bilan thermique 2,28e-14 W et l'accord
PCG/LDLᵀ reste sous les seuils de `results.json`. Le bilan thermique du gradient
est vérifié en valeur absolue sous le même seuil absolu de `1e-9 W` que le cas
uniforme : ce seuil reste très inférieur aux flux thermiques échangés aux
appuis (plusieurs dizaines de watts) et plus de quatre ordres au-dessus du
maximum mesuré. Les cas uniformes sont exacts aux arrondis près ; seul le
gradient quadratique mesure une convergence, sur
quatre maillages structurés seulement. Les ordres observés tendent vers deux en
déplacement et un pour la norme de contrainte résiduelle, sans preuve de
majoration d'erreur. Les valeurs affichées du gradient coïncident avec celles
du tableau de substitution à la précision d'affichage parce que le mutateur
résout le même problème discret ; elles sont relues de `results.json`, produit
par `measure.py` via `thermal_expansion`, et non recopiées.

Conversion d'unités, cas empêché uniaxial, quatre niveaux : écart maximal par
rapport au calcul en kelvin de 1,93e-12 en déplacement normalisé, 2,56e-11 en
contrainte normalisée, 3,16e-12 en réaction normalisée et 0 K sur la
température convertie.

Limites de cette notice : maillage rectangulaire structuré, matériau unique,
`alpha` scalaire, contrainte plane T3, conduction stationnaire, couplage
unidirectionnel. Aucune mesure 3D, multi-matériaux, transitoire, million de DDL
ni Mac n'est revendiquée ici. Les seuils de résidu et de bilan contrôlent la
résolution et l'équilibre, pas la discrétisation.

## Contrat du mutateur

```python
plane.thermal_expansion(result, *, alpha, reference, unit="K")
```

- `result` est directement le `ThermalResult` rendu par `ThermalModel.solve()`,
  sur le même maillage que `plane` (mêmes coordonnées et mêmes cellules, dans
  le même ordre).
- `alpha` est un scalaire en `K^-1`.
- `reference` est un scalaire dans l'unité explicite `unit` (`"K"` ou
  `"degC"`, défaut `"K"`). Le champ `result.temperature`, dont l'unité est
  `result.temperature_unit`, est converti automatiquement vers l'unité de la
  référence (ou tout en kelvin) avant de former `DeltaT = T - reference`.
- La dilatation thermique est plane : `eps_th = alpha * DeltaT * I`.
  La contrainte suit `sigma = D (eps - eps_th)`, avec `D` la matrice de
  contrainte plane isotrope.
- Le mutateur n'ajoute ni appui ni condition cachée. Les appuis restent
  explicites ; `solve()` et `solve(direct=True)` doivent donner le même résultat.

Les tests couvrent les rejets `unit` invalide, `alpha` ou `reference` non fini,
en laissant le modèle inchangé (`to_text()` identique), ainsi que le maillage
thermique incompatible et l'absence d'appui caché.

## Modèle et chargement équivalent

Pour un triangle T3 de surface `A`, d'épaisseur `t` et de fonctions de forme
`N_i`, la déformation thermique varie linéairement avec le champ
`T = sum N_i T_i`. Comme B est constante sur le triangle, le chargement intégré
dépend seulement de la moyenne des trois températures nodales :

```text
f_th = integral_A B^T D eps_th t dA
     = A t [E alpha / (1 - nu)] DeltaT_moyen B^T [1, 1, 0]^T
```

Le chargement nodal thermique est donc auto-équilibré pour une dilatation
compatible. La contrainte thermique élémentaire est évaluée avec
`DeltaT_moyen` au centroïde.

## Solutions analytiques

Convention : `sigma = (sxx, syy, sxy)`, `DeltaT = T - reference` en kelvin,
`sigma_zz = 0`.

### Dilatation libre

Appuis minimaux : `ux = uy = 0` en `(0, 0)` et `uy = 0` en `(L, 0)`, ce qui
retire seulement les trois mouvements rigides. Pour `DeltaT` uniforme :

```text
u = (alpha DeltaT x, alpha DeltaT y),    sigma = 0,    R = 0
```

### Dilatation empêchée uniaxiale

`ux = 0` sur `xmin` et `xmax`, `uy = 0` au nœud `(0, 0)`. Les DDL intérieurs et
les translations `y` des bords libres restent libres :

```text
u = (0, (1 + nu) alpha DeltaT y)
sxx = -E alpha DeltaT,    syy = sxy = 0
```

Les réactions intégrées par face suivent `sigma_nn * longueur * t` : les faces
`xmin` et `xmax` portent la compression, les faces `ymin` et `ymax` ont une
réaction nulle.

### Dilatation empêchée biaxiale

Tout le bord est bloqué (`ux = uy = 0`), les nœuds intérieurs restent des DDL
libres :

```text
u = 0
sxx = syy = -E alpha DeltaT / (1 - nu),    sxy = 0
```

Chaque face porte une réaction normale intégrée de magnitude
`|sxx| * longueur * t`. Les coins cumulent les contributions des deux faces
adjacentes ; `oracles.expected_boundary_nodal_reactions` les reconstruit
exactement à partir des facettes orientées.

### Gradient linéaire homogène non uniforme

```text
T(x, y) = T_ref + gx x + gy y
u_x = alpha (0.5 gx x^2 + gy x y - 0.5 gx y^2)
u_y = alpha (gx x y + 0.5 gy y^2 - 0.5 gy x^2)
sigma = 0
```

Le champ thermique linéaire est prescrit sur tout le bord du maillage
thermique ; le solveur le reproduit à mieux que `1e-7 K`. Les appuis sont
`u = (0, 0)` en `(0, 0)` et `u_y = -0.5 alpha gy L^2` en `(L, 0)` (valeurs
exactes, réactions idéalement nulles). Comme `u` est quadratique, les T3 ne le
représentent pas exactement : c'est le cas de convergence mesuré par
`measure.py`.

## Oracles et scénario de substitution

`oracles.py` (bibliothèque standard seule) fournit :

- conversion `K`/`degC` et calcul de `DeltaT` dans l'unité demandée ;
- matrice de contrainte plane, chargement nodal thermique, post-traitement des
  contraintes avec déformation thermique ;
- solutions analytiques libres, uniaxiales, biaxiales et gradient linéaire ;
- réactions nodales attendues sur le bord, réactions normales intégrées par
  face, bilan des forces et des moments ;
- normes L2 de déplacement et de contrainte (quadrature de Dunavant à 6 points,
  exacte au degré 4) ;
- référence multicouche préparatoire ci-dessous.

Le scénario de substitution a servi à valider les oracles **avant** le mutateur,
avec le moteur `plane` inchangé :

1. `DeltaT` uniforme : on retire à chaque appui la dilatation libre
   `u_th = alpha DeltaT (x, y)` des valeurs prescrites. Le modèle mécanique
   résout `u_mech = u - u_th`. On récupère `u = u_mech + u_th` ; sa contrainte
   et ses réactions sont déjà exactement les grandeurs thermoélastiques.
   Vérifié en PCG et en LDLᵀ pour libre, uniaxial et biaxial.
2. Gradient linéaire : on ajoute au modèle `plane` les forces nodales
   thermiques explicites `f_th` calculées par l'oracle. On obtient le même
   déplacement approché que le futur mutateur ; ce scénario ne sert plus qu'à
   contrôler les oracles.
3. Le test d'acceptation compare désormais le modèle muté au modèle de
   substitution indépendant (déplacements, contraintes, réactions).

### Mesures de substitution préparatoires (non couplées)

Ces valeurs, conservées pour mémoire de la préparation, proviennent du
chargement nodal équivalent explicite **sans** `thermal_expansion`. Elles ne
doivent pas être reprises comme données couplées ; la mesure couplée est dans
`results.json` et dans la section « Notice provisoire du couplage T3 ».

Maillage `nx = 2 ny`, mêmes paramètres que la mesure couplée :

| ny | DDL | erreur L2 relative de u | ordre u | `\|\|sigma_h\|\|_L2` (Pa m) | ordre contrainte |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 90 | 8,210586e-2 |  | 4,696482e5 |  |
| 8 | 306 | 2,618180e-2 | 1,649 | 2,443984e5 | 0,942 |
| 16 | 1122 | 7,745849e-3 | 1,757 | 1,237826e5 | 0,981 |
| 32 | 4290 | 2,223644e-3 | 1,800 | 6,213163e4 | 0,994 |

## Référence multicouche préparée pour un lot ultérieur

Aucune API multi-matériaux n'est inventée ici. `oracles.py` contient seulement
une référence mathématique pure pour des couches horizontales
`i = 1..N` d'épaisseurs `h_i`, conductivités `k_i`, modules `E_i`, coefficients
de Poisson `nu_i` et dilatations `alpha_i`, de `y = 0` à `y = H` :

- conduction stationnaire 1D : flux constant
  `q_y = (T_bas - T_haut) / sum(h_i / k_i)`, température linéaire par couche,
  continue aux interfaces ;
- contrainte plane avec `syy = sxy = 0` :
  `sxx_i(y) = E_i [(A + B y) - alpha_i (T_i(y) - T_ref)]` ;
- conditions de résultante et de moment nuls sur les extrémités,
  `integral sxx dy = 0` et `integral y sxx dy = 0`, qui déterminent `A` et `B`
  par un système 2x2 ;
- déplacement compatible
  `u_x = (A + B y) x`,
  `u_y = -B x^2 / 2 + integral eps_yy dy`, avec
  `eps_yy = -nu_i sxx_i / E_i + alpha_i (T_i - T_ref)`, continu aux interfaces.

Cette solution exacte correspond à des tractions d'extrémité auto-équilibrées
`t_x = +/- sxx(y)` sur `x = 0` et `x = L`, avec faces `y = 0` et `y = H` sans
contrainte. Elle servira de référence au lot multi-matériaux une fois l'entrée
de matériaux par couche disponible ; le test actuel vérifie seulement les
identités de continuité, de flux et d'équilibre global.

## Commandes et portée

Depuis la racine du dépôt, après compilation des binaires :

```sh
make -C plane plane
make -C thermal thermal

# Suite complète : tous les tests passent désormais avec le mutateur.
python3 -m unittest discover -s plane/validation/thermoelastic -v

# Exemple de bout en bout.
PYTHONPATH=python python3 python/examples/thermoelastic.py out.vtu

# Mesure couplée reproductible (binaires reconstruits à l'étape précédente).
python3 -I plane/validation/thermoelastic/measure.py \
  --json plane/validation/thermoelastic/results.new.json
```

Limites : maillage rectangulaire structuré, matériau unique, alpha scalaire,
contrainte plane uniquement, champ thermique stationnaire linéaire pour
l'étude de convergence, couplage unidirectionnel. Aucune mesure Cast3M, aucun
test 3D, aucune API multi-matériaux.
