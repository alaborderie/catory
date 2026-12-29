# Phase 5 — précision : variante PCG à déplacement apparié (six vecteurs)

Lot isolé dans `perf/phase5/precision/` uniquement. Le témoin standard à
cinq vecteurs est le binaire `perf/phase5/scale/build/scale` figé par SHA-256
`fde77637556c36ec011e98a9d22ed53f538682d3d6d628046700a4b39b24d561`
(source générée `97309d882195c1c0ab6ec1113ef1b3bd65dda3caf16ff83a5bcba7dde0562e84`) ;
il n'est ni modifié ni reconstruit par le harnais `precision` (seule la
vérification sur archive vierge le reconstruit, avec le même SHA, voir
« Ordre de build »). Le cœur `pcg/src/main.blood`
est vérifié par SHA-256
`5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025`
avant génération du prototype. Le prototype reconstruit est figé par SHA-256
`427800f93dc0d50b96ab7b282bc0be8e1d1848c6ffaa64a522a800c08c448bcd`
(source générée
`a5856dea7a11eada2f9e71e182345cebf14a5ade82b6a25787a7814971ba719c`).
Le palier `ny=768` (`2 363 906` DDL) garde le témoin `scale` inchangé ; ces
empreintes sont distinctes du lot 512 historique conservé dans
`results/ny512-compare.json` (voir les sections dédiées). L'essai unique
`ny=768` est consigné dans `results/ny768-compare.json` (commit `79e57f0`,
archive intégrale `056a7a3`).

## Hypothèse et variante

Le témoin standard accumule `x += alpha * p` directement en `f64`. Le
prototype conserve un déplacement apparié `x_hi + x_lo` avec six vecteurs de
longueur `dofs` (`x_hi`, `x_lo`, `r`, `p`, `Ap`, diagonale inverse de Jacobi),
sans vecteur supplémentaire : `pair_accumulate` ajoute `alpha * p` par deux
`TwoSum` de Knuth et une renormalisation, `r -= alpha * Ap` et toute la
récurrence PCG restant inchangés (mêmes charges, appuis, matrice T3, seuils
`PCG_TARGET=5e-11` et `PCG_ACCEPT=1e-10`, reprises et garde de stagnation).
La récurrence `r, p, alpha, beta` ne dépend pas de `x` ; seule l'accumulation
de `x` et le résidu vrai recalculé changent.

La paire est une **approximation compensée**, pas une expansion exacte de
`x` : `alpha * p` est déjà arrondi en `f64` par l'appelant, la renormalisation
finale jette ses termes bas d'ordre inférieur, et `TwoSum` n'est exact qu'en
l'absence de débordement ou de sous-flux. L'hypothèse testée reste que cette
compensation réduit l'accumulation d'arrondis de `x += alpha*p`.

Le résidu vrai apparié est assemblé élément par élément par différences T3
relatives au premier nœud, en double-double (`TwoSum` + `fma` pour le produit),
**sans arrondir la paire au préalable**. Le résidu vrai du déplacement ramené
en `f64` (`fl(x_hi + x_lo)`) est calculé séparément par la même méthode
compensée que le témoin, et la norme réelle du vecteur différence des deux
résidus est calculée directement (`||r_pair - r_rounded|| / ||b||`), pas
seulement l'indicateur `sqrt(|rounded² - paired²|)`. Les observables
(travail, énergie, réactions, bilan, points témoins) portent sur le
déplacement `f64` arrondi ; aucun écart d'arrondi n'est masqué.

## Oracle indépendant et sensibilité

Pour `ny=8` et `ny=16`, le mode `export` ajoute au plus `O(dofs)` lignes
bornées `pair node id ux_hi ux_lo uy_hi uy_lo` (petites tailles uniquement,
refus au-delà de `ny=16`). `bench_precision.decimal_oracle` recalcule dans
`Decimal` à 60 chiffres le résidu T3 de la paire, celui du déplacement arrondi
et la norme réelle de leur différence, sans utiliser les sommes `f64` du
binaire. Les trois valeurs sont comparées aux sorties du prototype avec une
tolérance **absolue de `2e-16`** (`ORACLE_ABS_TOLERANCE`), et non `1e-12` ni
`5e-16`. Cette borne serrée est justifiée uniquement pour les petits cas
exportés figés `ny=8/16` : les sorties sont déterministes et l'oracle Decimal
indépendant est exact à 60 chiffres. L'écart maximal observé vaut
`1,5547e-16` (ny=8, différence des résidus), soit une **faible marge de
`4,4529e-17`** sous la borne ; les autres écarts sont `6,878e-17` (ny=8,
arrondi) et `8,605e-17` (ny=16, différence). Les deltas exacts,
`max_absolute_delta` et `tolerance_margin` sont conservés dans
`oracle_decimal60` des rapports `*-compare-replay-2e16.json`.

Tests négatifs **sans condition** sur les données réelles `ny=8` et `ny=16`,
sans auto-test synthétique amplifié : la permutation réelle des résidus
apparié et arrondi est rejetée aux deux tailles (séparations réelles
`9,2619e-16` à ny=8 et `2,8752e-16` à ny=16, toutes deux supérieures à
`2e-16`), et la différence remise à zéro est rejetée aux deux tailles
(différences réelles `1,148453e-14` et `3,655278e-14`, très au-dessus de
`2e-16`). Un décalage de `5e-13` reste rejeté. Les anciens rapports
`*-compare-replay.json` (tolérance `5e-16`, contrôle conditionnel) sont
conservés intacts ; les rapports corrigés sont `*-compare-replay-2e16.json`.

## Témoins analytiques : erreurs réelles et statut séparé

Les cinq points témoins (`left_mid`, `right_mid`, `left_bottom`, `right_top`,
`center`) sont comparés à la solution analytique de flexion, pour le témoin
**et** pour le prototype. L'écart relatif maximal est calculé et exposé dans
`validation_last.witness_analytic` et dans `witness_analytic` au niveau du
rapport ; il n'est plus `null`. Chaque bloc porte explicitement les champs
`finite`, `required_for_acceptance`, `tolerance_enforced` et `criterion`.
Pour les petites tailles (`ny<=256`), le seuil `5e-3` reste un critère
**informatif séparé** de la validité du solveur : il mesure la convergence
discrète du maillage T3 (coin et bord), pas un échec du PCG. Seuls `ny=256`
et `ny=512` passent `5e-3` dans les mesures historiques ; `ny=8`, `ny=16` et
`ny=128` sont au-dessus et portent le statut
`above_tolerance_discrete_convergence`, sans faire échouer le rapport global.
À `ny>=512` (donc `ny=512` et `ny=768`), en revanche,
l'écart analytique relatif doit être **fini et `<= 5e-3` pour le témoin et
pour le prototype** : le contrôle `witness_analytic_within_tolerance` est
alors ajouté aux validations des deux variantes, avec
`required_for_acceptance=true`, `tolerance_enforced=true`,
`criterion=required_acceptance_finite_relative_gap` (`WITNESS_ANALYTIC_REQUIRED_NY=512`
et seuil `5e-3` inchangés, identiques pour `ny=768`). Un écart simulé de
`5,129e-3` à `ny=512` ou `ny=768` fait donc échouer le rapport
(`passed=false`) et la commande renvoie le code `1` ; la frontière inclusive
`5e-3` est testée, ainsi que le rejet des valeurs non finies. Un écart calculé
infini ou non fini à partir d'une entrée finie extrême est enregistré `null`
(jamais `Infinity`) avec `finite=false` et `status=non_finite_gap` : il échoue
l'acceptation à `ny>=512` mais le témoin reste conservé dans le rapport JSON
(tests d'injection sur `ux=1e308`).

| ny | écart analytique témoin | écart analytique prototype | seuil informatif `5e-3` |
| ---: | ---: | ---: | --- |
| 8 | `4,18908e-1` | `4,18908e-1` | au-dessus (convergence discrète) |
| 16 | `1,60271e-1` | `1,60271e-1` | au-dessus (convergence discrète) |
| 128 | `5,12893e-3` | `5,12893e-3` | au-dessus (convergence discrète) |
| 256 | `1,50061e-3` | `1,50061e-3` | dans le seuil (`within_tolerance`) |
| 512 | `4,2973920e-4` | `4,2973920e-4` | dans le seuil (`within_tolerance`, requis) |
| 768 | `2,0518130e-4` | `2,0518130e-4` | dans le seuil (`within_tolerance`, requis) |

## Provenance, refus des artefacts périmés et compilation vérifiable

`verify_artifacts` et `provenance` refusent tout binaire prototype ou témoin
périmé et toute source générée absente, altérée ou non reproductible :

- cœur `pcg/src/main.blood` au SHA-256 épinglé ;
- source générée du prototype présente, au SHA-256 épinglé, et identique octet
  pour octet à `gen_precision.generate()` ; binaire prototype au SHA-256
  épinglé ;
- source générée du témoin présente, au SHA-256 épinglé, et identique à
  `gen_scale.generate()` ; binaire témoin au SHA-256 figé.

Les empreintes sont d'abord figées dans la provenance, puis **recontrôlées
sous le verrou exclusif `/tmp/catory-heavy.lock` immédiatement avant chaque
calcul lourd** : pour le témoin `scale` comme pour le prototype, la
vérification des sources générées, des binaires et des SHA épinglés précède le
préflight mémoire et le lancement du processus enfant, sans fenêtre entre le
contrôle et la charge. Les tests négatifs couvrent source générée périmée,
binaire prototype périmé, source générée témoin absente ou périmée, et binaire
témoin périmé, tous refusés avant exécution. Chaque rapport fige les SHA
observés et attendus, ainsi que les marqueurs de régénération et de
correspondance. La liste des empreintes acceptées n'est jamais élargie et
aucun contrôle n'est désactivé.

La provenance ne renseigne `git_head` que si `REPOSITORY` est la **racine
réelle** du worktree git (`git rev-parse --show-toplevel` résolue égale à cette
racine) ; une archive extraite dans un dépôt parent reçoit `git_head=null` au
lieu d'hériter du HEAD externe. Un test crée un dépôt parent, une archive
imbriquée et un répertoire hors dépôt pour vérifier ces trois cas.

### Ordre de build et reproductibilité

La procédure de référence part d'une **archive vierge** de la révision de ce
lot. Le témoin `perf/phase5/scale/build/scale` est un binaire figé, non versionné
et jamais reconstruit ni modifié par le harnais `precision` : depuis une archive
vierge, la vérification doit donc d'abord reconstruire le témoin `scale`
**conformément au README `scale`** (PCG préalable,
puis `make -C perf/phase5/scale clean scale` avant tout `check`, et `check`
dans des appels séparés), avant de construire `precision` avec
`make -C perf/phase5/precision clean precision` **avant tout `check`**, puis de
lancer `make -C perf/phase5/precision check` dans un appel séparé. Le lot 512 avait vérifié son ordre en reproduisant la source
`2a9da503…` et le binaire `aeaacb9b…`. La préparation `ny=768` a refait cette
vérification dans une **archive intégrale temporaire sous `perf/phase5/`**
(supprimée après contrôle) : PCG puis `scale` construit avant tout `check`,
`clean precision` puis build avant `check` dans des appels séparés, chaque
build/check sous un seul `flock /tmp/catory-heavy.lock` avec préflight de build
sous ce verrou ; la reconstruction reproduit la nouvelle source `a5856dea…`
et le nouveau binaire `427800f9…`, distincts du lot 512, tandis que le témoin
`scale` reconstruit dans cette archive de vérification reste
`97309d88…`/`fde77637…` (reconstruction manuelle de contrôle uniquement,
jamais effectuée par le harnais). Le diagnostic indépendant sur le témoin
`scale` a montré que l'ancien enchaînement `check` avant build peut produire un
binaire différent (`fde77637…` contre `d737dabe…`, mécanisme interne non
établi). `clean` supprime `build/` et donc les `.blood` locaux sous
`build/gen` ; l'effet de caches `.blood` préexistants n'a pas été testé et le
cache utilisateur n'est ni isolé ni supprimé. Pour `precision`, l'ordre build
puis `check` est donc imposé dans les commandes ci-dessous, et le témoin
`scale` est construit avant le `check` de `precision`. Toute divergence de SHA
hors de ce protocole est refusée, conservée comme preuve et documentée comme
limite, sans relâchement de l'empreinte.

## Préflight, verrou, garde, budget et rapport partiel

`precision_preflight.py` reprend le préflight strict : `MemAvailable` hôte et
**tous** les ancêtres cgroup v2 (`memory.high - memory.current`,
`memory.max - memory.current`, interface partielle refusée, racine sans
interface tolérée seulement si les trois fichiers sont absents), swap exclu,
seulement enregistré et jamais compté. Budget strict de **6 vecteurs** `f64` :
estimation `32 Mio + 6 × 8 × dofs`, exigence `2 × estimation + 1 Gio`, garde
dure `max(256 Mio, 4 × octets_vecteurs + 256 Mio)`. Le plafond est
`ny <= 768` (`MAX_NY=768`, `MAX_DOFS=2363906`, `COMPUTE_MAX_NY=768`,
`COMPUTE_MAX_DOFS=2 363 906`) ; tout `ny > 768` ou `dofs > 2 363 906` est
refusé. À `ny=512` (palier historique) : `1 051 650` DDL dont `1 051 647`
libres, `50 479 200` octets de vecteurs et `1 241 809 088` octets requis. À
`ny=768` : `2 363 906` DDL dont `2 363 903` libres (3 appuis), `1 181 953`
nœuds, `2 359 296` T3, `113 467 488` octets de vecteurs et `1 367 785 664`
octets requis, garde dure `RLIMIT_AS` `722 305 408` o et timeout `4255,832 s`.
Un seul essai `ny=512` (lot historique, archive intégrale `050a782`) et un
seul essai `ny=768` (archive intégrale `056a7a3`, commit de consignation
`79e57f0`) ont été exécutés, chacun avec une résolution par variante ;
aucune résolution du prototype `precision` au-delà de `ny=768`, ni aucun `10M`,
n'a été lancé (le témoin `scale`, hors de ce lot, a déjà résolu `ny=1024`), et
la porte de **PAUSE avant `10M`** reste requise. Les tests de borne vérifient le préflight de
`ny=768` et les refus (`ny=770`) sans lancer le solveur. L'export et l'oracle
`Decimal` restent bornés à `ny <= 16` (`ny=8/16` uniquement) ; `ny>=512`
(`ny=512`, `ny=768`) n'a pas d'oracle nodal complet.

Chaque build et chaque charge lourde prennent `flock /tmp/catory-heavy.lock`,
avec le préflight sous le même verrou et **sans double verrou** : les commandes
de build prennent le verrou autour de `make`, tandis que `bench_precision.py`
et les tests prennent eux-mêmes le verrou autour de chaque processus lourd et
ne doivent pas être enveloppés dans un `flock` externe. L'acquisition du verrou
est bloquante **sans échéance ni délai maximal** : l'attente d'un autre agent
peut durer arbitrairement longtemps ; seul le calcul enfant garde un délai
borné, `case_timeout(ny)` calé sur la référence `ny=256` (273,777 s à
`ny=256`, 139,336 s à `ny=128`, 1346,628 s à `ny=512`, 4255,832 s à
`ny=768`), avec garde
dure `RLIMIT_AS` et sorties compactes 10 lignes en mode `pair`, export borné à
`ny <= 16`.

Les sorties `--out` sont **réellement créées exclusivement** (`O_CREAT|O_EXCL`)
avant tout calcul lourd : un rapport existant n'est jamais écrasé, y compris
par deux processus concurrents (le second est refusé code 2 avant calcul). La
réservation exclusive est protégée des signaux `SIGINT`/`SIGTERM`/`SIGHUP` de
bout en bout, jusqu'à l'écriture finale, `fsync` et fermeture inclus : un
signal reçu pendant la réservation ou juste avant la garde de mesure supprime
la réservation vide (code `128 + signal`, sans fichier vide résiduel) ; un
signal reçu pendant l'écriture finale ou pendant le calcul du SHA final
conserve le résultat complet dans le rapport et renvoie `128 + signal` (`143`
pour SIGTERM). **Limite documentée** : un SIGTERM reçu pendant l'affichage
final, après le calcul du SHA et la fermeture de la sortie, n'est pas couvert
par cette garantie ; le gestionnaire relance alors `commit_report` sur une
sortie déjà fermée, ce qui échoue avec `report output is not open`, renvoie le
code `1` et laisse le JSON déjà écrit intact **sans** champ
`interrupted_signal` (ne pas relancer le calcul pour autant, l'essai restant
unique). En cas
d'échec avant acquisition du témoin, la réservation est supprimée ; une fois
le témoin acquis, tout échec ultérieur écrit un rapport partiel dans cette
réservation exclusive.

La validation complète du témoin (contrôles propres, bilans, énergie et, à
`ny>=512` (`ny=512`, `ny=768`), écart analytique fini `<= 5e-3`) est vérifiée **avant** tout appel
au prototype : si elle échoue, le prototype n'est pas lancé, aucun calcul
prototype n'a lieu, le rapport partiel explicite est conservé (`passed=false`,
témoin complet conservé, `prototype.completed=false`,
`failure_kind=witness_validation`, `not_run=true`, échec explicite dans
`failures`) et la commande renvoie le code d'échec `1`.

En cas de `PreflightError`, `OSError`, `SIGINT`/`SIGTERM`/`SIGHUP`, timeout,
stagnation, non-convergence ou autre échec d'exécution du prototype — y
compris un échec **entre les deux variantes** — le harnais préserve le témoin
dès son acquisition et écrit un rapport partiel : `partial=true`,
`passed=false`, témoin complet conservé (`sample`, `parsed_last`,
`passes_last`, validation et statut analytique), `prototype` indiquant
`completed=false` (ou son bloc complet si l'échec est postérieur),
`failure_kind` (`preflight`/`os_error`/`signal`/`timeout`/`stagnation`/
`not_converged`/`error`/`witness_validation`) et diagnostic borné,
`comparison=null`, `oracle_decimal60=null`. Pour un signal,
`interrupted_signal` est conservé au niveau du rapport et du prototype ; le
code de sortie reste `128 + signal` (par exemple `143` pour SIGTERM), le
groupe de processus enfant est tué et récolté avant libération du verrou, et
le verrou est libéré. Des tests couvrent l'injection (`PreflightError`,
`OSError`, signal), la contention réelle de création exclusive (fils et
processus), les deux limites de garde (SIGTERM juste avant/après, réservation
et écriture finale incluses ; la fenêtre d'affichage final après SHA n'est pas
testée et reste documentée comme limite), le refus du prototype après validation
témoin échouée, et un SIGTERM réel sur un processus enfant avec descendant,
code `143`, rapport partiel et verrou libéré.

## Commandes

Depuis une archive vierge, construire d'abord le témoin `scale` avec les
commandes et l'ordre du README `scale` (PCG préalable, `clean scale` avant
tout `check`, puis `check` dans un appel séparé), chaque build sous un seul
`flock /tmp/catory-heavy.lock` avec préflight strict sous ce verrou et sans
double verrou ; construire ensuite `precision` (`clean precision` avant tout
`check`), puis lancer `check` dans un appel séparé :

```sh
flock /tmp/catory-heavy.lock bash -c \
  'set -e; python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/scale\"); import scale_preflight as p; p.preflight_build()" && make -C perf/phase5/pcg pcg'
flock /tmp/catory-heavy.lock bash -c \
  'set -e; python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/scale\"); import scale_preflight as p; p.preflight_build()" && make -C perf/phase5/scale clean scale'
flock /tmp/catory-heavy.lock bash -c \
  'set -e; python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/scale\"); import scale_preflight as p; p.preflight_build()" && make -C perf/phase5/pcg check'
flock /tmp/catory-heavy.lock bash -c \
  'set -e; python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/scale\"); import scale_preflight as p; p.preflight_build()" && make -C perf/phase5/scale check'
flock /tmp/catory-heavy.lock bash -c 'set -e; python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/precision\"); import precision_preflight as p; p.preflight_build()" && make -C perf/phase5/precision clean precision'
flock /tmp/catory-heavy.lock bash -c 'set -e; python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/precision\"); import precision_preflight as p; p.preflight_build()" && make -C perf/phase5/precision check'
python3 -m unittest discover -s perf/phase5/precision -v
python3 -I perf/phase5/precision/bench_precision.py --ny 8   --out perf/phase5/precision/results/ny8-compare-rerun.json
python3 -I perf/phase5/precision/bench_precision.py --ny 16  --out perf/phase5/precision/results/ny16-compare-rerun.json
python3 -I perf/phase5/precision/bench_precision.py --ny 128 --out perf/phase5/precision/results/ny128-compare-rerun.json
python3 -I perf/phase5/precision/bench_precision.py --ny 256 --out perf/phase5/precision/results/ny256-compare-rerun.json
```

Les commandes de rejeu ci-dessus écrivent vers des **chemins neufs**
`*-compare-rerun.json` (non préexistants dans le dépôt) : `--out` refuse
d'écraser un rapport existant et réserve sa sortie exclusivement avant tout
calcul. Les rapports de preuve conservés des lots 512 et antérieurs sont les
`*-compare-replay-2e16.json` ; les anciens `*-compare.json` et
`*-compare-replay.json` restent intacts. Chaque taille lance exactement une
résolution séquentielle par variante, dans l'ordre témoin `scale` cinq
vecteurs puis prototype six vecteurs. Ces commandes de rejeu restent limitées
à `ny <= 256` ; l'essai unique `ny=512` et l'essai unique `ny=768` avec leurs
rapports sont décrits ci-dessous, avec **arrêt au premier échec** et **PAUSE
avant `10M`** conservée. Les critères historiques restent inchangés.

## Résultats mesurés (1 résolution séquentielle par variante et taille)

Ordre identique à chaque taille : témoin `scale` cinq vecteurs puis prototype
six vecteurs. Préflight strict hôte + tous ancêtres cgroup sous verrou avant
chaque charge ; swap exclu. Les temps sont des mesures uniques sur machine
partagée, non comparées causalement. Les rapports
`*-compare-replay-2e16.json` reproduisent exactement les nombres des
rapports historiques `*-compare.json` (3b5ed87) et `*-compare-replay.json`
(6e20ea2) : itérations, résidus, réactions, bilans, énergies, témoins et oracle
Decimal sont égaux numériquement (égalité vérifiée champ par champ). Un unique
essai `ny=512` a ensuite été exécuté depuis l'archive intégrale `050a782`, puis
un unique essai `ny=768` depuis l'archive intégrale `056a7a3` (voir les
sections dédiées) ; aucune résolution du harnais `precision` au-delà de
`ny=768` ni aucun `10M` n'a été lancé (le témoin `scale`, hors de ce lot, a déjà
résolu `ny=1024`).

| ny | témoin it. | témoin vrai | proto it. / passes | proto apparié | proto arrondi f64 | norme réelle diff. |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 8 | 173 | 3,707631e-11 | 173 / 1 accept | 3,706688e-11 | 3,706588e-11 | 1,164000e-14 |
| 16 | 369 | 4,689526e-11 | 369 / 1 accept | 4,689917e-11 | 4,689888e-11 | 3,663883e-14 |
| 128 | 3107 | 5,762825e-11 | 3107 / 1 accept | 4,910002e-11 | 4,910427e-11 | 7,561387e-13 |
| 256 | 6242 (2 passes) | 3,532308e-11 | 6240 / 1 accept | 4,987468e-11 | 4,992197e-11 | 2,143757e-12 |
| 512 | 12527 (2 passes) | 3,976261e-11 | 12523 / 1 accept | 5,014288e-11 | 5,049728e-11 | 6,034338e-12 |
| 768 | 19621 (2 passes) | 5,475648e-11 | 19616 / 1 accept | 5,094790e-11 | 5,214711e-11 | 1,107917e-11 |

Temps muraux / RSS (s / Mio) et marge minimale de préflight (`min(témoin,
prototype)` en octets), séparés entre mesures historiques et replays :

| ny | historique 3b5ed87 (témoin ; proto ; marge min) | replay 6e20ea2 (témoin ; proto ; marge min) | replay corrigé 2e16 (témoin ; proto ; marge min) |
| ---: | --- | --- | --- |
| 8 | 0,0 s / 2,0 ; 0,0 s / 2,0 ; 16 199 331 136 | 0,0 s / 1,9 ; 0,0 s / 1,9 ; 18 468 764 992 | 0,0 s / 1,9 ; 0,0 s / 1,9 ; 18 505 428 288 |
| 16 | 0,0 s / 2,0 ; 0,0 s / 2,0 ; 16 127 372 096 | 0,0 s / 2,0 ; 0,0 s / 1,9 ; 18 417 856 864 | 0,0 s / 2,0 ; 0,0 s / 1,9 ; 18 459 003 712 |
| 128 | 2,21 s / 4,5 ; 2,51 s / 4,9 ; 16 122 052 448 | 2,21 s / 4,3 ; 2,49 s / 4,9 ; 18 506 268 512 | 2,25 s / 4,5 ; 2,55 s / 5,0 ; 18 243 469 120 |
| 256 | 17,95 s / 11,9 ; 19,93 s / 13,9 ; 16 172 441 440 | 17,47 s / 11,9 ; 19,86 s / 13,9 ; 18 492 919 648 | 17,75 s / 11,9 ; 20,42 s / 13,9 ; 18 205 114 208 |

Essai unique `ny=512` (archive intégrale `050a782`, une résolution par
variante) : témoin `180,09 s` / `41,9 Mio` (42 948 Kio), prototype `197,75 s`
/ `49,9 Mio` (51 136 Kio) ; écart observé prototype − témoin `+17,66 s`
(`+9,806 %`) et `+8,0 Mio` (8 188 Kio), soit un temps moyen par itération
d'environ `14,37 ms` (témoin) et `15,79 ms` (prototype), sans attribution
causale sur machine partagée (charges avant `1,76/1,77/1,99`, après
`3,74/2,68/2,26`). Préflights
stricts sous verrou, swap exclu, tous ancêtres cgroup v2 contrôlés
(`memory.high` limitant) : témoin `16 499 232 768` o disponibles pour
`1 224 982 688` o requis (marge `15 274 250 080` o), prototype
`16 379 801 600` o disponibles pour `1 241 809 088` o requis (marge
`15 137 992 512` o), marge minimale `15 137 992 512` o. Gardes dures
`RLIMIT_AS` `436 699 456` o (témoin) et `470 352 256` o (prototype), timeout
`1346,628 s` chacun.

Essai unique `ny=768` (archive intégrale `056a7a3`, consigné au commit
`79e57f0`, une résolution par variante) : témoin `643,06 s` / `92,1 Mio`
(94 272 Kio), CPU `642,91 s` ; prototype `694,96 s` / `110,1 Mio`
(112 708 Kio), CPU `694,77 s` ; écart observé prototype − témoin `+51,90 s`
(`+8,071 %`) et `+18,0 Mio` (18 436 Kio, `+19,556 %`), sans attribution
causale sur machine partagée (charges avant `1,96/2,02/2,10`, après
`1,81/1,47/1,56`). Cet écart entre les deux temps de résolution **exclut** les
`10,059 s` d'attente du verrou avant le prototype (attente déjà écoulée avant
le lancement de la résolution ; le temps d'invocation total de `1348,279 s`
l'inclut en revanche) ; la trace `strace` du parent, supprimée après
conservation des empreintes, n'identifie pas le concurrent. Préflights stricts sous verrou, swap exclu, tous ancêtres
cgroup v2 contrôlés (`memory.high` de niveau 2 limitant) : témoin
`19 513 368 576` o disponibles pour `1 329 963 168` o requis (marge
`18 183 405 408` o), prototype `18 844 459 008` o disponibles pour
`1 367 785 664` o requis (marge `17 476 673 344` o), marge minimale
`17 476 673 344` o. Gardes dures `RLIMIT_AS` `646 660 416` o (témoin) et
`722 305 408` o (prototype), timeout `4255,832 s` chacun.

- **Oracle `Decimal` 60 chiffres sur exports ny=8/16 uniquement, tolérance
  `2e-16`** :
  ny8 paire `3,706687902e-11`, arrondi `3,706595283e-11`, différence réelle
  `1,148453e-14` ; ny16 paire `4,689918283e-11`, arrondi `4,689889531e-11`,
  différence réelle `3,655278e-14`. Écart maximal aux sorties du binaire
  `1,5547e-16` pour les trois quantités (ny=8, différence), marge
  `4,4529e-17` sous `2e-16` ; tous les contrôles oracle sont vrais et les
  permutations réelles ny=8/16 ainsi que la différence nulle sont rejetées
  sans condition. Les résidus apparié et arrondi restent ≤ `1e-10`.
- **ny=128** : le prototype conserve 3107 itérations (une seule passe) et
  abaisse le résidu vrai de `5,762825e-11` (témoin) à `4,910002e-11`
  (apparié), soit `8,528e-12` de moins ; l'arrondi f64 reste à
  `4,910427e-11` (perte visible `4,25e-15`, non masquée) et la norme réelle
  du vecteur différence vaut `7,561e-13`. L'indicateur
  `sqrt(|arrondi² − apparié²|)` vaut `6,463e-13`, soit un rapport
  réel/indicateur `1,170` : l'indicateur seul n'est pas la norme réelle.
- **ny=256** : le témoin fait une passe de 6240 itérations à résidu vrai
  `1,285586e-10` (`restart`) puis 2 itérations pour accepter à
  `3,532308e-11` (6242 itérations). Le prototype accepte en une seule passe
  de 6240 itérations avec `4,987468e-11` apparié ; le résidu arrondi f64 vaut
  `4,992197e-11` (perte visible `4,73e-14`) et la norme réelle de différence
  des résidus `2,143757e-12`. L'hypothèse d'arrondi cumulatif de `x += alpha*p`
  est donc soutenue sur le résidu de la même récurrence (la passe 1 du témoin
  est ramenée de `1,285586e-10` à `4,99e-11`), mais le témoin après reprise
  avec 2 itérations supplémentaires atteint un résidu final plus bas
  (`3,532308e-11`) ; aucun gain de temps n'est revendiqué (replay corrigé :
  20,42 s contre 17,75 s ; historique : 19,93 s contre 17,95 s), sans
  attribution causale de cet écart au résidu apparié.
- **ny=512** : `1 051 650` DDL dont **`1 051 647` libres** (3 appuis),
  `525 825` nœuds et `1 048 576` T3. Les résidus vrais sont mesurés à une
  précision `f64` comparable entre variantes. Témoin : première passe de
  `12 523` itérations (`restart`) à résidu vrai `4,6291790774841803e-10`,
  puis reprise de **4 itérations** (`accept`) pour `12 527` itérations et un
  résidu vrai final `3,976260914990405e-11`. Prototype six vecteurs : une
  seule passe de `12 523` itérations (`accept`), résidu apparié
  `5,014288121505669e-11` et résidu arrondi f64 séparé
  `5,049728226790634e-11`, tous deux `<= 1e-10` ; la norme réelle du vecteur
  différence des résidus vaut `6,034338390692298e-12` (indicateur
  `sqrt(|arrondi² − apparié²|)` `5,972183846577678e-12`, rapport
  réel/indicateur `1,010407`). Écarts analytiques finis et `<= 5e-3`
  (requis) : témoin `4,297391996813431e-4`, prototype
  `4,297391996904504e-4`. Bilans, énergie et réactions cohérents : écarts
  d'énergie de déformation `7,932319288798644e-14`, de travail externe
  `3,5811825238134986e-16`, écart de bilan maximal réduit entre variantes
  `1,3171757018426434e-15` (`comparison.balance_gaps` : `fx`
  `3,14457793e-10` N, `fy` `1,63598246e-10` N, `mz` `2,19529284e-10` N·m),
  réactions `<= 4,9760484621685916e-15` de la traction. Bilans réels
  (`parsed_last.balance`) : témoin `fx` `-5,8044975048687775e-08` N, `fy`
  `5,792787804992372e-08` N, `mz` `8,214789204430417e-08` N·m ; prototype
  `fx` `-5,7730517255549785e-08` N, `fy` `5,809147629598499e-08` N, `mz`
  `8,236742132794461e-08` N·m ; `passed=true`, `partial=false`,
  `failures=[]`. Oracle
  `Decimal` absent (`null`) car `ny=512` dépasse l'export borné `ny<=16`.
  **Aucune conclusion de gain de temps, de précision ou de coût n'est tirée
  de cet essai unique, et aucune extrapolation à `ny>512` ou `10M` n'est
  faite.**
- **ny=768 (mesure `79e57f0`, archive intégrale `056a7a3`)** : `2 363 906`
  DDL dont **`2 363 903` libres** (3 appuis), `1 181 953` nœuds et
  `2 359 296` T3. Résidus vrais mesurés à une précision `f64` comparable
  entre variantes. Témoin : première passe de `19 616` itérations
  (`restart`) à résidu vrai `1,0821704631270682e-09`, puis reprise de
  **5 itérations** (`accept`) pour `19 621` itérations et un résidu vrai
  final `5,47564836458336e-11`. Prototype six vecteurs : une seule passe de
  `19 616` itérations (`accept`), résidu apparié
  `5,094790173580137e-11` et résidu arrondi f64 séparé
  `5,2147112035367964e-11`, tous deux `<= 1e-10` ; la norme réelle du vecteur
  différence des résidus vaut `1,1079174008567496e-11` (indicateur
  `sqrt(|arrondi² − apparié²|)` `1,1119019846566784e-11`, rapport
  réel/indicateur `0,9964164253190364` ; `paired/rounded`
  `0,9770033228541353`). Écarts analytiques finis et `<= 5e-3` (requis) :
  témoin `2,0518130408277898e-4`, prototype `2,0518130409226574e-4`.
  Énergie/travail : témoin `158,729230275479 J` / `317,45846043295006 J`
  (`energy/exact` `0,9999941507355178`), prototype `158,72923027547776 J` /
  `317,45846043294983 J` (`energy/exact` `0,9999941507355099`) ; écarts
  relatifs `7,878543937795218e-15` (énergie) et `7,162312673385352e-16`
  (travail). Bilans réels (`parsed_last.balance`) distincts : témoin `fx`
  `-8,702363629708998e-08` N, `fy` `8,702368164970053e-08` N, `mz`
  `1,2347140909696463e-07` N·m ; prototype `fx` `-8,71378915690002e-08` N,
  `fy` `8,732715484072173e-08` N, `mz` `1,2392126791382907e-07` N·m. Écarts
  entre variantes : `fx` `1,1425527191022411e-10` N, `fy`
  `3,034731910211974e-10` N, `mz` `4,4985881686443463e-10` N·m, bilan
  maximal réduit `2,699152901186608e-15` ; réactions : écart maximal
  `1,376828928645324e-09` N, normalisé `5,507315714581296e-15` ; points
  témoins : écart relatif maximal `9,488715916353953e-15`. Tous les contrôles
  sont vrais, `passed=true`, `partial=false`, `failures=[]`. Oracle `Decimal`
  absent (`null`, export borné `ny<=16`). **Aucune conclusion causale sur les
  temps ou le coût, ni extrapolation à `ny>768` ou `10M`.**
- **Contrôles** : les **37 tests** de `test_precision.py` sont propres
  (`OK`), dont les tests d'injection `ny=512`/`ny=768` analytique, refus
  `ny=770`, verrou d'empreintes, réservation/signaux et contention sans
  solveur ; états, bilans, énergie, réactions et oracle à `2e-16` validés
  pour `ny=8/16` (oracle nodal complet limité à ces deux tailles) ; erreurs
  analytiques exposées séparément (`ny=256`, `ny=512` et `ny=768` dans
  `5e-3`) ; builds `check`/`lint` : `ok: 0 lint findings`. Préflight replay corrigé ny256 :
  témoin `19 367 059 456` disponibles pour `1 161 945 248` requis (marge
  `18 205 114 208`), prototype `19 677 413 376` disponibles pour
  `1 166 164 160` requis (marge `18 511 249 216`) ; vecteurs six =
  `12 656 736` octets. Tests de panne (timeout, stagnation, préflight, OSError,
  signal), de contention exclusive et de refus d'artefacts périmés réussis.

## Essai `ny=512` exécuté, archive intégrale et PAUSE avant `10M`

L'essai `ny=512` a été exécuté **une seule fois** depuis une archive vierge
**intégrale** (sans filtre de chemins) du commit
`050a782d6d42faeb1bce36af7ad9e6fc1aaf77f2`, incluant
`plane/validation/bending.py` (SHA-256
`7b0763ade4366115f7545fadeaaf7832c241a024db25d974a136c10eadec8bc0`) et non
seulement `perf/phase5/`. L'incident de préparation antérieur (archive
partielle limitée à `perf/phase5/`, donc sans `plane/validation/bending.py`)
a échoué à l'import (`ModuleNotFoundError: No module named 'bending'`) avant
toute réservation, tout préflight de résolution et **toute résolution** :
aucun solveur, aucun critère et aucun rapport n'en ont résulté ; l'archive
intégrale a ensuite permis l'essai conforme ci-dessous, sans relance
supplémentaire.

1. construire depuis l'archive vierge le témoin `scale` selon son README
   (PCG, `clean scale` avant tout `check`, `check` séparément), puis
   `clean precision` avant tout `check` sous `flock /tmp/catory-heavy.lock`
   avec préflight de build, puis `check` séparément, et vérifier les SHA
   épinglés sans élargir la liste ;
2. lancer **une seule résolution par variante** (`scale` cinq vecteurs puis
   prototype six vecteurs) par
   `python3 -I perf/phase5/precision/bench_precision.py --ny 512 --out perf/phase5/precision/results/ny512-compare.json`,
   sans répétition ni essai supplémentaire ; **arrêter au premier échec** et
   conserver le témoin/rapport partiel ;
3. refaire un **nouveau préflight strict** sous le verrou avant chaque calcul
   lourd (`MemAvailable` hôte + tous ancêtres cgroup v2 `memory.max`/`high -
   current`, swap exclu), avec `RLIMIT_AS` et timeout dédiés ;
4. exiger les résidus **apparié et arrondi `<= 1e-10`**, les **témoins
   analytiques `<= 5e-3`** (critère d'acceptation explicite à ce niveau), les
   contrôles de bilan, réactions et énergie, puis le bilan global ;
5. reporter les temps muraux, RSS et leur **écart entre variantes**, sans
   attribution causale sur machine partagée ; toute grandeur ou contrôle hors
   borne arrête la campagne et est documenté comme échec.

Le rapport `results/ny512-compare.json` est l'original inchangé du 28 décembre
2026 (35 361 octets, SHA-256
`9125d34d03e5522543a0a1f3ffdc8ae06453ec8ce9a15a0014876392d75233fb`). Son
champ `provenance.git_head` vaut
`18aa2bcb608c6372734efbb07981f44b5fb44d6b`, commit qui ne diffère de
`050a782` que par l'ajout au journal (`perf/phase5/JOURNAL.md`), sans
changement de code, de test ni de seuil (c'est le parent du commit de
consignation du rapport) ; la provenance de l'archive reste fixée par le
commit `050a782` et les SHA de fichiers contrôlés. Aucun chemin privé n'est
recopié dans ce README. Les critères historiques restent inchangés ; lors de
ce lot, aucun essai au-delà de `ny=512` n'a été lancé, **aucune extrapolation
ni conclusion de gain n'est formulée**, et la **PAUSE avant `10M`** (revue et
accord distincts) est conservée. Le cache utilisateur n'est ni isolé ni
supprimé ; les limites de reproductibilité binaire restent celles du
protocole build-avant-check sur archive vierge.

## Palier `ny=768` (`2 363 906` DDL) : préparation et essai unique exécuté

La préparation a fixé les plafonds du générateur, du préflight, du harnais et
des tests à `ny=768`, avec analytique obligatoire dès `ny>=512` et seuils
inchangés (`PCG_TARGET=5e-11`, `PCG_ACCEPT=1e-10`,
`WITNESS_ANALYTIC_TOLERANCE=5e-3`, `ORACLE_ABS_TOLERANCE=2e-16`). Le témoin
`scale` cinq vecteurs n'est ni modifié ni reconstruit par le harnais : binaire
figé `fde77637…`, source générée `97309d88…`. Un unique essai `ny=768` a ensuite
été exécuté depuis l'archive intégrale `056a7a3`, sans autre résolution
`ny=768`, `ny=512` (hors historique intact) ni `>16`.

- **Empreintes nouvelles distinctes du lot 512** : source générée
  `a5856dea7a11eada2f9e71e182345cebf14a5ade82b6a25787a7814971ba719c`,
  binaire prototype
  `427800f93dc0d50b96ab7b282bc0be8e1d1848c6ffaa64a522a800c08c448bcd`,
  `gen_precision.py` `1d37d19a…`, `precision_preflight.py` `db24bce4…`,
  `bench_precision.py` `1e6d5198…`, `test_precision.py` `2b9b2ea6…`. Le lot
  512 conservé intact dans `results/ny512-compare.json` porte les empreintes
  distinctes source `2a9da503…`, binaire `aeaacb9b…`, scripts
  `gen_precision.py` `1e6137ef…`, `precision_preflight.py` `b00abb75…`,
  `bench_precision.py` `bb0ee114…` et `test_precision.py` `1c3ad51b…`.
- **Garde-fous corrigés et testés** : `git_head` est `null` pour une archive
  imbriquée dans un dépôt parent (détection de la racine réelle par
  `git rev-parse --show-toplevel`) ; un écart analytique ou de comparaison
  calculé infini/non fini à partir d'une entrée finie extrême est sérialisé
  `null` sans perdre le témoin, avec `finite=false` et
  `status=non_finite_gap` ; un signal reçu pendant le calcul du SHA final,
  après l'écriture complète, conserve le rapport et le code `128+signal`
  (`143` pour SIGTERM), de même qu'un signal pendant l'écriture finale. Limite
  documentée : un SIGTERM pendant l'affichage final, après le SHA, renvoie le
  code `1` avec `report output is not open`, le JSON restant intact mais sans
  `interrupted_signal` (ne pas relancer). Les tests d'injection et de limites
  couvrent `ny=768`, refus `ny=770`, budget/préflight `ny=768`, archive
  imbriquée, écart extrême et signal pendant le SHA final (pas la fenêtre
  d'affichage final, documentée comme limite).
- **Reconstruction propre** : dans une archive intégrale temporaire sous
  `perf/phase5/` (supprimée après contrôle), avec PCG puis `scale` reconstruit
  pour la vérification d'archive (jamais par le harnais) avant tout `check`,
  `clean precision` puis build avant `check` dans des appels séparés, chaque
  build/check sous un seul `flock
  /tmp/catory-heavy.lock` avec préflight de build sous le verrou ; SHA
  stricts recalculés (`a5856dea…`, `427800f9…`, témoin `fde77637…` inchangé) ;
  `python3 -m unittest discover -s perf/phase5/precision -v` : **37 tests OK**,
  petits cas seulement (`ny=2, 4, 8, 16`, export/témoin, injections et
  simulations `ny=512/768` sans solveur).
- **Essai `ny=768` exécuté (archive intégrale `056a7a3`, consigné au commit
  `79e57f0`)** : archive `git archive` intégrale (547 fichiers, aucun filtre
  de chemins) incluant `plane/validation/bending.py` (SHA-256
  `7b0763ade4366115f7545fadeaaf7832c241a024db25d974a136c10eadec8bc0`) ; PCG
  puis témoin `scale` inchangé reconstruit (vérification d'archive uniquement,
  jamais par le harnais) avant tout `check`, `clean precision` puis build avant
  `check` dans des appels séparés, chaque étape
  sous un seul `flock /tmp/catory-heavy.lock` avec préflight strict sous le
  verrou ; SHA reconstruits conformes (`a5856dea…`, `427800f9…`, témoin
  `fde77637…` inchangé). Invocation unique sans `flock` externe, par exemple vers un chemin neuf
  illustratif jamais créé `bench_precision.py --ny 768 --out
  perf/phase5/precision/results/ny768-compare-rerun.json` (l'essai unique
  `ny=768` a déjà été effectué et ne doit pas être relancé ; ce chemin inédit
  n'a servi qu'à l'exemple et n'est pas requis), instrumentée uniquement par
  `strace -tt -T -e trace=flock` sur le **parent Python seul, sans `-f`** (les
  appels des descendants ne sont pas tracés ; trace temporaire supprimée
  après conservation des empreintes dans le journal), code de sortie `0`, durée
  murale d'invocation `1348,279 s`. Le rapport brut (35 329 octets, SHA-256
  `b6964c5db3c3b18f5dbcadaa711fb963d2a93b5dc9cd22cabed661c24dbe4336`,
  `passed=true`, `partial=false`, `failures=[]`) est conservé à l'identique
  dans `results/ny768-compare.json` ; son `provenance.git_head` vaut `null`
  car l'archive est imbriquée dans le worktree parent, la provenance étant
  fixée par le commit `056a7a3` et les SHA épinglés. La trace parent montre la
  libération du verrou entre variantes et une **contention réelle de
  `10,059162 s`** sur `/tmp/catory-heavy.lock` lors de la réacquisition
  prototype (concurrent non identifié, la trace parente étant supprimée sans
  identité du concurrent), attente **exclue** de l'écart `+51,90 s` entre les
  deux résolutions (le temps total d'invocation `1348,279 s` l'inclut), sans
  attribution causale aux écarts de temps ou de résidu. Le cache utilisateur `.blood` n'est ni isolé
  ni supprimé. Aucune extrapolation du prototype `precision` à `ny>768` ni à
  `10M` (le témoin `scale` a déjà résolu `ny=1024` hors de ce lot), **PAUSE
  avant `10M`** conservée ; critères historiques inchangés.

## SHA-256 (artefacts et empreintes)

| élément | SHA-256 |
| --- | --- |
| source générée `build/gen/src/main.blood` (préparation 768) | `a5856dea7a11eada2f9e71e182345cebf14a5ade82b6a25787a7814971ba719c` |
| binaire prototype `build/precision` (préparation 768) | `427800f93dc0d50b96ab7b282bc0be8e1d1848c6ffaa64a522a800c08c448bcd` |
| `gen_precision.py` (préparation 768) | `1d37d19a444bfb262450b7484c57eb6ace9f588caef4447e1cd883e0c33d9b50` |
| `src/precision_tail.blood` | `b4f0078a2fc730d1fe65e3a9d02b94af7217121c28ba0f6fb54d27e476666db8` |
| `src/package.blood` | `7c08606e9b9ed1ef088b77afcd186d921dc71e981f8364cb01d505a26d25e8a3` |
| `Makefile` | `5672fca2605d18b5479c36b87aab8df4ce78444b0b9da4f60e2c5c9805af8799` |
| `precision_preflight.py` (préparation 768) | `db24bce44aed62325140212ebcf5441506264ad49e01834de25ffc114cdeb9c4` |
| `bench_precision.py` (préparation 768) | `1e6d51983f259b07eddcd539c8ba352c62cdb473d1bf07195875d4c551d426c5` |
| `test_precision.py` (préparation 768) | `2b9b2ea6aa82f769af617e2ea59977f16eeb7ecccc15a80cb7d7dc582a23dd18` |
| historique `results/ny8-compare.json` (3b5ed87, intact) | `e3ceeebc52f03b4b2686261e968eaeb99893bda3b73d6eb476810fa5110c8265` |
| historique `results/ny16-compare.json` (3b5ed87, intact) | `fc2c2762334c9f609f4c369808620a6a490954fa4d8b694757d852c316ebdc2f` |
| historique `results/ny128-compare.json` (3b5ed87, intact) | `18478839599a13c8f1024196b3b3026d6c747b5c960830da782ee9c33d645b26` |
| historique `results/ny256-compare.json` (3b5ed87, intact) | `81c21f38e4082f52a99580523b31bf26476899bf0cbeda2a12bb01dc4c00ef58` |
| replay `results/ny8-compare-replay.json` (6e20ea2, intact) | `1bba91077811e730458da5e79d09754d045a0fa49f6e424d178fc97461246fd1` |
| replay `results/ny16-compare-replay.json` (6e20ea2, intact) | `8c5dedd78c26febc6045342a92080a91225cfbf9ea56ea64671bcd1843190cd6` |
| replay `results/ny128-compare-replay.json` (6e20ea2, intact) | `9cfc8fe5b01d6b1633f2c6c14f8b72dcf50c6e3b6a4c12859aafcb27b304b698` |
| replay `results/ny256-compare-replay.json` (6e20ea2, intact) | `8d705f8ef88f6dd103e0e5d9366e8fb2170875b9ce866b469b2c891d856884ad` |
| nouveau `results/ny8-compare-replay-2e16.json` | `772eeb449b443814f7cc95f2d5433a6f4a7036c4a2df33e5c049b84d2227645d` |
| nouveau `results/ny16-compare-replay-2e16.json` | `8da8265c907b39da651198cf5a16b71522813358b98b4a214f06a02235dccf29` |
| nouveau `results/ny128-compare-replay-2e16.json` | `169a338e4027b12d05dc0e02737cbf02acf0633089f31065b33aa507678c4678` |
| nouveau `results/ny256-compare-replay-2e16.json` | `d6d61a706ecd4a98fd3eba0bb2832f082fed23f1f16eda4001b026a622898885` |
| nouveau `results/ny512-compare.json` (050a782, original intact) | `9125d34d03e5522543a0a1f3ffdc8ae06453ec8ce9a15a0014876392d75233fb` |
| nouveau `results/ny768-compare.json` (056a7a3, mesure 79e57f0) | `b6964c5db3c3b18f5dbcadaa711fb963d2a93b5dc9cd22cabed661c24dbe4336` |

Chaque rapport fige les SHA des scripts, de la source générée, du binaire
prototype et du témoin figé, ainsi que les préflights et gardes ; les JSON
sont conservés sans chemin privé. La table ci-dessus donne les empreintes des
scripts courants du palier `ny=768` ; le lot 512 historique garde des
empreintes distinctes (voir section dédiée et rapports intacts) ; les
rapports `*-compare-replay-2e16.json`,
`*-compare-replay.json` et `*-compare.json` restent intacts et conservent les
empreintes de leurs scripts d'époque. Les quatre séries historiques
`*-compare.json` (ny=8/16/128/256) portent `bench_precision.py` `72023980…`,
`test_precision.py` `9bd82526…`, `precision_preflight.py` `8bc95c03…` et
`gen_precision.py` `38a9e6a7…` ; les anciens `*-compare-replay.json` portent
`bench_precision.py` `5706f0f8…`, `test_precision.py` `41d1e538…`,
`precision_preflight.py` `8bc95c03…` et `gen_precision.py` `38a9e6a7…` ; les
`*-compare-replay-2e16.json` (seuls à porter `bench_precision.py` `5d547fcf…`)
portent `test_precision.py` `92e22f6c…`, `precision_preflight.py` `cd9952ed…`
et `gen_precision.py` `1e6137ef…` ; `ny512-compare.json` (050a782) porte des
empreintes propres de scripts corrigés : `bench_precision.py` `bb0ee114…`,
`test_precision.py` `1c3ad51b…`, `precision_preflight.py` `b00abb75…` et
`gen_precision.py` `1e6137ef…` (33 tests propres lors de ce lot) ;
`ny768-compare.json` (056a7a3) porte les empreintes courantes ci-dessus
(`bench_precision.py` `1e6d5198…`, `test_precision.py` `2b9b2ea6…`,
`precision_preflight.py` `db24bce4…`, `gen_precision.py` `1d37d19a…`,
37 tests propres), `git_head=null`, les préflights et gardes du palier, et
`passed=true`.
Les rapports historiques `*-compare.json` n'exposent ni erreur analytique ni
tolérance oracle ; les anciens
`*-compare-replay.json` (6e20ea2) portent la tolérance `5e-16` et leurs
anciennes empreintes de scripts ; les nouveaux `*-compare-replay-2e16.json`
portent la tolérance `2e-16`, les deltas oracle, les empreintes des scripts
corrigés et `git_head` `5f03331` (commit documentaire `scale` concurrent sans
effet sur ce code) ; le rapport `ny512-compare.json` (050a782) porte
`git_head` `18aa2bcb…`, `oracle_decimal60=null` et `passed=true` ; le rapport
`ny768-compare.json` (archive intégrale `056a7a3`, mesure `79e57f0`) porte
`provenance.git_head=null`, `oracle_decimal60=null` et `passed=true`. Limites :
une seule résolution par variante et taille (machine partagée, pas de
causalité temporelle), oracle `Decimal` limité aux exports `ny=8/16`
(`ny=512` et `ny=768` sans oracle), arrondi f64 encore visible dans la
différence des résidus, témoins analytiques au-delà de `5e-3` aux maillages
grossiers par convergence discrète (`ny=8/16/128`), un seul essai `ny=512`
exécuté depuis l'archive intégrale `050a782` (incident de préparation sans
résolution) et un seul essai `ny=768` exécuté depuis l'archive intégrale
`056a7a3`, aucun essai `precision` au-delà de `ny=768` ni `10M` (le témoin
`scale`, hors de ce lot, a déjà résolu `ny=1024` ; PAUSE avant `10M`
conservée), contention de `10,059 s` observée entre variantes à `ny=768` selon
la trace `strace` du parent seul (trace supprimée, concurrent non identifié ;
écart `+51,90 s` hors attente), aucune extrapolation ni conclusion de gain ou
de causalité, reproductibilité binaire limitée au protocole d'archive vierge
build-avant-check (caches `.blood` préexistants non testés, cache utilisateur
ni isolé ni supprimé), limite de signal documentée : SIGTERM pendant
l'affichage final après SHA donne le code `1` (`report output is not open`) et
un JSON intact sans `interrupted_signal`, à ne pas relancer, alors qu'un
SIGTERM pendant l'écriture finale ou le SHA donne `143` avec rapport conservé.
