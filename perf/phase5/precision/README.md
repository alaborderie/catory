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
`3514f2a62ed16f02c8ef90ce694988122d1aa8ce609435de4e06bb311f7d8450`
(source générée
`b102d373b113d9b5cba4dd3c65c3abbafc3b54311b9327577f9b088ffbeef417`),
distinct des empreintes historiques 512/768 conservées ci-dessous.
Le harnais est préparé jusqu'à `ny=1024` pour le **mode explicite
prototype seul** (`--diagnostic-1024`) qui compare le bloc prototype six
vecteurs au témoin archivé `perf/phase5/scale/results/ny1024-trial-traced.json`
(SHA-256 `a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10`)
sans jamais rejouer le témoin ; la comparaison standard avec rejeu du témoin
reste plafonnée à `ny<=768`. Le palier `ny=768` (`2 363 906` DDL) garde le
témoin `scale` inchangé ; les empreintes historiques 512/768 restent
distinctes et conservées dans `results/ny512-compare.json` et
`results/ny768-compare.json` (essai unique `ny=768` consigné au commit
`79e57f0`, archive intégrale `056a7a3`). Lors de la préparation historique du
mode séparé, aucun calcul `ny=1024` du prototype ni `10M` n'avait été lancé ;
depuis, un **unique diagnostic réel `ny=1024`** (prototype seul, sans rejeu du
témoin) a été exécuté depuis l'archive intégrale
`1e12c833ff5330dcf2c426f369cab58a617cf226` et sa copie expurgée est conservée
dans `results/ny1024-diagnostic.json` (voir la section dédiée). Aucun `10M`
n'a été lancé et aucune autorisation `10M` n'est délivrée ; les tests du mode
séparé restent des injections de bout en bout sans calcul `>16`.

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
aucun contrôle n'est désactivé. La provenance inclut aussi les empreintes des
fichiers du diagnostic (`diagnostic_1024.py`, `test_diagnostic_1024.py`) ; en
mode `--diagnostic-1024`, elle fige en plus le chemin relatif, les octets, le
SHA observé, le SHA attendu et le marqueur non rejoué du rapport témoin
archivé. Le rapport témoin est lu depuis ses octets exacts, son SHA-256
complet `a4e8f0c9…` est imposé avant tout lancement puis revérifié sous le
verrou exclusif dans `run_precision_case(1024, "pair")` avant le préflight et
le processus enfant ; tout écart est refusé sans calcul (code `2`). Les
artefacts prototype et sources importées (cœur PCG, source générée
reproductible, binaire, source/binaire témoin figés) restent contrôlés avant
chaque calcul lourd. La signature `evaluate_diagnostic(witness_report,
prototype_block)` est inchangée et reçoit le témoin exact chargé depuis ces
octets vérifiés.

La provenance ne renseigne `git_head`, `git_dirty` et `git_modified_files`
(borné) que si `REPOSITORY` est la **racine réelle** du worktree git
(`git rev-parse --show-toplevel` résolue égale à cette racine,
`is_git_worktree=true`) ; une archive extraite dans un dépôt parent ou un
répertoire hors git reçoit `is_git_worktree=false`, `git_head=null`,
`git_dirty=null` et `git_modified_files=null` au lieu d'hériter du HEAD ou de
l'état modifié externe. La provenance enregistre également les SHA-256 réels sur
disque, les SHA-256 épinglés d'archive et les indicateurs de correspondance des
six modules importés (`perf/phase5/scale/bench_scale.py`,
`perf/phase5/scale/scale_preflight.py`, `perf/phase5/scale/gen_scale.py`,
`plane/validation/bending.py`, `perf/phase5/bench.py`,
`perf/phase5/pcg/bench_pcg.py`). En mode `--diagnostic-1024`, ces six imports
figés et tout diagnostic `ny=1024` visent **uniquement l'archive intégrale
`1e12c833ff5330dcf2c426f369cab58a617cf226`**, et non HEAD depuis l'intégration
AT2 ; ils sont **strictement contrôlés avant lancement puis sous le verrou
exclusif** `/tmp/catory-heavy.lock` dans `run_precision_case(1024, "pair")` :
toute mutation silencieuse ou variante worktree non archivée (par exemple des
modifications AT2 intégrées à HEAD sur `bench.py` ou `bench_pcg.py`) est refusée
sans calcul (`ImportedModuleError`, code `2`), sans confondre archive propre et
worktree modifié. Cette portée n'autorise aucune mesure supplémentaire et ne
constitue pas un feu vert implicite. En comparaison standard/historique
(`ny<=768`), les empreintes réelles et éventuels écarts sont consignés dans la
provenance sans bloquer les comparaisons historiques. Des tests couvrent le
dépôt propre, le dépôt modifié, l'archive imbriquée, le répertoire hors dépôt et
la mutation individuelle de chacun des six imports.

### Ordre de build et reproductibilité

La procédure de référence part d'une **archive vierge** de la révision de ce
lot ; pour le diagnostic `ny=1024`, l'archive intégrale de référence demeure
`1e12c833ff5330dcf2c426f369cab58a617cf226`, pas HEAD depuis AT2, sans mesure
supplémentaire ni feu vert implicite. Le témoin `perf/phase5/scale/build/scale` est un binaire figé, non versionné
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
jamais effectuée par le harnais). Lors de la préparation du mode séparé
`ny=1024`, la même reconstruction propre a été refaite dans une archive
intégrale temporaire sous `perf/phase5/` avec les changements courants
(générateur/préflight portés à `1024`, harnais et tests), sans aucun calcul
`ny>16` : build avant `check`, étapes séparées, préflight de build sous un
seul verrou par étape, empreintes courantes reportées dans la table SHA
ci-dessous ; les empreintes 512/768 historiques restent conservées. Le
diagnostic indépendant sur le témoin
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
dure `max(256 Mio, 4 × octets_vecteurs + 256 Mio)`. Le plafond du générateur
et du préflight est désormais `ny <= 1024` (`MAX_NY=1024`,
`MAX_DOFS=4200450`, `COMPUTE_MAX_NY=1024`, `COMPUTE_MAX_DOFS=4 200 450`) ;
tout `ny > 1024` ou `dofs > 4 200 450` est refusé. La comparaison standard
avec rejeu du témoin reste explicitement plafonnée à `ny<=768` par
`check_standard_compute_allowed` (`STANDARD_COMPARE_MAX_NY=768`,
`STANDARD_COMPARE_MAX_DOFS=2 363 906`) : `--ny 1024` ou `measure_compare(1024)`
sont refusés avant toute provenance, tout rejeu témoin ou tout calcul, et seul
`--diagnostic-1024` autorise le prototype seul à `ny=1024`. À `ny=512` (palier
historique) : `1 051 650` DDL dont `1 051 647` libres, `50 479 200` octets de
vecteurs et `1 241 809 088` octets requis. À `ny=768` : `2 363 906` DDL dont
`2 363 903` libres (3 appuis), `1 181 953` nœuds, `2 359 296` T3,
`113 467 488` octets de vecteurs et `1 367 785 664` octets requis, garde dure
`RLIMIT_AS` `722 305 408` o et timeout `4255,832 s`. À `ny=1024` (mode séparé
seulement) : `4 200 450` DDL dont `4 200 447` libres (3 appuis), `2 100 225`
nœuds, `4 194 304` T3, `201 621 600` octets de vecteurs, estimation
`235 176 032` o, préflight calcul requis `1 544 093 888` o, préflight build
requis `1 207 959 552` o, garde dure `RLIMIT_AS` `1 074 921 856` o et timeout
`9918,674 s`. Un seul essai `ny=512` (lot historique, archive intégrale
`050a782`) et un seul essai `ny=768` (archive intégrale `056a7a3`, commit de
consignation `79e57f0`) ont été exécutés, chacun avec une résolution par
variante ; lors de la préparation historique du mode séparé, aucune résolution
du prototype `precision` au-delà de `ny=768` n'avait été lancée. Depuis, un
unique diagnostic réel `ny=1024` du prototype seul (sans rejeu du témoin) a
été exécuté depuis l'archive intégrale
`1e12c833ff5330dcf2c426f369cab58a617cf226` (voir « Diagnostic unique `ny=1024`
exécuté ») ; aucun `10M` n'a été lancé (le témoin `scale`, hors de ce lot, a
déjà résolu `ny=1024`), et la porte de **PAUSE avant `10M`** reste requise. Les tests de borne vérifient
le préflight de `ny=768` et `ny=1024` ainsi que les refus (`ny=770` en
comparaison standard, `ny=1026` au plafond générique) sans lancer le solveur.
L'export et l'oracle `Decimal` restent bornés à `ny <= 16` (`ny=8/16`
uniquement) ; `ny>=512` (`ny=512`, `ny=768`, `ny=1024`) n'a pas d'oracle nodal
complet. Le bloc produit par `run_precision_case` puis
`prototype_report_block` expose dans `preflight` et `sample.hard_guard` les
champs budgétaires `allocated_vector_bytes`, `estimated_peak_bytes` et
`required_bytes` (plus `safety_factor`/`reserve_bytes`), avec
`required_bytes = 2 × estimated_peak_bytes + reserve_bytes` et une marge
`margin_bytes = effective_available_bytes - required_bytes` ; un test le
vérifie sur un véritable petit cas `run_precision_case(2, "pair")`, sans
champ ajouté artificiellement. `sample.total_ns` participe aussi au plafond
de temps du diagnostic.

Chaque build et chaque charge lourde prennent `flock /tmp/catory-heavy.lock`,
avec le préflight sous le même verrou et **sans double verrou** : les commandes
de build prennent le verrou autour de `make`, tandis que `bench_precision.py`
et les tests prennent eux-mêmes le verrou autour de chaque processus lourd et
ne doivent pas être enveloppés dans un `flock` externe. L'acquisition du verrou
est bloquante **sans échéance ni délai maximal** : l'attente d'un autre agent
peut durer arbitrairement longtemps ; seul le calcul enfant garde un délai
borné, `case_timeout(ny)` calé sur la référence `ny=256` (273,777 s à
`ny=256`, 139,336 s à `ny=128`, 1346,628 s à `ny=512`, 4255,832 s à
`ny=768`, 9918,674 s à `ny=1024`), avec garde
dure `RLIMIT_AS` et sorties compactes 10 lignes en mode `pair`, export borné à
`ny <= 16`.

Les sorties `--out` sont **réellement créées exclusivement** (`O_CREAT|O_EXCL`)
avant tout calcul lourd : un rapport existant n'est jamais écrasé, y compris
par deux processus concurrents (le second est refusé code 2 avant calcul). La
réservation exclusive est protégée des signaux `SIGINT`/`SIGTERM`/`SIGHUP` de
bout en bout, jusqu'à l'écriture finale, `fsync` et fermeture inclus : un
signal reçu pendant la réservation ou juste avant la garde de mesure supprime
la réservation vide (code `128 + signal`, sans fichier vide résiduel) ; un
signal reçu pendant l'écriture finale, pendant le calcul du SHA final ou
pendant l'affichage final conserve le résultat complet dans le rapport et
renvoie `128 + signal` (`143` pour SIGTERM) ; un signal reçu pendant
l'affichage final est absorbé par `commit_report`, qui réaffiche le cas
échéant sans rouvrir la sortie déjà fermée, et laisse le JSON intact (la
limite historique du lot `ny=768` où ce cas renvoyait `1` avec `report output
is not open` est corrigée et couverte par un test d'injection). En cas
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
et écriture finale incluses ; l'affichage final après SHA renvoie désormais
aussi `143` avec rapport conservé, couvert par un test d'injection), le refus
du prototype après validation témoin échouée, et un SIGTERM réel sur un
processus enfant avec descendant, code `143`, rapport partiel et verrou
libéré.

## Mode séparé diagnostic `ny=1024` (prototype seul, sans rejeu témoin)

> **Préparation historique figée.** Cette section et `PROTOCOLE_1024.md`
> (SHA-256 `e2388a4990793565a15c2069ccfef07e072b3da91544cf64645dc2301b694a15`,
> laissé intact) décrivent la préparation bornée **antérieure** au calcul réel :
> aucun calcul `ny=1024` n'avait alors été lancé. L'unique exécution réelle
> depuis l'archive intégrale `1e12c833…` et son rapport expurgé sont décrits à
> la section « Diagnostic unique `ny=1024` exécuté ».

Le mode `--diagnostic-1024` de `bench_precision.py` est explicite et séparé :
`--ny 1024` sans ce drapeau reste refusé (plafond comparaison standard
`ny<=768`) ; `--diagnostic-1024` n'accepte que `ny=1024` (optionnellement
`--ny 1024`). Il n'appelle jamais `run_witness_case` et ne rejoue jamais le
témoin : il charge le témoin archivé exact depuis
`../scale/results/ny1024-trial-traced.json`, impose son SHA-256 complet
`a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10`
(`15 065` octets, empreinte canonique vérifiée par l'évaluateur), puis appelle
`run_precision_case(1024, "pair")`, `prototype_report_block(run)` et
`evaluate_diagnostic(witness_report, prototype_block)` avec la signature
inchangée. Le SHA du témoin est vérifié avant lancement et revérifié sous le
même verrou exclusif que les artefacts prototype et les sources importées,
immédiatement avant le préflight et le processus enfant ; un écart est refusé
sans calcul (code `2`, réservation vide supprimée).

Le rapport JSON du mode séparé conserve le **bloc prototype brut**
(`prototype_block`, alias `prototype`) et le **diagnostic complet**
(`diagnostic`) y compris en cas d'échec (préflight, OSError, stderr
supplémentaire, stdout tronqué ou hors borne, timeout, SIGTERM/signal,
validation échouée ou exception de l'évaluateur) ; le bloc brut n'est pas
réécrit, les informations d'échec sont séparées (`prototype_failure`,
`failures`). Dans `run_precision_case`, avant suppression du répertoire
temporaire, les flux `stdout` et `stderr` bornés (présence, taille réelle,
octets capturés, borne, indicateur `truncated` et empreinte SHA-256 complète),
les `preflight` et `build_preflight`, `hard_guard`, le `cost` disponible (y
compris récupération partielle depuis `prec.time` si présent), le `signal`, le
code de sortie et le `status` sont capturés (sous masquage de signaux) et joints
au bloc d'échec (`failure_evidence` et champs associés), y compris lorsque les
fichiers de flux sont absents. Tout rapport porte `authorizes_10m=false` et
`automatic_10m_authorization=false` (forcés aussi côté harnais), ainsi que le
SHA, la taille et le marqueur `replayed=false` du témoin archivé, la
provenance (incluant les six imports épinglés et l'état git) et les préflights
complets avec marge recalculée et `total_ns`.
Le code de sortie vaut `0` seulement pour
`NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY`, `1` pour `PAUSE`/`FAILED`/rapport
partiel, `2` pour refus préalable/SHA/import muté, et `128 + signal` pour un
signal (`143` pour SIGTERM, y compris pendant l'affichage final). Aucune
autorisation 10M n'est accordée. Les tests d'intégration de ce mode injectent
`run_precision_case` et `execute_guarded` sur le véritable trajet simulé sans
solveur (succès, PAUSE, validation échouée, stderr supplémentaire, stdout
tronqué/hors borne, timeout et SIGTERM avec fichiers partiels ou absents,
exception évaluateur, mutation de chacun des six imports, refus explicite des
imports AT2 réels en diagnostic et chemin simulé avec imports contrôlés sans
contourner les garde-fous de production, état git modifié ou archive
imbriquée), sans jamais lancer de calcul `ny=1024` ni `>16`. La suite
`perf/phase5/precision` compte **70 tests** (57 dans `test_precision.py` et 13
dans `test_diagnostic_1024.py`, dont **60 tests légers** sans solveur). Ces 60
tests supposent les **artefacts déjà construits** (`precision`, `scale`,
sources générées) et se rejouent sans recompilation ni calcul ; 10 d'entre eux
échouent si ces artefacts sont absents (9 échecs et 1 erreur vérifiés sur une
copie privée sous `build/` avec `TMPDIR` privé).

```bash
python3 -I perf/phase5/precision/bench_precision.py \
  --diagnostic-1024 --out perf/phase5/precision/results/ny1024-diagnostic.json
```

(Lors de la préparation historique, ce chemin de sortie était illustratif et
n'avait pas été créé : aucun calcul `ny=1024` n'avait été lancé. Il a ensuite
été produit une seule fois par l'exécution réelle décrite ci-dessous, puis
remplacé par la copie expurgée publiée.)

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
sections dédiées) ; lors de ces séries historiques, aucune résolution du
harnais `precision` au-delà de `ny=768` ni aucun `10M` n'avait été lancé
(le témoin `scale`, hors de ce lot, a déjà résolu `ny=1024`). Depuis, un
unique diagnostic réel du prototype seul `ny=1024` a été exécuté depuis
l'archive intégrale `1e12c833…` (section dédiée), sans rejeu du témoin et
sans `10M`.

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
`18aa2bcb608c6372734efbb07981f44b5fb44d6b`, commit documentaire qui ne
diffère de `050a782` que par la consignation documentaire, sans changement de
code, de test ni de seuil (c'est le parent du commit de consignation du
rapport) ; la provenance de l'archive reste fixée par le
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
  après conservation des empreintes), code de sortie `0`, durée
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
  avant `10M`** conservée ; critères historiques inchangés. Lors de ce lot
  `ny=768`, aucune extrapolation n'a été faite à `ny>768` ; le diagnostic
  unique `ny=1024` ci-dessous a ensuite été exécuté séparément.

## Diagnostic unique `ny=1024` exécuté (29 décembre 2026)

**Préparation historique et protocole figé.** `PROTOCOLE_1024.md` (SHA-256
`e2388a4990793565a15c2069ccfef07e072b3da91544cf64645dc2301b694a15`) et la
section « Mode séparé diagnostic `ny=1024` » décrivent la préparation bornée
antérieure : ils affirmaient qu'aucun calcul `ny=1024` n'avait encore été
lancé. Ce protocole est laissé **strictement intact** et n'est pas réécrit ;
aucun code, seuil, harnais, test ni autre rapport historique n'a été modifié
par ce lot documentaire. Ci-dessous figure **le seul essai réel exécuté**
depuis l'archive intégrale `1e12c833ff5330dcf2c426f369cab58a617cf226` (jamais
depuis `HEAD` issu de l'intégration AT2), avec comparaison au témoin archivé
`scale` figé `a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10`
(15 065 octets, empreinte canonique
`f0e3b3d3bd0a5bb466da2af706ca5661cac3c77d2cd33cf2dde63c7f25057cc1`,
`replayed=false`).

**Invocation unique et preuves.** Depuis la racine de l'archive intégrale
`1e12c833…` (551 entrées suivies conformes au commit, 1 139 fichiers
identiques avant et après l'essai), avec `TMPDIR` privé sous le dossier ignoré
`perf/phase5/precision/build/`, lancement unique marqué avant exécution,
capture directe sans pipeline et `rc=0` :

```sh
cd <racine-archive-integrale-1e12c833>
python3 -I -B perf/phase5/precision/bench_precision.py --diagnostic-1024 \
  --out <worktree>/perf/phase5/precision/results/ny1024-diagnostic.json
```

- Horodatage UTC de l'essai : `2026-12-29T04:08:07.701467855Z` à
  `2026-12-29T04:36:20.242418951Z`, durée du wrapper `1692,533698 s`.
- `rc=0`, `stdout` vide (`0` octet, SHA-256
  `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`),
  `stderr` `239` octets (SHA-256
  `860584c83442f10d7526e4fbd1cb03000e9ac1a3f42bba92d0e97c9f6d8992f5`).
- Rapport brut `ny1024-diagnostic.raw.json` : `44 622` octets, SHA-256
  `f817affa570fd13123756e8e459766c39b72b2d4821fc3ac81c31fc25198fcfd`,
  conservé **uniquement** dans le dossier privé ignoré sous
  `perf/phase5/precision/build/` (jamais publié). Le chemin de sortie original
  non suivi a été retiré après copie vérifiée.
- Verrou : `flock` exclusif pris par le harnais seul, sans double verrou ;
  observateur `free` puis `our_pid` en `0,52 s`, aucune contention avant le
  solve ; libération confirmée à la sortie (PID disparu, verrou repris ensuite
  par un autre agent sans effet sur ce calcul).
- Archive et rapport brut conservés intacts ; aucun rejeu du témoin, aucun
  `10M`, aucun autre calcul, build, verrou, réseau, publication, push, VM,
  dépense, CEA/Gibiane ni délégation.

**Cas et verdict.** Géométrie `ny=1024`, `nx=2048`, `2 100 225` nœuds,
`4 194 304` T3, `58 757 124` non-zéros, **`4 200 450` DDL dont `4 200 447`
libres** (3 appuis). Prototype six vecteurs en mode `pair` seul :
`partial=false`, `passed=true`, `diagnostic_passed=true`, `failures=[]`,
`pause_required=false`, `pause_triggers=[]`, `triggers=[]`,
`decision="NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY"`, `authorizes_10m=false`,
`automatic_10m_authorization=false` (aucune autorisation `10M`).

**Préflight sous verrou (swap exclu).** `MemTotal` hôte `32 480 301 056` o,
`MemAvailable` `19 450 667 008` o ; 8 niveaux cgroup v2 contrôlés, niveau 2
`memory.high` limitant, disponible effectif `16 212 942 848` o. Résolution :
`estimated_peak_bytes=235 176 032` o, `allocated_vector_bytes=201 621 600` o
(6 vecteurs), `safety_factor=2`, `reserve_bytes=1 073 741 824` o,
`required_bytes=1 544 093 888` o, marge `14 668 848 960` o,
`margin_ok=true`. Build : estimation `67 108 864` o, requis `1 207 959 552` o,
marge `15 004 983 296` o, `margin_ok=true`. Garde dure `RLIMIT_AS`
`1 074 921 856` o, timeout `9918,674 s`, `vector_count=6`.

**Résultats réels, passes et résidus vrais.** Prototype `pair` : **une seule
passe `accept` à `26 187` itérations** ; résidu récursif rapporté
`4,97905163475753e-11`, **vrai résidu apparié `5,26900096709193e-11`** et
**vrai résidu arrondi `f64` `5,538769178181502e-11`**, mesurés à précision
`f64` comparable, tous deux `<= 1e-10` et `<= 8e-11` ; norme réelle de la
différence des résidus `1,707936789642605e-11`, indicateur
`sqrt(|arrondi² − apparié²|)` `1,7075107080067465e-11`, rapport
`paired/rounded` `0,9512945561710259`. Témoin archivé `scale` (non rejoué,
5 vecteurs) :

| passe témoin | itérations (passe / total) | résidu récursif rapporté | vrai résidu | statut |
| --- | --- | --- | --- | --- |
| 1 | `26 187` / `26 187` | `4,97905163475753e-11` | `1,913535725520458e-09` | `restart` |
| 2 | `15 169` / `41 356` | `4,9976697889261995e-11` | `2,1057069746037586e-09` | `restart` |
| 3 | `7` / `41 363` | `4,715651594890798e-11` | `6,528115501203507e-11` | `accept` |

La comparaison exacte au témoin archivé donne : le résidu récursif de la
passe unique prototype est **exactement égal à celui de la passe 1 du témoin**
(`4,97905163475753e-11`), tandis que le vrai résidu de cette passe 1 témoin
valait `1,913535725520458e-09` ; le témoin final (passe 3, `41 363`
itérations) atteint un vrai résidu `6,528115501203507e-11`, contre
`5,26900096709193e-11` apparié et `5,538769178181502e-11` arrondi `f64` pour
le prototype. Écart informatif d'itérations : `41 363 − 26 187 = 15 176` de
plus pour le témoin final (`15 169 + 7`), sans conclusion causale.

**Écarts analytiques, bilans et énergie.** Écart relatif analytique maximal
(fini, requis `<= 5e-3`) : prototype `1,2106987955557326e-4`, témoin archivé
`1,2108342635529583e-4`. Écarts informatifs aux cinq points témoins : maximum
`2,3916640497791015e-7`. Bilans et réactions normalisés (limite `<= 1e-8`) :
maximum prototype `2,9098617675364923e-9` (`rx_middle`
`7,274654418841231e-4 N`, `ry_middle` `3,0876110782082633e-4 N`, `rx_top`
`-7,260892986096223e-4 N` ; `fx` `-1,1587900416998309e-7 N`, `fy`
`1,1621730738875513e-7 N`, `mz` `1,6462476537526527e-7 N·m`, moment
normalisé `9,877485922515917e-13`) ; maximum témoin `9,884107612379012e-13`.
Énergie/travail : prototype `158,72963662858956 J` /
`317,45927303196567 J` (`energy/exact` `0,9999967107601142`) ; témoin
`158,72963640343784 J` / `317,4592728068207 J` (`energy/exact`
`0,9999967093416583`) ; relation travail `≈ 2 × énergie` vérifiée, tous les
contrôles vrais, `failures=[]`.

**Temps et mémoire (essai unique, non simultané).** Prototype : `wall_s`
`1692,38 s`, `guarded_monotonic_s` `1692,386 s`, `solve_ns`
`1 692 094 466 840` (`1692,09446684 s`), `total_ns`
`1 692 358 788 162` (`1692,358788162 s`), CPU `1691,94 s` (utilisateur
`1691,83 s`, système `0,11 s`), pic RSS `198 848` Kio (`194,2` Mio) ;
détail `setup_ns=1 720`, `assembly_ns=150 997 491`,
`residual_ns=113 258 410`, `write_ns=63 681`, SHA du stdout reconstitué
`b49a5ef6ac241fbec5786b26ec7b51b6a8005c2762d7f700215d6296fe725939` (les flux
bruts du solveur ne sont pas conservés séparément). Charges
avant `0,31/0,56/0,59`, après `1,22/1,25/1,13` sur machine partagée. Le
témoin archivé n'est pas rejoué ; **essai unique, mesures non simultanées,
aucune répétition : aucun gain de temps, aucune accélération et aucune
causalité ne sont revendiqués.**

**Seuils et limites.** Critères d'acceptation : résidus vrais apparié et
arrondi `<= 1e-10`, résidu récursif `<= 1e-10`, analytique `<= 5e-3`, bilans
et réactions normalisés `<= 1e-8`, une seule passe `accept` à `26 187`
itérations avec égalité exacte du résidu récursif à la passe 1 témoin.
Critères de PAUSE (stricts `>`) : résidu vrai apparié ou arrondi `> 8e-11`
(`false`), RSS `> 256 000` Kio (`198 848`, `false`), temps `> 3 200 s`
(maximum `1692,386 s`, `false`) ; aucun déclencheur. Limites confirmées par la
revue Opus : préparation historique et `PROTOCOLE_1024.md` figés ; témoin
archivé non rejoué ; flux bruts du solveur non conservés séparément (seule
l'empreinte du stdout reconstitué figure au rapport) ; filiation des preuves
établie par le manifeste privé, non publié ; réactions normalisées du
prototype plus élevées que celles du témoin à ce palier
(`2,9098617675364923e-9` contre `9,884107612379012e-13`) et croissantes avec
`ny` à surveiller, sans extrapolation chiffrée ; pas d'oracle nodal `Decimal`
à `ny=1024` (borné à `ny<=16`) ; les vérifications internes du diagnostic ne
prouvent pas à elles seules l'authenticité (trace brute conservée dans les
preuves privées) ; essai unique sur machine partagée, sans répétition ni
comparaison simultanée ; aucune extrapolation ni autorisation `10M` ; PAUSE
`scale` maintenue et aucun rejeu.

### Copie publiable expurgée du rapport `ny=1024`

Le rapport brut contient dans `stdout_path`/`stderr_path` le chemin absolu
privé du répertoire temporaire interne (deux valeurs uniques, chacune répétée
dans `prototype_block` et `prototype`, soit **exactement 4 champs**). Aucune
autre donnée privée n'a été trouvée par l'inventaire (recherche exhaustive des
chemins, répertoires d'outils, secrets et courriels). La copie publiable
`results/ny1024-diagnostic.json` est produite par **substitution minimale au
niveau octets** : seules les quatre valeurs JSON suivantes sont remplacées par
des noms neutres, sans changer aucun autre octet ni aucune autre valeur :

| champ JSON expurgé | occurrences | valeur neutre |
| --- | ---: | --- |
| `prototype_block.sample.stdout_path` | 1 | `prec.out` |
| `prototype_block.sample.stderr_path` | 1 | `prec.err` |
| `prototype.sample.stdout_path` | 1 | `prec.out` |
| `prototype.sample.stderr_path` | 1 | `prec.err` |

Chaque chaîne JSON d'origine (181 octets, guillemets inclus) est remplacée par
une chaîne de 10 octets (`"prec.out"` ou `"prec.err"`), soit `4 × 171 = 684`
octets en moins : le rapport dérivé mesure `43 938` octets (SHA-256
`0bdb5312400859f5b4bb492999fc7e3d03a394e6f18e77d53d042d06207d1645`),
contre `44 622` octets pour le brut
(`f817affa570fd13123756e8e459766c39b72b2d4821fc3ac81c31fc25198fcfd`).
Vérification : JSON valide, structure et toutes les autres valeurs identiques
par comparaison récursive, reconstruction octet par octet à partir des seules
4 plages remplacées, aucun chemin privé restant, `tools.publish.scan` en
lecture seule réussi sur `results/ny1024-diagnostic.json` et ce README.
Méthode reproductible sans divulguer de chemin :

```python
import json, sys
raw = open(sys.argv[1], "rb").read()          # rapport brut privé, lecture seule
doc = json.loads(raw)
stdout_values = {
    doc["prototype_block"]["sample"]["stdout_path"],
    doc["prototype"]["sample"]["stdout_path"],
}
stderr_values = {
    doc["prototype_block"]["sample"]["stderr_path"],
    doc["prototype"]["sample"]["stderr_path"],
}
assert len(stdout_values) == len(stderr_values) == 1
stdout_path, stderr_path = next(iter(stdout_values)), next(iter(stderr_values))
out = raw
for path, neutral in (
    (stdout_path, b'"prec.out"'),
    (stderr_path, b'"prec.err"'),
):
    token = json.dumps(path, ensure_ascii=False).encode("utf-8")
    assert out.count(token) == 2
    out = out.replace(token, neutral)
assert len(out) == 43938
sys.stdout.buffer.write(out)
```

## SHA-256 (artefacts et empreintes)

| élément | SHA-256 |
| --- | --- |
| source générée `build/gen/src/main.blood` (mode séparé 1024) | `b102d373b113d9b5cba4dd3c65c3abbafc3b54311b9327577f9b088ffbeef417` |
| binaire prototype `build/precision` (mode séparé 1024) | `3514f2a62ed16f02c8ef90ce694988122d1aa8ce609435de4e06bb311f7d8450` |
| `gen_precision.py` (mode séparé 1024) | `04370b9d02fc935cb6eacdeda3f2cdd4c00f5e13a77e52e6d8c54ed6a2a4a1cc` |
| `precision_preflight.py` (mode séparé 1024) | `dee386164d6d02b2bb786319ac0a2db898fb07db1a8ee41558ea6ebdb65ee685` |
| `bench_precision.py` (mode séparé 1024, preuves d'échec et imports épinglés) | `f70fa0b80e167014858441e6ec359bed5f0bcfb33cb6bc918ef79def06479da5` |
| `test_precision.py` (mode séparé 1024, preuves d'échec et imports épinglés, historique archive intégrale `1e12c83`) | `958007f665d41c65abc66433aeee79ea37a1bfcf4cd432afab1fe23972ad01e3` |
| `test_precision.py` (historique `34fb1a1`, identité noreply du premier test Git, fixtures imports AT2 contrôlées) | `808c418f4d5f7f8ec4e16658f23ae1fc179b1fe7ba256ff782cbe6fca52e0e4d` |
| `test_precision.py` (état courant, refus AT2 avec motif import/SHA capturé) | `5b85f3b087b9ad7fe5b34fb257f8a5e3a0c5c69c7fc3671948d1f7c1a35ca240` |
| `test_precision.py` (mode séparé 1024, identité locale non-adresse, commit `adf9598`) | `d26e987132a08e5ecd4ab91f159510347176e18cd18cd52f2ed0244d8444f6f5` |
| `bench_precision.py` (mode séparé 1024 initial, 911776f) | `9d7fc5360eafe83167e2e662430f3fd1189b9c7caa6d4870b96cbdc392602193` |
| `test_precision.py` (mode séparé 1024 initial, 911776f) | `05beb5a09faf911782778c7c650453524738515a4133b3d7e0926cac437a87d9` |
| import épinglé `perf/phase5/scale/bench_scale.py` (archive intégrale `1e12c83`, pas HEAD depuis AT2) | `805e5c72b40753436207d929d85283eb1799b33c56f1809b0192d62955febde1` |
| import épinglé `perf/phase5/scale/scale_preflight.py` (archive intégrale `1e12c83`, pas HEAD depuis AT2) | `438a5980e9b193f4761032d75699bc113ce71f390c442777751912df92f12f3a` |
| import épinglé `perf/phase5/scale/gen_scale.py` (archive intégrale `1e12c83`, pas HEAD depuis AT2) | `077a826b917547400295a898ed80cbe7918ad81344e83f6371d8ee2503346e2a` |
| import épinglé `plane/validation/bending.py` (archive intégrale `1e12c83`, pas HEAD depuis AT2) | `7b0763ade4366115f7545fadeaaf7832c241a024db25d974a136c10eadec8bc0` |
| import épinglé `perf/phase5/bench.py` (archive intégrale `1e12c83`, pas HEAD depuis AT2 ; variantes worktree AT2 refusées en diagnostic) | `77d0adf17266c42cff5d167b6bc4cd8024872e54666cc4d792115de68ded10c9` |
| import épinglé `perf/phase5/pcg/bench_pcg.py` (archive intégrale `1e12c83`, pas HEAD depuis AT2 ; variantes worktree AT2 refusées en diagnostic) | `ea53cc5e91cc9fae8b34116fa9cfe9eeb7e7c9fcc845853168e5d858c318879a` |
| `diagnostic_1024.py` (évaluateur intégré 4697d91) | `0de5f16c738bb45490275b9a12f571c3e7d6fc6a6c83101330c4560891224b93` |
| `test_diagnostic_1024.py` (historique, évaluateur intégré 4697d91) | `de5f984c8970ef48537e2e51373c49c8ff5252aecdfd7f25cd12501cb8e813fa` |
| `test_diagnostic_1024.py` (état courant, `TMPDIR` respecté via `TemporaryDirectory`) | `b3c6178ca34405dd4c2f86faebd710f229b16dc4d5a9d512c1170bc81c4f087e` |
| `PROTOCOLE_1024.md` (intégré 4697d91) | `e2388a4990793565a15c2069ccfef07e072b3da91544cf64645dc2301b694a15` |
| rapport témoin archivé `scale/results/ny1024-trial-traced.json` | `a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10` |
| rapport brut privé `ny1024-diagnostic.raw.json` (ignoré, non publié, 44 622 octets) | `f817affa570fd13123756e8e459766c39b72b2d4821fc3ac81c31fc25198fcfd` |
| copie expurgée publiable `results/ny1024-diagnostic.json` (43 938 octets) | `0bdb5312400859f5b4bb492999fc7e3d03a394e6f18e77d53d042d06207d1645` |
| source générée `build/gen/src/main.blood` (préparation 768, historique) | `a5856dea7a11eada2f9e71e182345cebf14a5ade82b6a25787a7814971ba719c` |
| binaire prototype `build/precision` (préparation 768, historique) | `427800f93dc0d50b96ab7b282bc0be8e1d1848c6ffaa64a522a800c08c448bcd` |
| `gen_precision.py` (préparation 768, historique) | `1d37d19a444bfb262450b7484c57eb6ace9f588caef4447e1cd883e0c33d9b50` |
| `src/precision_tail.blood` | `b4f0078a2fc730d1fe65e3a9d02b94af7217121c28ba0f6fb54d27e476666db8` |
| `src/package.blood` | `7c08606e9b9ed1ef088b77afcd186d921dc71e981f8364cb01d505a26d25e8a3` |
| `Makefile` | `5672fca2605d18b5479c36b87aab8df4ce78444b0b9da4f60e2c5c9805af8799` |
| `precision_preflight.py` (préparation 768, historique) | `db24bce44aed62325140212ebcf5441506264ad49e01834de25ffc114cdeb9c4` |
| `bench_precision.py` (préparation 768, historique) | `1e6d51983f259b07eddcd539c8ba352c62cdb473d1bf07195875d4c551d426c5` |
| `test_precision.py` (préparation 768, historique) | `2b9b2ea6aa82f769af617e2ea59977f16eeb7ecccc15a80cb7d7dc582a23dd18` |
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
sont conservés sans chemin privé. La table ci-dessus donne les empreintes
du mode séparé `ny=1024` et les empreintes historiques conservées du
palier `ny=768` ; les six imports épinglés et tout diagnostic `ny=1024` visent
uniquement l'archive intégrale `1e12c833ff5330dcf2c426f369cab58a617cf226`, et
non HEAD depuis l'intégration AT2. Le seul diagnostic réel `ny=1024`
(prototype seul) a été exécuté depuis cette archive ; sa copie expurgée est
`results/ny1024-diagnostic.json`, sans rejeu du témoin, sans `10M` et sans feu
vert implicite. L'ancien `test_precision.py` `958007f6…` est l'empreinte historique
de l'archive `1e12c83` ; l'empreinte réelle `d26e9871…` (commit `adf9598`)
correspond à l'état historique en identité locale non-adresse. L'empreinte
historique `808c418f…` (commit `34fb1a1`) rétablit l'identité noreply du
premier test Git comme sur main `1e109e1`, conserve le second test Git local
sans adresse, et remplace les contours d'imports par des fixtures contrôlées
qui vérifient explicitement le refus des imports AT2 en diagnostic réel sans
contourner les garde-fous de production. Les empreintes courantes sont
`5b85f3b0…` pour `test_precision.py` (capture du motif de refus AT2 import/SHA)
et `b3c6178c…` pour `test_diagnostic_1024.py` (`TMPDIR` via
`TemporaryDirectory`). Le lot 512 historique garde des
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
`ny768-compare.json` (056a7a3) porte les empreintes historiques du palier 768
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
résolution), un seul essai `ny=768` exécuté depuis l'archive intégrale
`056a7a3`, puis un seul diagnostic réel du prototype seul `ny=1024` exécuté
depuis l'archive intégrale `1e12c833…` (copie expurgée
`results/ny1024-diagnostic.json`, sans rejeu du témoin ; le témoin `scale`,
hors de ce lot, avait déjà résolu `ny=1024`), aucun `10M` lancé et PAUSE avant
`10M` conservée, contention de `10,059 s` observée entre variantes à `ny=768` selon
la trace `strace` du parent seul (trace supprimée, concurrent non identifié ;
écart `+51,90 s` hors attente), aucune extrapolation ni conclusion de gain ou
de causalité, reproductibilité binaire limitée au protocole d'archive vierge
build-avant-check (caches `.blood` préexistants non testés, cache utilisateur
ni isolé ni supprimé), limite de signal historique du lot `ny=768` corrigée
dans le harnais courant (SIGTERM pendant l'affichage final après SHA renvoie
désormais `143` avec rapport intact, couvert par un test), et aucun essai
`10M` lancé (diagnostic unique `ny=1024` non simultané, sans reprise ni
revendication de gain ; seuils et porte de PAUSE avant `10M` conservés).
