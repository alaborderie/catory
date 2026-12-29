# Phase 5 — PCG stencil Blood compact accéléré (CPU, parallèle)

Lot isolé dans `perf/phase5/parallel/` uniquement. Les sources de référence sont
**épinglées au commit exact `2c2c4fea9c17b8509d685f6e3676f296d11fb8a2`** dans
`reference/` (copies SHA-256 vérifiées de `pcg/src/main.blood`,
`scale/gen_scale.py`, `scale/src/command_tail.blood`, `scale/scale_preflight.py`,
`scale/src/package.blood`). La sémantique solveur de `scale/` vient de
`0be3b28b0dad25d273df72c4512ff21bbef8b122` ; le commit `2c2c4fea9` ne change que
la docstring de `gen_scale.py` (SHA `2a31c0e8…`, source Blood générée et binaire
inchangés) et sa propre batterie de tests/signaux. Aucun fichier `pcg/`,
`scale/` ou hors de ce répertoire n'est modifié. Le harnais de mesure vulnérable
de `scale/` n'est **pas** utilisé ; toutes les charges et tous les builds passent
par le pilote sûr de ce lot. Aucune dépendance à Git n'est requise : les
instantanés épinglés suffisent dans l'archive publiée.

## Architecture et réutilisation sans divergence

- `gen_parallel.py` vérifie les SHA-256 des instantanés `2c2c4fea9`, reproduit le
  source généré exact de `scale/` (`a99f1508…`) puis applique une extension
  bornée du plafond vers `MAX_NY=512` / `MAX_DOFS=1051650` (message `[2, 512]`)
  sans jamais modifier les sources figées sous `reference/`. Le cœur solveur
  vérifié (charges, Jacobi, préparation, stencil séquentiel, 5 vecteurs `f64`)
  est réutilisé octet pour octet pour `p5parallel`, `p5profile` et la référence
  séquentielle `p5scale` (`build/scale-ref`, SHA binaire `f05c72ad…`) ; seule la
  queue `src/parallel_tail.blood` (respectivement `src/profile_tail.blood`) est
  ajoutée.
- `src/parallel_tail.blood` ajoute : résidu vrai recalculé par **différences de
  déplacements par T3 avec compensation de Neumaier** (même algorithme que la
  queue `scale/`), **trace des passes** (`pass index=… status=…`) sur stderr,
  **reprise bornée à 16 passes** et **détection de stagnation** après 2 passes
  consécutives sans amélioration du meilleur résidu vrai (refus explicite
  `Stagnated`), cible récursive `PCG_TARGET=5e-11` et acceptation sur résidu
  vrai `PCG_ACCEPT=1e-10`. Le chemin séquentiel (1 fil demandé, mode `witness`
  ou sous le seuil) appelle la copie exacte `solve_scale_pcg` ; le chemin
  parallèle applique les mêmes passes/compensations/refus. Les noyaux
  parallèles partitionnent des **lignes entières** du stencil (Dofs disjoints,
  aucune course, ordre arithmétique séquentiel conservé), les mises à jour par
  tranches disjointes, les réductions `dot`/`weighted`/norme/contrôle fini sur
  **blocs fixes de 4096** combinés dans l'ordre (résultat indépendant du nombre
  de tâches > 1), avec un seul espace de travail préalloué réutilisé.
- Configuration par environnement : `CATORY_THREADS` (défaut 1, 1..4096),
  `CATORY_PARALLEL_MIN` (défaut 50000 Dofs). En dessous du seuil, à 1 fil
  demandé ou en mode `witness`, le chemin séquentiel exact est appelé.
  `BLOOD_THREADS` borne la largeur du pool. Les tâches réellement lancées
  (`tasks`, `tasks_apply`, `tasks_update`, `tasks_reduce`) sont sorties sur la
  ligne `timing` stderr.
- Sortie standard compacte inchangée (10 lignes, aucun tableau nodal) ;
  `timing` ajoute les durées internes `solve_stencil_ns`, `solve_update_ns`,
  `solve_reduction_ns`, `solve_check_ns` et les compteurs de tâches. Le profil
  séquentiel et les deux binaires émettent au plus 16 lignes de passe bornées.
- **Plafond borné `ny<=512` (`1 051 650` DDL, `1 051 647` libres)** : le
  générateur des trois binaires (`p5parallel`, `p5profile`, `p5scale`), le
  préflight (`COMPUTE_MAX_NY=512`, `COMPUTE_MAX_DOFS=1051650`), le pilote de
  campagne et les tests refusent tout `ny>512` (par exemple `514` et `516`) avec
  le message cohérent `[2, 512]`, en plus du refus des entrées invalides.
  **Aucune campagne `ny=512` n'est lancée dans ce lot de préparation.**

## Pilote sûr, préflight strict, garde dure et délai

- `parallel_common.py` lance chaque enfant dans sa propre session/groupe et
  installe les gestionnaires **SIGINT/SIGHUP/SIGTERM** avant `Popen` (signaux
  bloqués autour de la fenêtre de lancement ; un seul signal déclenche
  l'interruption, les signaux suivants/mixtes sont absorbés pendant le
  nettoyage). Un signal reçu **après récolte du chef** ou **pendant le
  nettoyage** (après le drapeau `cleanup_active`, fenêtre masquée, boucle de
  `SIGKILL` ou restauration des gestionnaires) est enregistré sans lever — le
  premier signal délivré peut être SIGHUP dans une rafale masquée — puis
  `SignalExit(interrupted_signum)` est propagé **après** nettoyage complet et
  libération du groupe, avant tout lancement suivant. Sur toute
  sortie — succès, code non nul, délai dépassé, signal — le groupe entier est
  `SIGKILL`, le chef récolté et le groupe attendu disparu **avant** de
  déverrouiller `/tmp/catory-heavy.lock`. Testé explicitement pour SIGTERM,
  SIGINT, SIGHUP, rafales mixtes, timeout, fenêtre de lancement, sortie normale
  avec enfant d'arrière-plan survivant, injection ciblée de SIGTERM et de
  rafales aux points de nettoyage post-drapeau (signum propagé, aucun lancement
  suivant, aucun descendant vivant, témoin extérieur intact, pas de récidive),
  SIGTERM externe non tracé pendant le nettoyage après récolte du chef et
  descendant encore présent, et verrou non libéré tant que l'enfant vit. Les
  tests légers de signaux utilisent leurs propres verrous privés et ne prennent
  jamais le verrou partagé. Les diagnostics d'échec sont bornés en conservant la
  dernière ligne utile. Dans `measure()`, l'interruption reste immédiate pendant
  le calcul (aucun différé autour de `execute`) ; après retour d'une exécution
  achevée, les signaux sont différés uniquement pendant la validation et la
  sauvegarde atomique de l'acquisition. Un SIGTERM injecté entre la fin de `t16`
  et l'écriture conserve donc `t16`, inscrit `interrupted_signal=15`,
  `completed=true`, `passed=false` et le code 143. Limites relevées par la
  revue Opus, à ne pas masquer : un signal pendant le parsing ou entre variantes
  peut laisser manquer le dernier essai ; le JSON peut rester `in_progress` ou
  porter `passed=true` après `t16` malgré un code 143. La validation exige donc
  **rc 0 + `completed=true` + `passed=true` + `interrupted_signal` nul** ; tout
  code non nul (143 compris) ou signal non nul invalide la campagne,
  indépendamment du JSON. Un signal dans la transition après `execute()` est
  mémorisé puis la prise du différé est réessayée sans relancer le calcul.
- `parallel_preflight.py` réutilise le parseur strict épinglé et parcourt hôte
  `MemAvailable` + **tous** les ancêtres cgroup v2 jusqu'à la racine ; le swap
  est enregistré mais jamais compté. L'estimation inclut 5 vecteurs `f64`,
  l'espace de travail des blocs fixes et **8 Mio de pile par fil** (`threads`,
  plus le fil appelant dans la garde) : `2 × (32 Mio + vecteurs + workspace +
  8 Mio × threads) + 1 GiB`. La garde dure `RLIMIT_AS` vaut
  `max(256 Mio, 4×(vecteurs+workspace)+256 Mio + 8 Mio×(threads+1))`.
  `run_locked.py` exécute chaque build sous verrou, préflight de build et garde
  dure avec délai borné ; il n'utilise jamais le pilote vulnérable.

## Commandes

```sh
python3 -I perf/phase5/parallel/run_locked.py --build --timeout 300 --mib 4096 -- \
  make -C perf/phase5/parallel all
python3 -I perf/phase5/parallel/run_locked.py --build --timeout 300 --mib 4096 -- \
  make -C perf/phase5/parallel check check-profile check-reference
python3 -I perf/phase5/parallel/profile_seq.py --ny 128 \
  --out perf/phase5/parallel/results/ny128-profile-traced.json
python3 -I perf/phase5/parallel/bench_parallel.py --ny 128 --repeat 3 \
  --out perf/phase5/parallel/results/ny128-parallel-traced.json
python3 -I perf/phase5/parallel/bench_parallel.py --ny 256 --repeat 1 \
  --threads 1 2 4 8 16 \
  --out perf/phase5/parallel/results/ny256-parallel-traced.json
# Campagne ny=512 exécutée une seule fois (NON relancée ; rapport e0e0e95) :
python3 -I perf/phase5/parallel/bench_parallel.py --ny 512 --repeat 1 \
  --threads 1 2 4 8 16 \
  --out perf/phase5/parallel/results/ny512-parallel-traced.json
# Régression ny=128 exécutée (harnais f4ea1ea, rapport fb85933) :
python3 -m unittest perf.phase5.parallel.test_parallel.Ny128Comparison -v
python3 -I perf/phase5/parallel/bench_parallel.py --ny 128 --repeat 1 \
  --threads 1 2 4 8 16 \
  --out perf/phase5/parallel/results/ny128-regression-512-cap.json
# Tests négatifs sans calcul lourd et petits cas <=16 (aucune résolution >16) :
python3 -m unittest \
  perf.phase5.parallel.test_parallel.BuildAndProvenance \
  perf.phase5.parallel.test_parallel.SmallMeshesAndThreshold \
  perf.phase5.parallel.test_parallel.Refusals \
  perf.phase5.parallel.test_parallel.ComparisonDiagnostics \
  perf.phase5.parallel.test_parallel.PreflightGuardsAndSignals \
  perf.phase5.parallel.test_parallel.SavedReports \
  perf.phase5.parallel.test_parallel.Tier512Preparation \
  perf.phase5.parallel.test_parallel.HarnessInjectionAndPersistence -v
```

`--out` refuse d'écraser un rapport existant ; utiliser un chemin neuf pour
rejouer. Les campagnes conformes archivées restent à `ny<=256` ; le palier
`ny=512` a ensuite été exécuté une seule fois et s'est arrêté en échec à `t2`
(section dédiée), sans `t4`/`t8`/`t16`. Les tests ne sont pas enveloppés dans un
`flock` externe : le code prend lui-même `/tmp/catory-heavy.lock` autour de
chaque processus lourd et le libère entre variantes, et les tests légers de
signaux utilisent un verrou privé temporaire.

## Profilage séquentiel préalable (`ny=128`, 1 fil, instrumenté)

Rapport archivé : `results/ny128-profile-traced.json` (SHA `21cecd30…`),
1 résolution complète sous verrou/préflight/garde `295 822 176` octets, délai
120 s, RSS 4,2 Mio, `3107` itérations, résidu vrai `5,762825e-11`, passe unique
`status=accept`, solve `2,9536 s` (profilé). Ce rapport est conservé intact
comme archive de la livraison antérieure ; le profileur livré corrige
l'arithmétique de `bnorm` pour utiliser exactement `norm(r)` comme
`solve_scale_pcg` (`profile_tail.blood:3` affirme désormais correctement
l'arithmétique commune `bnorm = norm(r)` ; l'ancien profil utilisait
`norm_compensated`). Parts de la boucle principale :
**réductions 61,10 %** (1,8030 s), **stencil 22,69 %** (0,6697 s), **contrôles
finis 10,65 %** (0,3144 s), **mises à jour 5,55 %** (0,1638 s), initialisation
0,007 %. Le coût des réductions domine, d'où les blocs fixes parallèles ; le
reste est la contrepartie du contrôle strict inchangé.

Le rapport historique `results/ny128-profile.json` (binaire `4cf60de`) est
conservé distinct ; seuls ses champs inutiles `stdout_path`/`stderr_path`
pointant vers un dossier temporaire éphémère ont été retirés, sans modifier
aucune mesure (SHA résultant `a2a4c248…`). Le nouveau profileur n'émet plus ces
chemins temporaires.

## Campagne `ny=128`, 3 tours, 1/2/4/8/16 fils

Rapport archivé : `results/ny128-parallel-traced.json` (SHA `d7809f9c…`,
`passed=true`, 3 tours × (référence `scale` épinglée + configurations
1/2/4/8/16), une résolution complète par processus et par configuration,
préflight frais sous verrou pour chaque essai). Ce rapport conserve
l'empreinte historique `test_parallel.py` `a3f247a0…` dans sa provenance ;
le fichier livré a une autre empreinte (voir tableau SHA-256 ci-dessous) et
les archives ne sont pas réécrites. `33 153` nœuds, `65 536` T3,
`66 306` DDL, `66 303` libres, seuil `CATORY_PARALLEL_MIN=50000` (donc `ny=128`
dépasse le seuil et 1 fil reste le chemin séquentiel exact). Préflight initial
disponible `19 065 839 616` octets ; exigences par configuration `1 162 932 656`
(1 fil) à `1 414 590 896` (16 fils), marge initiale `13,97 Gio` à 16 fils
(disponible effectif `16 409 690 112` octets − exigence `1 414 590 896`),
distincte des marges d'essais `> 14,0 Gio` (`14,06` à `14,43` Gio) ; 8 niveaux
cgroup vérifiés, swap exclu. Gardes `RLIMIT_AS` : `295 822 176` (1 fil) à `421 651 296`
(16 fils), délai 120 s. Charge avant/après `[3,67, 4,30, 3,30]` / `[2,83, 3,78,
3,21]`.

| config | tâches réelles max (apply/update/reduce) | solve s médian [min,max] | mural s médian | RSS Mio | accél. solve vs 1 fil |
| --- | --- | --- | ---: | ---: | ---: |
| référence `scale` | 1 (séquentiel) | 2,213 [2,212, 2,215] | 2,21 | 4,4 | — |
| 1 fil (séquentiel) | 1 (1/1/1) | 2,146 [2,145, 2,149] | 2,14 | 4,6 | 1,00 |
| 2 fils | 2 (2/2/2) | 2,418 [2,051, 2,522] | 2,42 | 4,8 | 0,89 |
| 4 fils | 4 (4/4/4) | 1,594 [1,570, 1,713] | 1,59 | 4,7 | 1,35 |
| 8 fils | 8 (8/8/6) | 1,414 [1,267, 1,442] | 1,41 | 4,8 | 1,52 |
| 16 fils | 16 (15/16/9) | 1,378 [1,309, 1,407] | 1,38 | 4,8 | 1,56 |

Temps internes médians par phase (s, 2→16 fils) : stencil `1,298→0,504`,
mises à jour `0,385→0,343`, réductions `0,540→0,392`, contrôles `0,193→0,136`.
Toutes les configurations : `3107` itérations, une passe `status=accept` (pas
de reprise), résidu vrai `5,762825e-11` (référence et 1 fil, identiques) et
`5,778297e-11` (2..16 fils, blocs fixes), `<=1e-10`. Écarts max vs `scale/`
séquentiel épinglé : témoins relatifs `3,90e-11` (tolérance `1e-10`), réactions
`3,81e-12` / traction (`1e-10`), énergie `1,06e-12`, travail `5,28e-13`, bilan
`1,55e-15` (`1e-10`), écart résidu vrai `1,55e-13` (`1e-12`). Pour 1 fil, tous
ces écarts valent exactement `0`. Aucun seuil relaxé. SHA-256 des sorties :
référence `f5dca1cd…`, 1 fil `2d77cdd9…` (valeurs identiques à la référence,
en-tête `p5parallel` différent), 2/4/8/16 fils **même SHA unique** `3a24631d…` ;
chaque configuration est reproductible sur les 3 tours.
`t1_matches_reference_numerically` compare désormais les écarts réels (témoins,
itérations et résidu vrai par `compare_to_reference`) et non plus la présence
d'une clé ; un mutant est rejeté par le test négatif. À 2 fils, la résolution
médiane observée est plus lente que le témoin séquentiel (0,89×) ; ce lot ne
l'attribue pas à une cause particulière (aucun profilage causal). Le gain réel
mesuré est 1,35× à 4 fils et 1,56× à 16 fils.

## Campagne `ny=256`, 1 résolution par processus, ordre référence puis 1/2/4/8/16

Rapport distinct : `results/ny256-parallel-traced.json` (SHA `71b50c4b…`,
`passed=true`, `failures=[]`). Ordre exact d'exécution : référence séquentielle
épinglée `scale`, puis 1, 2, 4, 8, 16 fils, **une seule fois chacune**, une
résolution complète par processus ; arrêt immédiat si la référence ou un
contrôle échoue. `131 841` nœuds, `262 144` éléments, `263 682` DDL dont
`263 679` libres, `3 679 236` nnz. Préflight initial disponible
`15 484 338 176` octets ; exigences de `1 178 723 504` (référence/1 fil) à
`1 430 381 744` (16 fils), marges disponibles de `13,08` à `13,32` Gio, 8 niveaux cgroup vérifiés,
swap exclu. Gardes `RLIMIT_AS` : `327 403 872` (1 fil) à `453 232 992`
(16 fils), délai 120 s. Charge avant/après `[1,87, 2,00, 2,44]` /
`[2,23, 2,09, 2,40]`.

| config | tâches réelles (apply/update/reduce) | solve s | mural s | RSS Mio | itérations | résidu vrai | accél. solve vs 1 fil |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| référence `scale` | 1 (séquentiel) | 17,916397 | 17,92 | 11,9 | 6242 (2 passes) | 3,532308e-11 | — |
| 1 fil | 1 (1/1/1) | 16,967128 | 16,97 | 12,3 | 6242 (2 passes) | 3,532308e-11 | 1,00 |
| 2 fils | 2 (2/2/2) | 15,065035 | 15,07 | 12,3 | 6241 (2 passes) | 3,540334e-11 | 1,13 |
| 4 fils | 4 (4/4/4) | 10,923014 | 10,93 | 12,3 | 6241 (2 passes) | 3,540334e-11 | 1,55 |
| 8 fils | 8 (8/8/8) | 8,758669 | 8,77 | 12,4 | 6241 (2 passes) | 3,540334e-11 | 1,94 |
| 16 fils | 16 (16/16/13) | 8,389014 | 8,40 | 12,4 | 6241 (2 passes) | 3,540334e-11 | 2,02 |

Temps internes médians par phase (s, 2→16 fils) : stencil
`7,6807→3,2397`, mises à jour `2,2343→2,2803`, réductions `3,8615→1,9326`,
contrôles `1,2714→0,9175` (1 fil emprunte le cœur séquentiel non instrumenté,
phases internes nulles). Toutes les configurations ont deux passes
(`restart` puis `accept`) : la référence et 1 fil totalisent 6240+2 = 6242
itérations, les chemins parallèles 6239+2 = 6241. L'itération est donc un
**diagnostic** après reprise, pas une condition d'équivalence entre ordres de
sommation ; elle reste strictement égale (6242, comme toutes les valeurs) entre
le témoin 1 fil et la référence. Écarts max vs référence : témoins
`6,4854e-11` (tolérance `1e-10`), réactions `2,5812e-12`, énergie
`1,7232e-11`, travail `8,6138e-12`, bilan `3,3867e-15`, écart résidu vrai
`8,0263e-14` (`1e-12`). Pour 1 fil, tous les écarts sont exactement `0`. Aucun
seuil relâché ; toute valeur NaN est rejetée explicitement. SHA-256 des
sorties : référence `c8130613…`, 1 fil `9914a7df…`, 2/4/8/16 fils même SHA
unique `6f0a8882…`.

Le rapport historique `results/ny128-parallel.json` (binaire `4cf60de`, SHA
`355bceef…`) est conservé intact et distinct du nouveau rapport.

## Régression `ny=128` sous plafond `ny<=512` (`f4ea1ea`, rapport `fb85933`)

- **Ordre et provenance** : `Ny128Comparison`
  (`python3 -m unittest perf.phase5.parallel.test_parallel.Ny128Comparison -v`)
  a d'abord été exécuté avec succès, puis la campagne `ny=128`, `--repeat 1`,
  référence `scale` puis `1/2/4/8/16` fils, une résolution complète par
  processus. Rapport archivé : `results/ny128-regression-512-cap.json` (SHA
  `0c8eb1ba…`, `status=completed`, `completed=true`, `passed=true`,
  `failures=[]`, `interrupted_signal=null`,
  `stopped_on_first_failure=false`). Harnais mesuré : `bench_parallel.py`
  `d816658b…` et `test_parallel.py` `23ae3b37…` (état `f4ea1ea`), binaires
  `build/parallel` `852a1527…` et `build/scale-ref` `f05c72ad…`, sources
  générées `8633e597…` et `7441a0ad…`.
- **SHA stdout comparés à l'archive** : chaque sortie complète correspond à
  l'archive intacte `results/ny128-parallel-traced.json` (SHA `d7809f9c…`) :
  référence `f5dca1cd…`, 1 fil `2d77cdd9…`, et 2/4/8/16 fils l'unique
  `3a24631d…`. `determinism.per_config_stdout_sha_equal=true` et
  `t1_matches_reference_numerically=true`.
- **Résidus et écarts** : `3107` itérations, une passe `status=accept` (aucune
  reprise). Résidu vrai : référence et 1 fil `5.762825e-11`, 2..16 fils
  `5.778297e-11`, tous `<=1e-10`. Écarts max vs référence pour 2..16 fils :
  témoins `3.902819e-11` (**limite `1e-10` inchangée**), réactions
  `3.809153e-12`, énergie `1.057016e-12`, travail `5.277914e-13`, bilan
  `1.551598e-15`, écart résidu vrai `1.547174e-13` (`1e-12`). Pour 1 fil, tous
  ces écarts valent exactement `0`. Écart analytique témoin max `5.128931e-3`
  (non imposé à `ny=128`, requis dès `ny=512`). Aucun seuil relâché.
- **Temps, tâches et RSS** :

| config | tâches réelles (apply/update/reduce) | solve s | mural s | RSS Mio | accél. solve vs 1 fil |
| --- | --- | ---: | ---: | ---: | ---: |
| référence `scale` | 1 (séquentiel) | 2.219526 | 2.22 | 4.3 | — |
| 1 fil | 1 (1/1/1) | 2.146539 | 2.15 | 4.7 | 1.00 |
| 2 fils | 2 (2/2/2) | 2.485864 | 2.49 | 4.8 | 0.86 |
| 4 fils | 4 (4/4/4) | 1.591819 | 1.59 | 4.8 | 1.35 |
| 8 fils | 8 (8/8/6) | 1.275747 | 1.27 | 4.8 | 1.68 |
| 16 fils | 16 (15/16/9) | 1.360650 | 1.36 | 4.9 | 1.58 |

- **Portée** : `repeat=1` (un seul essai par configuration) laisse
  `repeatability_proven=false` et `repeat_one_warning=true` ; la conformité aux
  empreintes et aux résidus archivés est une régression, **pas une preuve de
  répétabilité**. La politique pré-essai reste inchangée : écart témoin
  `<=1e-10`, arrêt au premier échec sans relance automatique, y compris dès
  `t2` pour `ny=512`. **Aucune campagne `ny=512` n'est réalisée à ce stade de
  la préparation (voir le résultat unique ci-dessous).**

## Préparation du palier `ny=512` (NON lancé lors de cette préparation ; voir le résultat unique ci-dessous)

- **Géométrie et taille** : `nx=1024`, `ny=512`, `525 825` nœuds, `1 048 576` T3,
  `1 051 650` DDL, `1 051 647` DDL libres, `14 698 500` nnz. Algorithme PCG
  inchangé (`PCG_TARGET=5e-11`, `PCG_ACCEPT=1e-10`, 16 passes max, stagnation
  après 2 passes sans amélioration, résidu vrai Neumaier par différences T3),
  5 vecteurs `f64` (`42 066 000` octets), 257 blocs de réduction 4096 (`2 056`
  octets de workspace).
- **Référence séquentielle `f64` à précision identique** : `build/scale-ref` est
  généré par `gen_parallel.py --scale-reference` depuis les sources figées
  vérifiées `2c2c4fea9` (empreinte `a99f1508…` contrôlée avant extension bornée
  `MAX_NY=512`, `MAX_DOFS=1051650`, `[2, 512]`, sans modifier `reference/`).
- **Protocole de campagne préparé** : ordre `reference` puis `1/2/4/8/16` fils,
  une résolution complète par processus gardé, `/tmp/catory-heavy.lock` acquis
  pour un préflight frais et libéré entre variantes (sans double verrou).
  - **Réservation exclusive et sauvegarde atomique incrémentale** : `--out` est
    réservé exclusivement (`O_CREAT | O_EXCL`, aucun écrasement concurrent),
    puis mis à jour atomiquement (`mkstemp` + `fsync` + `os.replace` sous
    masquage `SIGINT`/`SIGTERM`/`SIGHUP`) après l'initialisation, après la
    référence, après chaque variante et sur échec, `OSError` ou `SignalExit`.
    Tout rapport incomplet est explicitement partiel (`status`, `partial=true`,
    `completed=false`, `interrupted_signal`, `partial_results.explicit_partial=true`).
    Les acquisitions déjà faites sont conservées même si un signal arrive à
    `t16`, entre deux variantes ou après écriture ; le groupe de processus est
    tué et récolté avant libération du verrou et le CLI retourne `128 + signum`.
  - **Grandeurs brutes et stdout borné** : chaque essai (référence et variantes)
    conserve `raw_quantities` (déplacements témoins `witnesses`, énergie `energy`,
    réactions `reaction`, bilans `balance`, résidus bruts `residuals`) et
    `raw_stdout` borné (`<=8192` o), y compris en cas d'échec de parsing
    (`stage="parsing"` dans `trials` et `stopped_at`). Une valeur de résidu
    timing malformée (par exemple `1e--5`) est convertie en `HarnessError` de
    parsing, jamais en `ValueError` non contrôlée, avec `raw_stdout` et
    `raw_stderr` bornés conservés dans le diagnostic.
  - **SHA-256 imposés au lancement et revérifiés sous verrou** : `bench_parallel.py`
    impose les SHA-256 exacts des binaires (`build/parallel` `852a1527…`,
    `build/scale-ref` `f05c72ad…`), des sources générées
    (`build/gen/src/main.blood` `8633e597…`, `build/reference/src/main.blood`
    `7441a0ad…`) et des sources figées `2c2c4fea9` au lancement et les revérifie
    **sous `/tmp/catory-heavy.lock` avant chaque exécution**, en refusant toute
    mutation sans lancer le binaire.
  - **Décision fixée AVANT essais (`case.pre_trial_policy`)** :
    1. **Garder le seuil d'écart témoin `<= 1e-10`** (ainsi que réactions/énergie/
       travail/bilan `<= 1e-10`, écart résidu vrai `<= 1e-12`, résidu vrai
       `<= 1e-10`, écart analytique fini `<= 5e-3` dès `ny>=512`, égalité stricte
       `t1` vs référence et SHA unique `2..16` fils). Aucun relâchement.
    2. **Arrêt dès la première violation (même dès `t2`)** avec diagnostic
       complet et **aucune relance automatique** (`no_retry=true`).
    3. **`repeat=1` ne prouve pas la répétabilité**
       (`determinism.repeatability_proven=false`, `repeat_one_warning=true`).
  - **Régression future `ny=128` obligatoire AVANT toute campagne `ny=512`** :
    avant de lancer une campagne `ny=512`, exécuter `Ny128Comparison`
    (`python3 -m unittest perf.phase5.parallel.test_parallel.Ny128Comparison -v`)
    **et** contrôler `1/2/4/8/16` fils à `ny=128` avec les binaires `ny<=512`
    contre les SHA-256 archivés de `results/ny128-parallel-traced.json`
    (référence `f5dca1cd…`, `t1` `2d77cdd9…`, `t2/t4/t8/t16` unique
    `3a24631d…`). `Ny128Comparison` compare maintenant chaque empreinte stdout
    complète à l'archive intacte via `load_verified_ny128_archive()` (SHA
    archive `d7809f9c…`) ; le test léger
    `SavedReports.test_ny128_future_regression_fingerprints_match_intact_archive`
    vérifie ces trois empreintes et refuse toute mutation de l'archive sans
    aucun solveur. Cette régression n'était pas exécutée dans le lot de
    préparation (`ny<=16` et tests factices uniquement) ; elle l'a été ensuite
    avec le harnais `f4ea1ea` dans le rapport `fb85933` (section dédiée), sans
    aucune campagne `ny=512` pour autant.
- **Délai adapté à la taille** : `case_timeout(ny) = min(43200, max(120, 120 +
  8 × 19,222150845 × (ny/256) × (dofs/263682)))`, donnant **`1346,628 s`** à
  `ny=512` (~7,4× la durée séquentielle historique `181,46 s` du palier `scale`
  512).
- **Budgets mémoire et gardes `RLIMIT_AS` à `ny=512` (swap exclu)** :

| fils | vecteurs (o) | workspace (o) | piles `8 Mio × t` (o) | pic estimé (o) | préflight requis (Mio) | garde `RLIMIT_AS` (Mio) | délai (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 42 066 000 | 2 056 | 8 388 608 | 84 011 096 | 1 184,24 | 432,48 | 1 346,628 |
| 2 | 42 066 000 | 2 056 | 16 777 216 | 92 399 704 | 1 200,24 | 440,48 | 1 346,628 |
| 4 | 42 066 000 | 2 056 | 33 554 432 | 109 176 920 | 1 232,24 | 456,48 | 1 346,628 |
| 8 | 42 066 000 | 2 056 | 67 108 864 | 142 731 352 | 1 296,24 | 488,48 | 1 346,628 |
| 16 | 42 066 000 | 2 056 | 134 217 728 | 209 840 216 | 1 424,24 | 552,48 | 1 346,628 |

## Campagne `ny=512` — résultat négatif unique arrêté à `t2` (`e0e0e95`, rapport `5700ee41…`)

- **Résultat et provenance** : le commit local `e0e0e95` ajoute le rapport
  `results/ny512-parallel-traced.json` (59 738 octets, SHA-256
  `5700ee41b2be45d7cebcdecd44772ea0a5a9be727dc876c25c0a05863cd58ce5`),
  conservé intact sans chemin ni détail de copie privée publié. Le stderr
  solveur brut n'est pas conservé séparément dans le rapport (seuls des
  diagnostics bornés du harnais peuvent l'être). Campagne **unique**, lancée
  le `2026-12-29T04:42:18Z` et terminée le `2026-12-29T04:50:11Z`, code retour
  **`rc=1`**, **`status=partial_failed`**, `partial=true`, `completed=false`,
  `passed=false`, `interrupted_signal=null`,
  `stopped_on_first_failure=true`. Arrêt au premier échec :
  `stopped_at={round: 1, config: t2, stage: comparison}`,
  `failures=["t2 comparison to reference failed: ['witness_gap_tight']"]`,
  `partial_results={preserved: true, explicit_partial: true, completed_rounds: 0,
  reference_samples: 1, completed_configs: {t1: 1, t2: 1}}` (où
  `completed_configs` compte les essais exécutés, y compris l'essai `t2`
  refusé à la comparaison). Seules la
  référence, `t1` et `t2` ont été exécutés ; **`t4`, `t8` et `t16` sont
  absents**. Aucune relance ni reprise.
- **Géométrie et DDL** : `ny=512`, `nx=1024`, `525 825` nœuds, `1 048 576`
  éléments, **`1 051 650` DDL au total et `1 051 647` DDL libres vérifiés**
  (3 appuis), `14 698 500` nnz ; seuil parallèle `CATORY_PARALLEL_MIN=50000`,
  cibles inchangées `PCG_TARGET=5e-11`, `PCG_ACCEPT=1e-10`, 16 passes max,
  stagnation après 2 passes sans amélioration. Aucun seuil ni code modifié.
- **Référence, `t1`, `t2` — mesures et résidus** (une résolution par processus) :

| config | chemin | tâches réelles (apply/update/reduce) | itérations (passes) | résidu récursif | résidu vrai | solve s | mural s | RSS Mio | écart analytique max |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| référence `scale` | séquentiel | 1 (séquentiel) | 12527 (12523+4) | 3,781206483210602e-11 | 3,976260914990405e-11 | 180,467527061 | 180,51 | 41,9 | 4,297391996813431e-4 |
| `t1` | séquentiel (`parallel=false`) | 1 (1/1/1) | 12527 (12523+4) | 3,781206483210602e-11 | 3,976260914990405e-11 | 174,672600624 | 174,71 | 42,3 | 4,297391996813431e-4 |
| `t2` | parallèle (`parallel=true`) | 2 (2/2/2) | 12512 (12508+4) | 3,7944724891345704e-11 | 3,979222926881015e-11 | 108,838348580 | 108,88 | 42,3 | 4,297398217109519e-4 |

  Toutes les passes sont `restart` puis `accept` ; résidus vrais
  `<=1e-10`, écarts analytiques `<=5e-3`. `t1` est numériquement identique à
  la référence (`t1_matches_reference_numerically=true`, tous les écarts vs
  référence exactement `0`, itérations égales). `t2` a un compteur
  d'itérations diagnostique différent (`12512` vs `12527`, égalité non
  requise après reprise) et un résidu vrai `3,979222926881015e-11` ; son coût
  brut est `solve 108,838348580 s` (`wall 108,88 s`, CPU `216,30 s`, dont
  `user 215,17 s`, `sys 1,13 s`), soit un ratio brut déclaré `1,6049×` vs
  `t1`, **mais aucune accélération ni répétabilité n'est validée** :
  campagne unique en échec, arrêt à `t2`, `t4`/`t8`/`t16` absents,
  `determinism.repeatability_proven=false`, `repeat_one_warning=true`.
  `per_config_stdout_sha_equal=false` est la conséquence de la campagne
  incomplète/échouée (`completed=false`, échec de comparaison) : ce champ
  exige `completed` et zéro échec. Un seul échantillon par configuration,
  donc aucune comparaison entre répétitions d'une même configuration n'est
  possible. Les trois SHA-256 stdout entre configurations sont distincts :
  référence `772bd67c…`, `t1` `fe083513…` (en-tête différent, résultats
  numériques identiques), `t2` `9bfc99f9…` (valeurs différentes) ;
  `parallel_configs_2_16_single_sha=true` ne couvre que le seul `t2` exécuté,
  pas l'ensemble `2..16` fils.
- **Seuil et formule du gap `left_bottom`** : pour chaque témoin,
  `gap = max(|ux_échantillon − ux_référence|, |uy_échantillon − uy_référence|)
  / max(|ux_référence|, |uy_référence|, 1e-30)` ; `worst` est le maximum des
  5 témoins (`left_mid`, `right_mid`, `left_bottom`, `right_top`, `center`) et
  le seuil inchangé est `witness_gap_tight: worst <= 1e-10`. Pour
  `left_bottom` (nœud `0`, `(0, -0.5)`), référence/`t1` :
  `ux=-1,0005987914798142e-08`, `uy=-3,569893788572566e-05` ; `t2` :
  `ux=-1,000599706861511e-08`, `uy=-3,569893786351032e-05` ; différences
  `|Δux|=9,153816967469198e-15`, `|Δuy|=2,2215343171809454e-14` ;
  dénominateur dominé par `|uy_réf|=3,569893788572566e-05` ; gap
  **`6,222970342401232e-10 > 1e-10`** (environ `6,22×` le seuil). C'est le
  seul contrôle en échec.
- **Autres écarts (hors `left_bottom` ci-dessus, tous dans le seuil)** :
  témoins `t2` vs référence `left_mid=0`,
  `right_mid=1,6204560375919193e-12`,
  `right_top=1,9496949594254266e-12`,
  `center=4,048681816192543e-12` ; réactions normalisées
  `4,691485989605226e-11 <=1e-10` ; énergie `1,961234608808387e-11 <=1e-10` ;
  travail `9,801696567677546e-12 <=1e-10` ; bilan `4,28985913458746e-15
  <=1e-10` ; écart absolu de résidu vrai `2,962011890610075e-14 <=1e-12` ;
  `all_values_finite=true` ; seuls `witness_gap_tight=false` et
  `failures=["witness_gap_tight"]`. **Aucun autre écart hors seuil.** La cause
  de ce dépassement n'est pas isolée par ce seul rapport.
- **Préflight, verrou et contention** : préflight initial `ny=512` (16 fils)
  disponible effectif `16 357 027 840` octets, requis `1 493 422 256`, marge
  `14 863 605 584` ; préflight build disponible `16 357 277 696`, requis
  `1 207 959 552`, marge `15 149 318 144` ; 8 niveaux cgroup v2 vérifiés,
  contrainte limitante niveau 2 `memory.high`, swap exclu. Essais : référence
  disponible `16 356 507 648`, requis `1 241 764 016`, marge `15 114 743 632`,
  garde `RLIMIT_AS=453 484 896` o ; `t1` disponible `16 581 726 208`, requis
  `1 241 764 016`, marge `15 339 962 192`, garde `453 484 896` o ; `t2`
  disponible `18 536 787 968`, requis `1 258 541 232`, marge `17 278 246 736`,
  garde `461 873 504` o ; délai `1346,628 s` pour les trois. Charge système
  avant/après `[0,74, 0,92, 1,02]` / `[2,38, 1,78, 1,35]`. Preuve de verrou :
  observations avant/après uniquement (`lslocks`, `fuser`) : aucun détenteur de
  `/tmp/catory-heavy.lock` avant et aucun après (`lslocks=NO_HOLDER`,
  `fuser=NO_HOLDER`, sonde `flock` non bloquante libre) ; la détention du verrou
  pendant l'exécution est déduite du code du harnais (acquisition autour de
  chaque processus), non observée en continu ; aucun processus résiduel,
  `0` entrée temporaire privée restante ; **aucune contention supplémentaire
  n'est renseignée**.
- **Portée** : lot strictement documentaire depuis `e0e0e95` ; seuls ce README
  et l'append privé du journal sont ajoutés, sans modification de code, JSON,
  seuil ni autre fichier suivi ; aucun solveur, rejeu, verrou, build, réseau,
  push, publication, VM, dépense, CEA/Gibiane, écriture hors Catory ni
  délégation. Les sections et archives historiques restent intactes.

## Tests et preuves de préparation (`ny<=16` et négatifs uniquement)

Vérification exécutée dans une **archive intégrale privée** (`git archive HEAD`
complété par les fichiers modifiés de `perf/phase5/parallel/`) avant suppression
du dossier temporaire :

1. **Build avant check** sous `run_locked.py --build --timeout 300 --mib 4096` :
   `make -C perf/phase5/parallel all` -> code 0 (`wall_s=1,97`, `rss_MiB=264,7`,
   `available_bytes=16 900 079 616`, `required_bytes=1 207 959 552`,
   `lock_released_after_reap=true`).
2. **Check et lint après build** sous `run_locked.py --build --timeout 300 --mib 4096` :
   `make -C perf/phase5/parallel check check-profile check-reference` -> code 0,
   `ok: check` et `ok: 0 lint findings` sur `p5parallel`, `p5profile` et `p5scale`.
   Empreintes des trois sources générées et trois binaires identiques entre
   l'archive et le worktree.
3. **Suite de tests sans résolution `>16`** (23/23 tests `OK`, 0 sauté, 0 échec) :
   `BuildAndProvenance` (3), `SmallMeshesAndThreshold` (4, `ny=2..16`),
   `Refusals` (2, refus `514`/`516` et non-convergence `<=16`),
   `ComparisonDiagnostics` (1), `PreflightGuardsAndSignals` (5, préflight `512`
   autorisé, `514`/`516` refusés, signaux et contention `>10,2 s` sur verrou
   privé), `SavedReports` (3, archives `ny=128` et `ny=256` préservées intactes),
   `Tier512Preparation` (5 : cohérence plafonds `512` et rejet `514` sur les 3
   binaires + `scale-ref dry 512`, monotonicité `case_timeout`, validation
   analytique finie `<=5e-3` dès `512` + rejet `>5e-3`/NaN/Inf/résidu/réactions/
   bilan, arrêt au premier échec avec conservation des résultats partiels à `512`
   sans calcul lourd, campagne réelle bout en bout `ny=8` à 1/2/4 fils).
   `Ny128Comparison` n'a pas été exécutée dans ce lot de préparation pour
   respecter strictement l'interdiction de toute résolution `>16` ; elle l'a été
   dans la régression ultérieure `fb85933` sous plafond `ny<=512` (section
   dédiée), sans campagne `ny=512`.

Preuves observées de sécurité et reprise :

```sh
python3 -m unittest perf.phase5.parallel.test_parallel.PreflightGuardsAndSignals -v
# Ran 5 tests ... OK ; contention proof: external_holder_s>=10.2
# signal_case_s=0.059 witness=intact
python3 -m unittest \
  perf.phase5.parallel.test_parallel.PreflightGuardsAndSignals.test_signal_bursts_timeout_launch_and_late_exit_private_lock -v
# 1 test OK ; late-normal/late-burst: signum=15 launches=1
# child_alive=False grandchild_alive=False, témoin extérieur intact, verrou privé libre
python3 -m unittest \
  perf.phase5.parallel.test_parallel.PreflightGuardsAndSignals.test_signal_after_cleanup_flag_points_and_external_untraced_private_lock -v
# 1 test OK ; cleanup-after-flag/masked/killloop/restore simples et rafales,
# signum=15 (ou SIGHUP en rafale masquée) launches=1, aucun survivant, témoin intact
# externe non tracé: ≥4 propagations, 0 absorbé
```

Le test de contention tient un verrou extérieur temporaire pendant 10,5 s dans
un chemin privé (jamais `/tmp/catory-heavy.lock`) ; le cas mixte SIGTERM/SIGINT/
SIGHUP sur verrou privé s'achève en 0,059 s et le témoin extérieur reste
intact au-delà de 10 s. L'injection `late-normal` déclenche SIGTERM par trace
juste avant `cleanup_active = True` dans la fenêtre de sortie normale : le
nettoyage et la récolte du petit-enfant précèdent la propagation
`SignalExit(15)`, un seul des trois lancements est exécuté, aucun descendant
ne survit à la libération du verrou privé et le témoin extérieur reste intact ;
`late-burst` ajoute SIGINT/SIGHUP sans récidive. La régression post-drapeau
échantillonne `after-flag`, la fenêtre masquée, la boucle de `SIGKILL` et la
restauration des gestionnaires, en simple et en rafale, et un signaleur externe
non tracé envoie SIGTERM après récolte du chef alors que le descendant
d'arrière-plan est encore dans le groupe : aucun signal n'est absorbé, un seul
lancement survient, aucun descendant ne survit avant libération du verrou privé
et le témoin extérieur reste intact.

### Reprise ciblée après revue (sans solveur, verrous privés)

Les tests d'injection ciblés suivants ont été exécutés sans solveur ni build,
sous verrou privé temporaire :
`test_sigterm_between_t16_end_and_save_preserves_t16_and_code143` (SIGTERM
entre fin `t16` et sauvegarde : `t16` conservé, `status=completed`,
`completed=true`, `interrupted_signal=15`, `passed=false`, code CLI `143`),
`test_malformed_timing_residual_is_bounded_parsing_error_without_solver`
(`1e--5` sur le résidu timing : `HarnessError` `stage=parsing`, flux bruts
bornés `<=8192` o, `t2` en échec et `t1` conservé), et
`SavedReports.test_ny128_future_regression_fingerprints_match_intact_archive`.
Les non-régressions ciblées des signaux, sauvegardes, parsing et SHA sous
verrou ont également réussi ; lors de cette reprise ciblée, `Ny128Comparison`
n'a pas été lancée et aucune résolution `ny>16` n'a eu lieu. La régression
ultérieure `fb85933` a exécuté `Ny128Comparison` et `ny=128` sous plafond
`ny<=512` (section dédiée), mais toujours aucune campagne `ny=512` à cette
date de préparation (voir le résultat unique ci-dessus).

## SHA-256 principaux

| élément | SHA-256 |
| --- | --- |
| `reference/scale/gen_scale.py` (`2c2c4fea9`) | `2a31c0e890f7da9ec1b85d46e5cc9272e1d47e82f80a6bf9de188deebf3973f9` |
| `reference/scale/src/command_tail.blood` | `c308ba979b01f2aff53a55e3d1aa734e5e98f0d05a83a71a1c184c62d7ade733` |
| `reference/scale/scale_preflight.py` | `41d2024389f5bdfd1e31663a9aa1a93331da7b8c572a59ba9fccf5f605b79770` |
| `reference/pcg/main.blood` | `5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025` |
| `Makefile` | `69cdb8e2d3352779b8943b89923e0e40a69b70696009949bb51dbcac741ff35f` |
| `gen_parallel.py` | `70bf65ae16987aab4b73e6b420ec48d88e322b1d96bdfe364023cc9349dabd1b` |
| `src/parallel_tail.blood` | `4054066d0524e5db0ec651149ae235bc2536b9197fa8b8384cf949a968ca11c7` |
| `src/profile_tail.blood` | `ab72b985fdc8aec42ebdab1e543d5138478eafdb4f7016c6cad4ef0c83b2e380` |
| `parallel_common.py` | `ea3c851117c380608ef8e29114ba210f71614a5c9183a89d77fefc17fc21a6d5` |
| `parallel_common.py` (historique provenance `ny256-parallel-traced.json`, non livré) | `f573b7a2693cae47f738159dbd45ba86b12c41d51e2d14d9441461d93bec5d61` |
| `parallel_preflight.py` | `b2adce88f733f146c613c631b1af08ba47e878550fa5e589118c7f450eea1763` |
| `run_locked.py` | `1cb02504c9c757721a017c9a786bcecdb66ec391a3449572c74e7252fb614195` |
| `bench_parallel.py` | `d816658b62ce4c2a94699a34219a115bf7678cd63e9932878e61cd187970aa92` |
| `bench_parallel.py` (historique provenance `ny256-parallel-traced.json`, non livré) | `722e0005d6b223edb96104bbffa9f1c70f39d24cfde8d2a9dcc8f09f88226ed0` |
| `profile_seq.py` | `c994026d54f16b95dfc985c32f0e0779b3bbbcdc443275d0a4eeac8d6b2e138f` |
| `test_parallel.py` (fichier livré) | `23ae3b372a5834461687116d0dcb2898ed5b95c0b2d8499f055a10326db75eec` |
| `test_parallel.py` (historique dans la provenance `ny128-parallel-traced.json`, non livré) | `a3f247a00b35f7aef56eefb3c8e9467fd78a2f526b3df97dc8ed7f08a759ad79` |
| `test_parallel.py` (état mesuré dans la provenance `ny256-parallel-traced.json`) | `d796ecd84c23d463d509031ea637712e5769af3054c9aaed4ec634c66f5ba817` |
| `results/ny128-profile-traced.json` (archive préservée) | `21cecd301e8a9fa6d2af49e58d9943c2600ca774ce4cb1f3e1a069e9852eec80` |
| `results/ny128-parallel-traced.json` (archive préservée) | `d7809f9c2441233f256b29a008111027df5cec80ff3d52cc5e9c17c61ecb7e67` |
| `results/ny128-profile.json` (historique, chemins retirés) | `a2a4c2482bbe70074bad575e77cc5033aac08a318fc2aa95b29e3d91e8265281` |
| `results/ny128-parallel.json` (historique intact) | `355bceefdb79316c81106759d0757685f73e4b805ba9e2ef02257be0243c6248` |
| `results/ny256-parallel-traced.json` (archive préservée, binaires `ny<=256`) | `71b50c4b602cf1b9a7e6dad6edf34256f2948302449115e4dce34b73953c9414` |
| `results/ny128-regression-512-cap.json` (régression `ny<=512`, `f4ea1ea`/`fb85933`) | `0c8eb1badcf767982311d2ee3b45d06f46c675a36a96607b988bc5a5e887f8b5` |
| `results/ny512-parallel-traced.json` (campagne unique arrêtée à `t2`, négatif `e0e0e95`) | `5700ee41b2be45d7cebcdecd44772ea0a5a9be727dc876c25c0a05863cd58ce5` |
| source généré `p5parallel` (`ny<=512`) | `8633e5970a413633f90b5669065dc6a2f6190295b17541fc72ad06d6056b6bc4` |
| source généré `p5profile` (`ny<=512`) | `d09a6225aba69b94857d980616b64d3b28c888a7492954bd0c6dd74c83f10dd0` |
| source généré référence `p5scale` (`ny<=512`) | `7441a0ad65109b4549d80324d48a058d8835b5d4dc1964d43c06a3f5e7059014` |
| source généré référence `p5scale` épinglé (`ny<=256`, vérifié avant extension) | `a99f1508c446f72f1e6afffaddde47c90ec828ad89a6cb15d0794a3679fb7624` |
| binaire `build/parallel` (`ny<=512`) | `852a1527dcebea77dac13200bdc7466b821ba8977bd460eea8bc5db7aec2f442` |
| binaire `build/profile/profile` (`ny<=512`) | `614ea4c80b7de49a5d49e3930b4570deae6391836a6dabd748e88af3d0461485` |
| binaire référence `build/scale-ref` (`ny<=512`) | `f05c72ad2db851a653392ae86d86c9c67c96cfbe0909e9427f61a5d95d62d85b` |

Les binaires et sources générés restent dans `build/` ignoré par Git et se
reconstruisent à partir des instantanés `reference/` épinglés.

## Fichiers publiables (hors `build/` et `__pycache__/`)

- `perf/phase5/parallel/.gitignore`, `Makefile`, `workspace.blood`
- `perf/phase5/parallel/README.md`
- `perf/phase5/parallel/gen_parallel.py`, `parallel_common.py`,
  `parallel_preflight.py`, `run_locked.py`
- `perf/phase5/parallel/profile_seq.py`, `bench_parallel.py`, `test_parallel.py`
- `perf/phase5/parallel/src/package.blood`, `src/parallel_tail.blood`,
  `src/profile_tail.blood`
- `perf/phase5/parallel/reference/pcg/main.blood`
- `perf/phase5/parallel/reference/scale/gen_scale.py`,
  `reference/scale/scale_preflight.py`,
  `reference/scale/src/command_tail.blood`,
  `reference/scale/src/package.blood`
- `perf/phase5/parallel/results/ny128-profile-traced.json`,
  `results/ny128-parallel-traced.json` (archives préservées)
- `perf/phase5/parallel/results/ny128-profile.json`,
  `results/ny128-parallel.json` (historiques conservés distincts)
- `perf/phase5/parallel/results/ny256-parallel-traced.json` (rapport distinct)
- `perf/phase5/parallel/results/ny128-regression-512-cap.json` (régression
  `ny=128` sous plafond `ny<=512`)
- `perf/phase5/parallel/results/ny512-parallel-traced.json` (campagne unique
  `ny=512` arrêtée à `t2`, résultat négatif)

Aucun journal privé, chemin temporaire, secret ou résultat d'autre projet n'est
inclus ; `GOAL.md` et les sorties de build restent exclus.

## Fichiers exactement suivis par Git dans `perf/phase5/parallel/`

Commande de vérification : `git ls-files perf/phase5/parallel/` (26 fichiers après ce lot) :

```
perf/phase5/parallel/.gitignore
perf/phase5/parallel/Makefile
perf/phase5/parallel/README.md
perf/phase5/parallel/bench_parallel.py
perf/phase5/parallel/gen_parallel.py
perf/phase5/parallel/parallel_common.py
perf/phase5/parallel/parallel_preflight.py
perf/phase5/parallel/profile_seq.py
perf/phase5/parallel/reference/pcg/main.blood
perf/phase5/parallel/reference/scale/gen_scale.py
perf/phase5/parallel/reference/scale/scale_preflight.py
perf/phase5/parallel/reference/scale/src/command_tail.blood
perf/phase5/parallel/reference/scale/src/package.blood
perf/phase5/parallel/results/ny128-parallel-traced.json
perf/phase5/parallel/results/ny128-parallel.json
perf/phase5/parallel/results/ny128-profile-traced.json
perf/phase5/parallel/results/ny128-profile.json
perf/phase5/parallel/results/ny128-regression-512-cap.json
perf/phase5/parallel/results/ny256-parallel-traced.json
perf/phase5/parallel/results/ny512-parallel-traced.json
perf/phase5/parallel/run_locked.py
perf/phase5/parallel/src/package.blood
perf/phase5/parallel/src/parallel_tail.blood
perf/phase5/parallel/src/profile_tail.blood
perf/phase5/parallel/test_parallel.py
perf/phase5/parallel/workspace.blood
```

## Limites

- **Palier `ny=512` : campagne unique arrêtée à `t2`, résultat négatif** :
  après la préparation (aucune résolution `>16` ni campagne `ny=512` dans ces
  lots) et la régression `ny=128` `fb85933` sous plafond `ny<=512`, une seule
  campagne `ny=512` a été exécutée (`e0e0e95`, rapport `5700ee41…`, section
  dédiée) : `rc=1`, `partial_failed`, échec `witness_gap_tight` à `t2`
  (`left_bottom`, `6,222970342401232e-10 > 1e-10`), arrêt immédiat, `t4`/`t8`/
  `t16` absents, aucune relance, cause non isolée, aucune répétabilité ni
  accélération validée. Aucune projection 10M n'est lancée ici. Le plafond
  `ny<=512` (`1 051 650` DDL) est appliqué et testé en refus (`514`, `516`,
  etc.) par les trois binaires, le préflight et la campagne.
- La régression `ny=128` (`fb85933`, harnais `f4ea1ea`) sous plafond `ny<=512`
  a été exécutée après la préparation : `Ny128Comparison` OK, rapport conforme
  aux empreintes de l'archive. Elle ne constitue ni une campagne `ny=512`, ni
  une mesure multi-tours (`repeat=1`, répétabilité non prouvée) ; les archives
  `ny=128` et `ny=256` restent intactes et distinctes.
- **Signaux SIGTERM** : les fenêtres testées conservent la sortie achevée et
  inscrivent le signal, mais un signal pendant le parsing ou entre variantes
  peut omettre le dernier essai et le JSON peut rester `in_progress` ou
  `passed=true` après `t16` malgré le code 143 ; exiger rc 0 + `completed=true`
  + `passed=true` + `interrupted_signal` nul.
- À `ny<=256`, la sortie 1 fil (somme séquentielle brute) et 2..16 fils
  (blocs fixes) diffèrent de quelques `1e-11` en témoins tout en restant dans
  les tolérances inchangées ; le déterminisme bit à bit n'est démontré que là
  où des répétitions ont eu lieu (`ny=128`, `--repeat 3`), pas à `ny=256`
  (`repeat=1`) ni à `ny=512`. À `ny=512`, l'unique essai `t2` dépasse le seuil
  témoin (`left_bottom`, `6,222970342401232e-10 > 1e-10`) et aucun déterminisme
  n'est démontré. À `ny=256` la reprise fait différer le compteur d'itérations
  (6242 contre 6241) : il est diagnostique entre ordres de sommation,
  strictement égal entre 1 fil et la référence.
- Machine partagée (8 cœurs physiques / 16 logiques) ; la charge système et
  d'autres agents peut affecter les temps ; la campagne `ny=256` est un seul
  essai par configuration dans l'ordre fixé, sans médiane multi-tours.
- La stagnation est bornée par construction (16 passes, 2 passes sans
  amélioration) et la trace est validée ; aucun cas naturel `<=256` ne l'a
  déclenchée dans ces campagnes. À `ny=256`, une reprise naturelle d'une passe
  (6240+2 ou 6239+2 itérations) est observée et tracée (`restart` puis `accept`).
