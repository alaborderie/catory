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
  source généré exact de `scale/` (`a99f1508…`) puis réutilise son cœur solveur
  (charges, Jacobi, préparation, stencil séquentiel) sous le namespace demandé.
  Le générateur vérifie et conserve le plafond strict `MAX_NY=256` (et le message
  `[2, 256]`) pour `p5parallel` et `p5profile` ; seule la queue
  `src/parallel_tail.blood` est ajoutée au binaire parallèle. Le même générateur
  produit le profileur séquentiel (`p5profile`) et le binaire de référence
  `p5scale` épinglé (SHA binaire `da8b7856…`).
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
- **Aucun calcul au-delà de `ny=256`** : le générateur des binaires parallèle et
  profil, le préflight (`COMPUTE_MAX_NY=256`, `dofs<=350000`), le pilote de
  campagne et les tests refusent `ny>256` (par exemple `258` et `260`), en plus
  du refus des entrées invalides.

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
  dernière ligne utile.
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
  make -C perf/phase5/parallel check check-profile
python3 -I perf/phase5/parallel/profile_seq.py --ny 128 \
  --out perf/phase5/parallel/results/ny128-profile-traced.json
python3 -I perf/phase5/parallel/bench_parallel.py --ny 128 --repeat 3 \
  --out perf/phase5/parallel/results/ny128-parallel-traced.json
python3 -I perf/phase5/parallel/bench_parallel.py --ny 256 --repeat 1 \
  --threads 1 2 4 8 16 \
  --out perf/phase5/parallel/results/ny256-parallel-traced.json
python3 -m unittest discover -s perf/phase5/parallel -v
```

`--out` refuse d'écraser un rapport existant ; utiliser un chemin neuf pour
rejouer. Les mesures de ce lot sont bornées à `ny<=256` ; aucun calcul au-delà.
Les tests ne sont pas enveloppés dans un `flock` externe : le code prend
lui-même le verrou partagé autour de chaque processus lourd, et les tests
légers de signaux utilisent un verrou privé temporaire.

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

## Tests

`python3 -m unittest discover -s perf/phase5/parallel -v` : **19/19 tests OK**
(≈32–47 s selon charge, ≥60 s avec la preuve de contention de 10,5 s). Couvrent :
provenance épinglée `2c2c4fea9` et refus de mutation des sources PCG et de la
queue scale ; génération conforme des sources `p5parallel`/`p5profile`/
référence avec plafond `ny<=256`, `bnorm = norm(r)` exact dans le profileur,
passes bornées 16, stagnation et résidu compensé ; parsing strict de la trace
des passes et rejet des traces mal formées ou non acceptées ; petits maillages
`2,4,8,16` comparés à la référence séquentielle ; seuil séquentiel à 4/16
fils ; mode `witness` ; parallèle forcé `8,16` vers `scale` avec SHA uniques
par nombre de fils ; `ny=128` parallèle 2/4 fils vs référence (écarts <=
tolérances, même SHA entre 2 et 4) et 1 fil exact ; compteur d'itérations
diagnostic seulement pour les ordres de sommation après reprise, égalité
stricte 1 fil vs référence, rejet explicite de NaN (témoins, coordonnées
`x_m`/`y_m`, résidu rapporté et résidu vrai, ratio d'énergie, réactions,
bilan), tolérances inchangées sur garde de dérive ; refus arguments, environnement invalide
(`CATORY_THREADS`/`CATORY_PARALLEL_MIN`), plafonds `ny=258`/`260`,
non-convergence séquentielle et parallèle avec trace `status=not_converged` ;
préflight ancêtres cgroup, swap exclu, budget piles/workspace, gardes
`RLIMIT_AS` croissantes, `ny=256` autorisé ; nettoyage groupe sur timeout et
sortie normale ; rafales mixtes SIGTERM/SIGINT/SIGHUP, timeout et fenêtre de
lancement, injection ciblée de SIGTERM au premier de trois lancements à
l'ancien point de fuite après sortie normale (propagation `SignalExit`,
lancement unique, arrêt et récolte de l'enfant et du petit-enfant avant
libération du verrou privé, témoin extérieur intact, rafale sans récidive) ;
injection ciblée SIGTERM simple et rafale aux points post-drapeau
`after-flag`, fenêtre masquée, boucle de `SIGKILL` et restauration des
gestionnaires (SIGHUP possible en rafale masquée, un seul lancement, aucun
survivant avant déverrouillage, témoin intact) et SIGTERM externe non tracé
pendant le nettoyage après récolte du chef avec descendant d'arrière-plan
encore présent (plusieurs essais, aucun signal absorbé, propagation avant
lancement suivant) ; preuve sous contention simulée >10 s d'un verrou extérieur,
témoin extérieur intact, sans bloquer le verrou partagé ; rapports archivés
`ny=128` distincts avec empreinte historique `test_parallel.py` `a3f247a0…`,
rapport `ny=256` conforme aux binaires livrés, et rapports historiques
distincts nettoyés de leurs chemins temporaires.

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

## SHA-256 principaux

| élément | SHA-256 |
| --- | --- |
| `reference/scale/gen_scale.py` (`2c2c4fea9`) | `2a31c0e890f7da9ec1b85d46e5cc9272e1d47e82f80a6bf9de188deebf3973f9` |
| `reference/scale/src/command_tail.blood` | `c308ba979b01f2aff53a55e3d1aa734e5e98f0d05a83a71a1c184c62d7ade733` |
| `reference/scale/scale_preflight.py` | `41d2024389f5bdfd1e31663a9aa1a93331da7b8c572a59ba9fccf5f605b79770` |
| `reference/pcg/main.blood` | `5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025` |
| `gen_parallel.py` | `9d668ad3728b7957c63ebc104b1e4804cf43cf402a05a971c2e30288bc966d5d` |
| `src/parallel_tail.blood` | `4054066d0524e5db0ec651149ae235bc2536b9197fa8b8384cf949a968ca11c7` |
| `src/profile_tail.blood` | `ab72b985fdc8aec42ebdab1e543d5138478eafdb4f7016c6cad4ef0c83b2e380` |
| `parallel_common.py` | `ea3c851117c380608ef8e29114ba210f71614a5c9183a89d77fefc17fc21a6d5` |
| `parallel_common.py` (historique provenance `ny256-parallel-traced.json`, non livré) | `f573b7a2693cae47f738159dbd45ba86b12c41d51e2d14d9441461d93bec5d61` |
| `parallel_preflight.py` | `b05ec9c75e84787623c02e4a0468efddfe0c821fcba577c4f3df1b2d11fc8b04` |
| `run_locked.py` | `1cb02504c9c757721a017c9a786bcecdb66ec391a3449572c74e7252fb614195` |
| `bench_parallel.py` | `341619c7a5453f4618af13df7348be48d6e5ee7b6a757a8ae7b87a816edf5445` |
| `bench_parallel.py` (historique provenance `ny256-parallel-traced.json`, non livré) | `722e0005d6b223edb96104bbffa9f1c70f39d24cfde8d2a9dcc8f09f88226ed0` |
| `profile_seq.py` | `a5e2448f28f1d27d97001d477aff5d994b19e82d8149d4ebbbe8face0d435b75` |
| `test_parallel.py` (fichier livré) | `79b6010c32b24e359d336c3ca3e2bbd343c6d5b2b38fa48c63e631fe4dbb45a2` |
| `test_parallel.py` (historique dans la provenance `ny128-parallel-traced.json`, non livré) | `a3f247a00b35f7aef56eefb3c8e9467fd78a2f526b3df97dc8ed7f08a759ad79` |
| `test_parallel.py` (état mesuré dans la provenance `ny256-parallel-traced.json`, puis durci sans changer binaire ni protocole) | `d796ecd84c23d463d509031ea637712e5769af3054c9aaed4ec634c66f5ba817` |
| `results/ny128-profile-traced.json` (archive préservée) | `21cecd301e8a9fa6d2af49e58d9943c2600ca774ce4cb1f3e1a069e9852eec80` |
| `results/ny128-parallel-traced.json` (archive préservée) | `d7809f9c2441233f256b29a008111027df5cec80ff3d52cc5e9c17c61ecb7e67` |
| `results/ny128-profile.json` (historique, chemins retirés) | `a2a4c2482bbe70074bad575e77cc5033aac08a318fc2aa95b29e3d91e8265281` |
| `results/ny128-parallel.json` (historique intact) | `355bceefdb79316c81106759d0757685f73e4b805ba9e2ef02257be0243c6248` |
| `results/ny256-parallel-traced.json` (rapport distinct préservé, aucune nouvelle campagne) | `71b50c4b602cf1b9a7e6dad6edf34256f2948302449115e4dce34b73953c9414` |
| source généré `p5parallel` | `29259b669235c3269f1291da8928fec2c0e70aaf1519f5cc3e9a3903c219c494` |
| source généré `p5profile` | `66d3b940aee03758d9c602d0dad6c55ef9719d57a033fa2d4e6f970cdd7c6128` |
| source généré référence `p5scale` | `a99f1508c446f72f1e6afffaddde47c90ec828ad89a6cb15d0794a3679fb7624` |
| binaire `build/parallel` | `26b23d6eff5df540afa2d39d579e8091123bee1d19fe4ca4933787d8e1a76349` |
| binaire `build/profile/profile` | `b76ac098619722d3f714d391d1d595feb6747920008cc4538549bb2be6b963a1` |
| binaire référence `build/scale-ref` | `da8b785695a2e594b9ef1a096be2f0fe2737448a640b56a98bf40739a3ec6ea5` |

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

Aucun journal privé, chemin temporaire, secret ou résultat d'autre projet n'est
inclus ; `GOAL.md` et les sorties de build restent exclus.

## Fichiers exactement suivis par Git dans `perf/phase5/parallel/`

Commande de vérification : `git ls-files perf/phase5/parallel/` (24 fichiers après ce lot) :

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
perf/phase5/parallel/results/ny256-parallel-traced.json
perf/phase5/parallel/run_locked.py
perf/phase5/parallel/src/package.blood
perf/phase5/parallel/src/parallel_tail.blood
perf/phase5/parallel/src/profile_tail.blood
perf/phase5/parallel/test_parallel.py
perf/phase5/parallel/workspace.blood
```

## Limites

- Mesures limitées à `ny<=256` pour ce lot parallèle ; aucun calcul au-delà,
  aucune projection 10M exécutée ici. Le plafond est refusé par le binaire, le
  préflight et la campagne (`258`, `260`, etc.).
- La sortie 1 fil (somme séquentielle brute) et 2..16 fils (blocs fixes)
  diffèrent de quelques `1e-11` en témoins tout en restant dans les tolérances
  inchangées ; chaque famille est déterministe bit à bit. À `ny=256` la reprise
  fait différer le compteur d'itérations (6242 contre 6241) : il est
  diagnostique entre ordres de sommation, strictement égal entre 1 fil et la
  référence.
- Machine partagée (8 cœurs physiques / 16 logiques) ; la charge système et
  d'autres agents peut affecter les temps ; la campagne `ny=256` est un seul
  essai par configuration dans l'ordre fixé, sans médiane multi-tours.
- La stagnation est bornée par construction (16 passes, 2 passes sans
  amélioration) et la trace est validée ; aucun cas naturel `<=256` ne l'a
  déclenchée dans ces campagnes. À `ny=256`, une reprise naturelle d'une passe
  (6240+2 ou 6239+2 itérations) est observée et tracée (`restart` puis `accept`).
