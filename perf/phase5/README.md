# Phase 5 — jalon 1 : profilage de la flexion linéaire existante

Ce lot est un **harnais de profilage exécutable**, pas une optimisation. Il mesure le
solveur `plane` linéaire Blood existant sur un petit cas de flexion pure déjà validé
(`plane/validation/bending.py`), avant toute modification des solveurs.

## Provenance épinglée par campagne

Deux campagnes sont enregistrées avec une identité explicite, chacune fixée par
son commit et le SHA-256 exact de ses 38 sources solveur (`workspace.blood`,
`fem/*.blood`, `plane/src/*.blood`) :

- `70f71081` : commit `70f71081ead7d1f41baf301ea0a03adeca582290`, sources
  SHA-256 `7192d8b46245eaf1472a5477cfcc1f22353d6d2a8c4e37845175048fea7e2c13`,
  binaire SHA-256 `4384e3fd6d284709acc95258c0b073b1a10bc3528ffac291b27b2269ddbb8fb0`
  (campagne historique `results/bending-ny128-70f71081.json`).
- `ba421d34` : commit `ba421d3436cfcd2541d3f28d42e6e649d7deff66`, sources
  SHA-256 `12a6dd34fcb960c752f5c2b56359730d6dda3d1d5d653b7c2080aca1715cda37`,
  binaire reconstruit proprement dans une copie temporaire isolée
  `git archive ba421d34` SHA-256
  `fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b`
  (campagne `results/bending-ny128-ba421d34.json`).

Le harnais accepte une campagne explicite (`--campaign 70f71081` ou
`--campaign ba421d34`, sinon identité déduite de l'empreinte exacte des sources)
et refuse toute autre empreinte, toute incohérence campagne/sources et toute
mutation. Dans une copie sans Git, dans un dépôt Git simulé sans l'objet de
commit de la campagne ou dans une copie intacte non suivie placée dans un dépôt
Git parent, le harnais accepte les sources dont le SHA-256 correspond exactement
à la campagne (`hash_only_no_git` ou `hash_only_commit_unavailable`). Seul le
dépôt dont la racine effective (`git rev-parse --show-toplevel`) est le
répertoire du harnais est interrogé : une copie dans un dépôt parent est
signalée par `git_parent_repository=true`, traitée comme sans dépôt propre
(`hash_only_no_git`) et acceptée par empreinte ; une mutation réelle du dépôt
propre reste refusée (fichier supplémentaire sous les chemins suivis à empreinte
inchangée : `mutation_git_worktree` ; contenu de source modifié :
`divergence_sources_hash`). Le rapport distingue le contrôle par l'objet Git
contre le commit de la campagne (`hash_and_commit_match`), l'historique absent
(`hash_only_commit_unavailable`), l'absence de dépôt propre
(`hash_only_no_git`) et les divergences. Les tests couvrent les deux versions
hors Git, sans objet privé, avec refus des mutations et des incohérences de
campagne.

Chaque binaire est construit avec Blood `0.0.22 (#22a8a91f, store vintage
#97d9c993)`. La reconstruction propre de `ba421d34` a été faite dans la copie
temporaire isolée, sous un seul `flock /tmp/catory-heavy.lock` avec le préflight
mémoire strict sous ce verrou (aucun double verrou), et redonne exactement
`fcf858a4…`. L'empreinte du binaire identifie le binaire observé mais **ne
prouve pas seule sa filiation** aux sources (un binaire tiers de même empreinte
ou une reconstruction non reproductible ne sont pas exclus par ce seul champ).
Pour rejouer une reconstruction propre, supprimer le binaire, reconstruire sous
verrou avec préflight sous le même verrou puis comparer l'empreinte :
```sh
flock /tmp/catory-heavy.lock bash -c 'set -e; python3 -I -c "import sys; sys.path.insert(0, \"perf/phase5\"); import bench; bench.preflight_memory(128)"; make -C plane clean; make -C plane plane'
sha256sum plane/build/plane
```

Le rapport JSON d'une nouvelle campagne contient aussi `campaign`,
`campaign_commit`, `campaign_solver_sources_sha256`,
`campaign_solver_binary_sha256`, `solver_binary_matches_campaign`,
`solver_sources_hash_matches_campaign`, `harness_sha256`, `measured_head_commit`,
`git_available`, `git_parent_repository`, `pinned_base_commit_available`, les
empreintes des sources et du binaire, `solver_sources_match_pinned_base`, le
statut de vérification des sources (`solver_sources_verification`,
`solver_sources_verified`) et les contrôles Git disponibles. Le résultat
historique conservé `results/bending-ny128-70f71081.json` n'est pas réécrit : il
garde son SHA-256 `23c13c154116f65896759154e6f03d806a013c55ca1a2402bd5427b5db0a1340`,
l'empreinte du harnais qui l'a produit et ne contient pas les champs ajoutés
depuis (`campaign`, `git_available`, `git_parent_repository`,
`pinned_base_commit_available`, `solver_sources_verification`,
`solver_sources_verified`, `solver_binary_matches_campaign`).

Deux vérifications distinctes :

- **Intégrité des données archivées** : le JSON historique est vérifié sur le fichier
  archivé lui-même (SHA-256 figé, schéma, témoin vérifié, provenance enregistrée),
  sans lire les sources courantes. Une dérive des sources courantes ne l'invalide pas.
- **Compatibilité des sources courantes** : garde stricte de
  `validate_solver_provenance` (`solver_sources_verified=true`), requise uniquement
  pour lancer une nouvelle mesure ; elle exige que les sources courantes correspondent
  à l'empreinte épinglée et refuse toute mutation ou divergence.

## Cas, témoin et méthode

- Cas : flexion pure T3 en contraintes planes, `ny=128` (`nx=256`, 33 153 nœuds,
  65 536 éléments, 66 306 DDL dont 66 303 libres, 3 appuis). Petit cas sûr
  (quelques secondes, ~39 Mio historiques), analytique, et doté de 17 blocs de
  réduction de 4 096 DDL : les demandes 1/2/4/8/16 fils donnent des tâches réelles
  distinctes 1/2/4/8/16 sans forcer le seuil par défaut
  (`CATORY_PARALLEL_MIN=50000`).
- Témoin séquentiel : configuration `CATORY_THREADS=1`, `BLOOD_THREADS=1`
  (`tasks=1` vérifié sur les 3 répétitions), sortie relue et contrôlée par
  `bending.read_output` + `bending.evaluate` : déplacement imposé exact, résidu
  relatif recalculé, bilans force/moment, contrainte/déplacement, énergie sous la
  solution exacte. L'échec du témoin fait échouer le harnais.
- Résolutions complètes : processus séparés `/usr/bin/time -f "%e %U %S %M"`,
  environnement nettoyé de `CATORY_*`/`BLOOD_*`, puis
  `CATORY_THREADS=BLOOD_THREADS=t`, `CATORY_PARALLEL_MIN=50000`,
  `CATORY_TIMING=1`. Trois répétitions par configuration, dans l'ordre croissant
  1/2/4/8/16 à chaque tour ; les temps de phase viennent de la ligne `timing`
  du binaire, le RSS pic de GNU time. Les sorties stdout/stderr sont redirigées
  et lues de façon bornée.
- Écarts de solution : SHA-256 de chaque sortie, identité octet par octet entre
  tours et fils, et écart relatif maximal au témoin (`displacement`, `reaction`,
  `stress`) calculé indépendamment par le harnais.
- Verrou : chaque processus solveur lourd prend un `flock(LOCK_EX)` exclusif sur
  `/tmp/catory-heavy.lock` ; la construction du binaire a été faite avec
  `flock /tmp/catory-heavy.lock make -C plane plane`. Le préflight mémoire est
  refait sous ce verrou avant chaque résolution.

## Préflight mémoire strict et plafonds du parseur

- Lecture de `/proc/meminfo` (`MemTotal`, `MemAvailable`). Lecture du chemin
  cgroup v2 réel dans `/proc/self/cgroup` puis parcours de **tous** les ancêtres,
  y compris la racine du montage cgroup lorsqu'elle expose l'interface mémoire
  (cas d'un conteneur limité à la racine du montage) : pour chaque niveau,
  `memory.high - memory.current` et `memory.max - memory.current`. Une racine de
  montage réellement sans interface mémoire (les trois fichiers absents) est
  ignorée et signalée par `mount_root_memory_interface=false` ; une interface
  partielle (par exemple `memory.max` sans `memory.high` ou `memory.current`),
  absente à un niveau non racine ou mal formée est refusée. Disponible effectif =
  minimum entre `MemAvailable` et toutes les marges cgroup réelles. **Le swap
  n'est jamais compté** (`swap_excluded=true`, `swap.current` seulement
  enregistré).
- Estimation conservative du pic : `16 Mio + 2 Kio * dofs` ; marge exigée :
  `2 * estimation + 2 Gio`. Refus si le disponible effectif est inférieur, ou si
  une donnée hôte/cgroup est absente ou ambiguë.
- Limite du jalon 1 : refus avant écriture de tout cas `ny > 128` ou
  `> 70 000` DDL (aucune montée en charge, aucun 10M). Cette limite du harnais
  est distincte des plafonds du parseur : `ny=256` (131 841 nœuds,
  262 144 éléments) serait possible côté parseur mais reste refusé par le
  harnais.
- Plafonds du parseur : `plane/src/input.blood:3-4` fixe
  `MAX_NODES=1000000` et `MAX_ELEMENTS=2000000` ; lignes 262-274 elles-mêmes
  contrôlent le dépassement et l'identifiant séquentiel ; `plane/src/main.blood:139`
  passe toujours par `parse(text)?`. `bending.write_model` (`plane/validation/bending.py:117-126`)
  numérote nœuds et éléments à partir de 1 : le chemin de flexion intégrée ne
  contourne donc pas ces plafonds. `ny=128` reste très loin en dessous
  (33 153 nœuds, 65 536 éléments). Le plus grand `ny` pair admis par les deux
  plafonds du parseur est `ny=706` (998 991 nœuds, 1 993 744 éléments) ;
  `ny=708` les dépasse tous les deux (1 004 653 nœuds, 2 005 056 éléments).
  Le harnais refuse aussi explicitement les cas dépassant ces plafonds (par
  exemple `ny=1000` : 2 003 001 nœuds, 4 000 000 éléments) sans générer de
  modèle.

## Campagne historique `70f71081` (28 décembre 2026)

3 répétitions complètes par configuration dans
l'ordre 1/2/4/8/16, sur la machine partagée (charge moyenne 1 min 10,3 avant et
9,6 après ; charge par essai 3,2 à 8,8). Préflight accepté : `MemAvailable`
18 505 482 240 octets ; contrainte cgroup limitante `memory.high` de l'ancêtre
de niveau 2, marge 15 016 591 360 octets (minimum 14 900 477 952 sur les
15 re-vérifications sous verrou) ; exigence 2 452 627 456 octets ; swap exclu.

| fils | tâches | assemblage s | résolution s | total s | mural s [min, max] | rapport médian mural | rapport médian résolution | CPU s | RSS pic Mio |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 0,0458 | 3,9151 | 4,0533 | 4,050 [4,010, 5,570] | 1,000 | 1,000 | 4,05 | 43,2 |
| 2 | 2 | 0,0466 | 3,1011 | 3,2581 | 3,260 [2,750, 3,270] | 1,242 | 1,262 | 5,53 | 43,9 |
| 4 | 4 | 0,0473 | 2,8399 | 3,0236 | 3,030 [2,010, 3,260] | 1,337 | 1,379 | 7,09 | 44,0 |
| 8 | 8 | 0,0506 | 2,9060 | 3,0663 | 3,070 [2,360, 3,200] | 1,319 | 1,347 | 11,72 | 43,4 |
| 16 | 16 | 0,0468 | 2,7002 | 2,8426 | 2,840 [2,440, 4,610] | 1,426 | 1,450 | 18,01 | 44,0 |

Médianes des colonnes de phases et de temps ; min/max du mural sur les 3 essais.
Les colonnes « rapport médian » sont des rapports de médianes, **indicatifs** sur
trois tours d'une machine partagée. La dispersion par tour du rapport mural
16/1 est 1,64× (tour 1), 0,88× (tour 2) et 1,96× (tour 3) : le rapport des
médianes 1,43× ne résume pas cette variabilité. Le rapport JSON contient en plus
chaque échantillon brut nettoyé (temps GNU time utilisateur/système/CPU, RSS en
Kio, phases en ns, charge 1 min avant/après, SHA-256 de sortie, numéro de tour),
les médianes/min/max, et les rapports CPU (le champ
`speedup_vs_witness.cpu_s` est le rapport témoin/configuration : 0,225 à 16 fils
signifie 4,45 fois plus de temps CPU, pas une accélération).

- **Témoin séquentiel vérifié** : 3 essais à `tasks=1`, sortie unique
  SHA-256 `7dc4d68993ba054f5c7af14da439a7e52b44b83a993e9b13579306865a6b82b8`,
  3 107 itérations, résidu relatif recalculé **5,777e-11** (rapporté 5,774e-11),
  déplacement imposé nul, déséquilibres force/moment ≤ 1,88e-10, contrainte
  vs déplacement 2,24e-14, énergie/exacte 0,9997895, erreurs L² relatives
  déplacement 3,523e-4 et contrainte 1,490e-2. Toutes les configurations et
  répétitions produisent **la même sortie octet pour octet** ; les écarts de
  solution au témoin sont nuls en déplacement, réaction et contrainte.
- **Phase dominante mesurée** : la résolution PCG représente **96,59 %** du total
  médian séquentiel (assemblage 1,13 %, parse 0,97 %, appuis 0,18 %,
  post-écriture 1,21 %). Le rapport médian mural culmine à **1,43×**
  (résolution 1,45×) à 16 fils, sans gain monotone 4→8 (3,03→3,07 s, plages
  qui se chevauchent) ; le temps CPU médian passe à 18,01 s, soit 4,45× celui
  du témoin, et le RSS reste stable (43,2–44,0 Mio). Ces mesures ne permettent
  pas d'attribuer causalement le gain ou son absence à un surcoût interne
  particulier.

## Campagne `ba421d34` (28 décembre 2026)

Reconstruction propre de `plane` dans une copie temporaire isolée
`git archive ba421d34` (aucun changement du checkout), sous un seul `flock
/tmp/catory-heavy.lock` avec préflight mémoire strict sous ce verrou : sources
SHA-256 `12a6dd34…`, binaire SHA-256 `fcf858a4…`. Harnais actualisé SHA-256
`98fbb7f56c611731ebb7dc7b0ac0ebf306b558658453e37f602131e00bcc1f3a` ; campagne
lancée avec `--campaign ba421d34` depuis cette copie sans Git
(`hash_only_no_git`, sources vérifiées, binaire conforme à la campagne). 3 tours
complets, ordre 1/2/4/8/16, une résolution complète par configuration et par
tour. Charge machine 2,5 avant et 5,8 après ; préflight : `MemAvailable`
18 896 863 232 octets, `memory.high` de l'ancêtre de niveau 2 marge
18 567 233 536 octets, minimum 12 029 550 592 sur les 15 re-vérifications sous
verrou, exigence 2 452 627 456 octets, swap exclu.

| fils | tâches | assemblage s | résolution s | total s | mural s [min, max] | rapport médian mural | rapport médian résolution | CPU s | RSS pic Mio |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 0,0491 | 3,9457 | 4,0878 | 4,090 [4,060, 4,330] | 1,000 | 1,000 | 4,08 | 44,9 |
| 2 | 2 | 0,0471 | 2,7344 | 2,8856 | 2,890 [2,410, 2,990] | 1,415 | 1,443 | 5,39 | 44,9 |
| 4 | 4 | 0,0478 | 1,9354 | 2,0763 | 2,080 [1,850, 2,200] | 1,966 | 2,039 | 6,33 | 45,0 |
| 8 | 8 | 0,0467 | 1,5087 | 1,6642 | 1,670 [1,600, 1,690] | 2,449 | 2,615 | 8,76 | 44,8 |
| 16 | 16 | 0,0467 | 1,7418 | 1,8823 | 1,880 [1,800, 1,980] | 2,176 | 2,265 | 15,83 | 45,1 |

Médianes des phases et temps ; min/max du mural sur les 3 essais. Meilleur mur
médian à 8 fils : 2,449× (résolution 2,615×) ; la dispersion par tour du rapport
mural 8/1 est 2,59× (tour 1), 2,54× (tour 2), 2,42× (tour 3). RSS stable :
44,7–45,1 Mio sur les 15 échantillons. Ces rapports de médianes restent
indicatifs sur une machine partagée.

Comparaison avec la campagne historique `70f71081` :

- **Écarts et résidus identiques** : une seule empreinte de sortie
  `7dc4d68993ba054f5c7af14da439a7e52b44b83a993e9b13579306865a6b82b8` pour les 30
  résolutions (15 par campagne) ; écarts au témoin nuls en déplacement, réaction
  et contrainte ; 3 107 itérations, résidu relatif rapporté
  `5,774443737842789e-11`, résidu recalculé indépendamment
  `5,7773784889756785e-11`, déplacement imposé nul et tous les indicateurs du
  témoin égaux à ceux de la campagne historique (réaction max
  `2,516e-10`, contrainte/déplacement `2,242e-14`, énergie/exacte
  `0,9997895191535398`).
- **Méthodes identiques** : même solveur `plane` par défaut PCG/Jacobi, mêmes
  `CATORY_PARALLEL_MIN=50000`, `CATORY_TIMING=1`, environnement nettoyé,
  processus séparés, 3 tours et ordre 1/2/4/8/16. Seules l'identité de campagne
  (sources `12a6dd34…` contre `7192d8b4…`, binaire `fcf858a4…` contre
  `4384e3fd…`, harnais `98fbb7f…` contre `5d1d151f…`) et la charge machine
  diffèrent ; la différence de sources est limitée à
  `plane/src/at2_spectral.blood` hors du chemin linéaire mesuré, et aucune
  causalité n'est attribuée aux écarts de temps absolus.
- **Temps de phases** : la résolution reste dominante à `96,52 %` du total médian
  séquentiel (`96,59 %` historique), contre assemblage `1,20 %` (`1,13 %`),
  parse `0,95 %` (`0,97 %`), appuis `0,18 %` (`0,18 %`) et post-écriture
  `1,22 %` (`1,21 %`). Les médianes murales par fils (1/2/4/8/16) passent de
  4,05/3,26/3,03/3,07/2,84 s à 4,09/2,89/2,08/1,67/1,88 s, dans des conditions
  de charge différentes (2,5/5,8 contre 10,3/9,6) ; elles ne sont pas comparées
  causalement.
- **RSS** : médianes 44,8–45,1 Mio (échantillons 44,7–45,1) contre 43,2–44,0 Mio
  (échantillons 43,0–44,0), soit environ +1,0 à +1,5 Mio.
- **Empreintes** : JSON historique inchangé SHA-256
  `23c13c154116f65896759154e6f03d806a013c55ca1a2402bd5427b5db0a1340` ; nouveau
  JSON SHA-256
  `a5ae4953387518c7061009afe225da5427ccbc65523aed5ad2fe553326d77f9c`.

## Commandes de reproduction

```sh
flock /tmp/catory-heavy.lock make -C plane plane
python3 -m unittest discover -s perf/phase5 -v
python3 -I perf/phase5/bench.py --campaign 70f71081 --ny 128 \
  --threads 1 2 4 8 16 --repeat 3 \
  --out perf/phase5/results/bending-ny128-replay.json
```

Pour la campagne `ba421d34`, extraire `git archive ba421d34` dans une copie
temporaire isolée, y placer le harnais actualisé, reconstruire `plane` sous
verrou avec préflight sous le même verrou puis lancer avec
`--campaign ba421d34` depuis cette copie (sans changer le checkout). `--out`
refuse d'écraser un fichier existant : les rapports historiques
`bending-ny128-70f71081.json` et `bending-ny128-ba421d34.json` ne sont pas
réécrits ; choisir un nouveau nom pour rejouer. Les sorties brutes du solveur
restent dans un dossier temporaire supprimé à la fin ; seul le JSON nettoyé est
conservé.

## Périmètre de publication

**14 fichiers publiables CPU** du lot (5 profil + 9 operator), sans le journal
`perf/phase5/JOURNAL.md` :

Profil (5) :

- `perf/phase5/bench.py`
- `perf/phase5/test_bench.py`
- `perf/phase5/README.md`
- `perf/phase5/results/bending-ny128-70f71081.json`
- `perf/phase5/results/bending-ny128-ba421d34.json`

Operator (9) :

- `perf/phase5/operator/.gitignore`
- `perf/phase5/operator/Makefile`
- `perf/phase5/operator/README.md`
- `perf/phase5/operator/bench_operator.py`
- `perf/phase5/operator/results/ny128.json`
- `perf/phase5/operator/src/main.blood`
- `perf/phase5/operator/src/package.blood`
- `perf/phase5/operator/test_operator.py`
- `perf/phase5/operator/workspace.blood`

## Périmètre de publication GPU

**11 fichiers publiables GPU** du lot, dans une rubrique distincte des 14
fichiers CPU ci-dessus (le manifeste est géré par la phase 3 et n'est pas
modifié ici) :

- `perf/phase5/gpu/.gitignore`
- `perf/phase5/gpu/Makefile`
- `perf/phase5/gpu/README.md`
- `perf/phase5/gpu/bench_gpu.py`
- `perf/phase5/gpu/results/ny128.json`
- `perf/phase5/gpu/shader/operator.comp`
- `perf/phase5/gpu/src/main.blood`
- `perf/phase5/gpu/src/package.blood`
- `perf/phase5/gpu/test_gpu.py`
- `perf/phase5/gpu/vulkan_fp64.py`
- `perf/phase5/gpu/workspace.blood`

## Limites

- Un seul maillage ; pas d'étude d'ordre dans ce rapport.
- Machine partagée, ordre croissant fixe des fils par tour, sans liaison CPU ;
  3 répétitions seulement, dispersion donnée par min/max et par tour pour le
  rapport 16/1.
- PCG/Jacobi par défaut seulement ; pas de LDLᵀ direct dans ce jalon.
- Phases exposées par `CATORY_TIMING` seulement ; pas de profilage interne des
  noyaux PCG ici.
- Préflight mémoire conservateur non validé à grande échelle ; aucun cas au-delà
  de `ny=128` ni aucun 10M lancé. Plafonds du parseur vérifiés par sources et
  refus, sans générer de modèle proche des bornes.
