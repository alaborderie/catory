# Phase 5 — jalon 1 : profilage de la flexion linéaire existante

Ce lot est un **harnais de profilage exécutable**, pas une optimisation. Il mesure le
solveur `plane` linéaire Blood existant sur un petit cas de flexion pure déjà validé
(`plane/validation/bending.py`), avant toute modification des solveurs.

## Provenance épinglée par campagne

Quatre campagnes mesurées et trois identités de build non mesurées sont
enregistrées avec une identité explicite, chacune fixée par son commit et le
SHA-256 exact de ses 38 sources solveur (`workspace.blood`, `fem/*.blood`,
`plane/src/*.blood`) :

- `70f71081` : commit `70f71081ead7d1f41baf301ea0a03adeca582290`, sources
  SHA-256 `7192d8b46245eaf1472a5477cfcc1f22353d6d2a8c4e37845175048fea7e2c13`,
  binaire SHA-256 `4384e3fd6d284709acc95258c0b073b1a10bc3528ffac291b27b2269ddbb8fb0`
  (campagne historique `results/bending-ny128-70f71081.json`).
- `ba421d34` : commit `ba421d3436cfcd2541d3f28d42e6e649d7deff66`, sources
  SHA-256 `12a6dd34fcb960c752f5c2b56359730d6dda3d1d5d653b7c2080aca1715cda37`,
  binaire reconstruit proprement dans une copie temporaire isolée des sources
  `ba421d34` SHA-256
  `fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b`
  (campagne `results/bending-ny128-ba421d34.json`).
- `e3d01d94` (J2) : commit `e3d01d94ca76d236807e5902ee0047744b5d65b2`,
  sources SHA-256
  `4be46a69a5c1fa5d48a83738dfd3055f5ffa4d20c1dbdbc45fe71037d031438b`,
  binaire reconstruit proprement dans une copie temporaire isolée sans cache
  SHA-256
  `8335398af79ecc7a434833748e65ac0550a0319722804a185e140aee935ee9f1`
  (campagne `results/bending-ny128-e3d01d94.json`). Les sources J2 sont celles
  de l'arbre intégré `e3d01d94` (commit de la campagne), uniques pour cette
  empreinte ; aucune entrée de campagne en double n'est enregistrée.
  L'archive publique antérieure `ba421d34` portait `12a6dd34…` ; la copie
  isolée des sources J2 `e3d01d94` porte bien `4be46a69…`.
- `93e6d91d` (AT2) : commit `93e6d91d1861d458784fe59c2d0f0094d343326d`,
  sources SHA-256
  `6a928591e4fa469209f0ded2e06b384cb69c433f66aa6664c26ffc893360219d`,
  binaire `plane` fourni par la phase 4 et vérifié sans recompilation
  (Blood `0.0.22`, `plane.main --opt 2`, base `.blood` vierge) SHA-256
  `084ca858945cbfdeb05de4210d0d0d96253a562ad03d18bf8d6b390a5a98491b`
  (campagne `results/bending-ny128-93e6d91d.json`). L'archive intégrale
  `93e6d91d` porte exactement ces 38 sources ; elles diffèrent de `e3d01d94`
  par `plane/src/at2_spectral.blood` et `plane/src/at2_spectral_tests.blood`,
  hors du chemin linéaire élastique mesuré.
- `d1ddcd1` (identité de build non mesurée, sans campagne ni rapport JSON) :
  commit `d1ddcd19d431455f8caa1526ac52d460100a4cf1`, sources SHA-256
  `ab2ec60244302c06353e25184ae516d755e11adc49db9253b09a182367fcdb03`
  (calculées depuis l'archive propre de ce commit), binaire `plane` reconstruit
  proprement avec Blood `0.0.22` (`plane.main --opt 2`) et vérifié sans
  recompilation SHA-256
  `3adcf1221ebda0c89158cede1a4fadbd8f7d624cc4492b18645e98e151bbb6ab`.
- `a49697d` (identité de build non mesurée, sans campagne ni rapport JSON) :
  commit de référence `a49697deb637258165f5a8c2554601e8947e67a3`, sources
  SHA-256
  `c4380be4a5dc42bba34312e5e03b50e3b4e65d96869681d05cb44966a7962777`
  (recalculées depuis l'archive Git de `a49697d`, identiques aux 38 sources de
  `6f2f987534bc6888f2ee455d15fd4aa42b9c42b7` pour `workspace.blood`, `fem/` et
  `plane/src/`), binaire `plane` partagé lu en lecture seule et vérifié sans
  recompilation SHA-256
  `505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38`.
  Origine réelle du binaire : validation isolée de l'archive `6f2f987`
  (archive SHA-256
  `8a623f9f2874b5b0d30d608bc97f98d049aa06165e340bc53f190cb849505bb8`,
  arbre `71a1bf7cc80b63b20ba8684b53a00b29cf25b3ce`, Blood `0.0.22 --opt 2`,
  preuves `EVIDENCE.sha256` vérifiées, 88 tests Blood et 176 tests Python
  réussis, `plane/validation` non exécutée, binaire identique à celui construit
  dans l'archive de validation), distincte du commit de référence `a49697d`.
  Aucune reconstruction propre de `a49697d` n'est affirmée ni revendiquée.
- `e4a4f23` (identité de build non mesurée, sans campagne ni rapport JSON) :
  commit candidat J2 `e4a4f238d60eb2b389f7d87d48e3ba923880d3e6`, sources
  SHA-256
  `55fed97d6ec05722ccea1dca3efb6b1a609ff8ce3568ab1cdf427db5b2fca1c1`,
  binaire `plane` reconstruit proprement sur `dbc909f` (commit de documentation
  dont les 38 sources solveur sont identiques à `e4a4f23`, sans reconstruction
  propre revendiquée sur `e4a4f23` lui-même) SHA-256
  `f0968d1c8798feaa856fb689312872bebf1bebb52574814e7d31b1ca32ce3549`.
  Aucune campagne phase5 n'a été exécutée ni aucun résultat phase5 attribué ou
  réattribué pour cette identité ; la campagne J2 historique `e3d01d94`
  (`4be46a69…` / `8335398a…`) reste distincte et inchangée.

Le harnais accepte une campagne ou identité explicite (`--campaign 70f71081`,
`--campaign ba421d34`, `--campaign e3d01d94`, `--campaign 93e6d91d`,
`--campaign d1ddcd1`, `--campaign a49697d` ou `--campaign e4a4f23`, sinon
identité déduite de l'empreinte exacte des sources)
et refuse toute autre empreinte, toute incohérence campagne/sources et toute
mutation. Aucune dépendance aux sources
`solid` n'existe dans ce périmètre : le profil ne construit et ne vérifie que
`plane`, et aucun guide, script, test ou rapport de `perf/phase5/` hors
`scale/`, `parallel/` et `JOURNAL.md` ne référence `solid`. Dans une copie sans Git, dans un dépôt Git simulé sans l'objet de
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
(`hash_only_no_git`) et les divergences. Les tests couvrent les sept versions
hors Git (quatre campagnes mesurées et les identités de build non mesurées
`d1ddcd1`, `a49697d` et `e4a4f23`), sans objet privé, avec refus des mutations
et des incohérences de campagne.

Chaque binaire est construit avec Blood `0.0.22 (#22a8a91f, store vintage
#97d9c993)`. Les reconstructions propres de `ba421d34` et de `e3d01d94` ont été
faites dans des copies temporaires isolées de `git archive` (sans `.blood`),
cache d'objets désactivé (`BLOOD_OBJ_CACHE=0`), sous un seul
`flock /tmp/catory-heavy.lock` avec le préflight mémoire strict sous ce verrou
(aucun double verrou), et redonnent exactement `fcf858a4…` et `8335398a…`.
Pour `93e6d91d`, l'artefact `plane` construit par la phase 4 avec Blood
`0.0.22` (`plane.main --opt 2`, base `.blood` vierge) a été vérifié sans
recompilation : SHA-256 `084ca858945cbfdeb05de4210d0d0d96253a562ad03d18bf8d6b390a5a98491b`.
L'empreinte du binaire identifie le
binaire observé mais **ne prouve pas seule sa filiation** aux sources (un
binaire tiers de même empreinte ou une reconstruction non reproductible ne sont
pas exclus par ce seul champ).
Pour rejouer une reconstruction propre, partir d'une **archive ou copie neuve**
des sources, sans `plane/src/.blood`, puis reconstruire sous verrou avec
préflight sous le même verrou et comparer l'empreinte :
```sh
flock /tmp/catory-heavy.lock bash -c 'set -e; python3 -I -c "import sys; sys.path.insert(0, \"perf/phase5\"); import bench; bench.preflight_memory(128)"; make -C plane plane'
sha256sum plane/build/plane
```
`make -C plane clean` ne supprime que `plane/build/` et laisse la base
`plane/src/.blood/store-main` ; `BLOOD_OBJ_CACHE=0` ne désactive que le cache
d'objets et ne remplace pas cette isolation. Pour réutiliser une copie
existante sans effacer la base utilisateur, passer à Blood une base vide
dédiée par `--db <répertoire vide>` (par exemple, après `mkdir -p plane/build` :
`(cd plane/src && "$HOME/.local/bin/blood" --db "$(mktemp -d)" build plane.main --opt 2 -o ../build/plane)`,
sous le même verrou et le même préflight). Une base réutilisée après des
sources antérieures peut produire un autre binaire que `8335398a…` ou
`084ca858…` ; seule une reconstruction isolée fait foi.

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

## Campagne Newton `ba421d34` (28 décembre 2026, conservée)

Reconstruction propre de `plane` dans une copie temporaire isolée aux sources
`ba421d34`, sous un seul `flock /tmp/catory-heavy.lock` avec préflight mémoire
strict sous ce verrou : sources SHA-256 `12a6dd34…`, binaire SHA-256
`fcf858a4…`. Harnais actualisé SHA-256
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
  `23c13c154116f65896759154e6f03d806a013c55ca1a2402bd5427b5db0a1340` ; JSON
  `ba421d34` conservé SHA-256
  `a5ae4953387518c7061009afe225da5427ccbc65523aed5ad2fe553326d77f9c`.

## Campagne J2 `e3d01d94` (28 décembre 2026)

Reconstruction propre de `plane` dans une copie temporaire isolée de
`git archive e3d01d94ca76d236807e5902ee0047744b5d65b2`, sans cache Blood, sous
un seul `flock /tmp/catory-heavy.lock` avec préflight mémoire strict sous ce
verrou : sources SHA-256 `4be46a69…`, binaire SHA-256 `8335398a…`. Capture
`6dc0871` (main intégré) vérifiée : les 38 sources solveur du périmètre sont
identiques à `e3d01d94` et aucune campagne en double n'est enregistrée pour
cette empreinte. Harnais SHA-256
`77d0adf17266c42cff5d167b6bc4cd8024872e54666cc4d792115de68ded10c9` ; campagne
lancée avec `--campaign e3d01d94` depuis cette copie sans Git
(`hash_only_no_git`, sources vérifiées, binaire conforme à la campagne). 3 tours
complets, ordre 1/2/4/8/16, une résolution complète par configuration et par
tour dans des processus séparés. Charge machine avant/après `[3,6, 3,7, 3,0]` /
`[5,4, 4,0, 3,3]` ; préflight : minimum disponible effectif
14 604 152 832 octets sur 15 re-vérifications sous verrou (limite `memory.high`
de l'ancêtre de niveau 2), exigence 2 452 627 456 octets, swap exclu.

| fils | tâches | assemblage s | résolution s | total s | mural s [min, max] | rapport médian mural | rapport médian résolution | CPU s | RSS pic Mio |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 0,0471 | 3,9167 | 4,0574 | 4,060 [3,970, 4,080] | 1,000 | 1,000 | 4,05 | 44,8 |
| 2 | 2 | 0,0474 | 2,6469 | 2,7914 | 2,800 [2,720, 3,290] | 1,450 | 1,480 | 5,22 | 44,9 |
| 4 | 4 | 0,0477 | 1,8625 | 2,0060 | 2,010 [1,970, 2,630] | 2,020 | 2,103 | 6,12 | 44,9 |
| 8 | 8 | 0,0476 | 1,6109 | 1,7541 | 1,760 [1,680, 1,800] | 2,307 | 2,431 | 9,13 | 45,0 |
| 16 | 16 | 0,0470 | 1,6995 | 1,8416 | 1,840 [1,660, 2,000] | 2,207 | 2,305 | 16,38 | 45,0 |

Médianes des phases et temps ; min/max du mural sur les 3 essais. Meilleur mur
médian à 8 fils : 2,307× (résolution 2,431×) ; la dispersion par tour du rapport
mural 8/1 est 2,27× (tour 1), 2,31× (tour 2), 2,36× (tour 3). RSS stable :
44,7–45,1 Mio sur les 15 échantillons (médianes 44,8–45,0 Mio). Ces rapports de
médianes restent indicatifs sur une machine partagée.

Comparaison avec les campagnes conservées :

- **Sorties et témoin identiques** : une seule empreinte de sortie
  `7dc4d68993ba054f5c7af14da439a7e52b44b83a993e9b13579306865a6b82b8` pour les
  15 résolutions J2, identique aux campagnes `70f71081` et `ba421d34` ; écarts au
  témoin nuls en déplacement, réaction et contrainte ; 3 107 itérations, résidu
  relatif recalculé `5,7773784889756785e-11`, réaction max `2,516e-10`,
  contrainte/déplacement `2,242e-14`, énergie/exacte
  `0,9997895191535398`.
- **Sources** : par rapport à `ba421d34`, la différence des 38 sources se limite
  à `plane/src/plastic_tests.blood` et `plane/src/plasticity.blood` (J2), hors
  du chemin linéaire élastique mesuré. Aucune causalité n'est attribuée aux
  écarts de temps absolus sur machine partagée.
- **Temps de phases (J2)** : la résolution reste dominante à `96,53 %` du total
  médian séquentiel, contre assemblage `1,16 %`, parse `0,92 %`, appuis `0,18 %`
  et post-écriture `1,21 %`.
- **Empreintes** : JSON historique `bending-ny128-70f71081.json` inchangé
  SHA-256
  `23c13c154116f65896759154e6f03d806a013c55ca1a2402bd5427b5db0a1340` ; JSON
  `bending-ny128-ba421d34.json` inchangé SHA-256
  `a5ae4953387518c7061009afe225da5427ccbc65523aed5ad2fe553326d77f9c` ; nouveau
  JSON `bending-ny128-e3d01d94.json` SHA-256
  `2bbf9cedffdd0ea68d6b4b108865813cc0de5c1e443c5c2d3620efa68c15949a`.

## Campagne AT2 `93e6d91d` (29 décembre 2026)

Sources AT2 `93e6d91d` vérifiées (38 sources SHA-256 `6a928591…`, archive
intégrale conforme) et binaire `plane` de la phase 4 vérifié sans recompilation
SHA-256 `084ca858…` ; copie isolée sans Git (`hash_only_no_git`, sources
vérifiées, binaire conforme à la campagne). Harnais SHA-256
`ac2bb54150569682ebe77389699849d8dbc6995b5dc611b3a37292e890878191` ; campagne lancée avec `--campaign 93e6d91d`,
3 tours complets, ordre 1/2/4/8/16, une résolution complète par configuration
et par tour dans des processus séparés. Charge machine avant/après
`[3,3, 3,6, 3,3]` / `[3,1, 3,0, 3,1]` ; préflight : minimum disponible effectif
12 444 516 352 octets sur 15 re-vérifications sous verrou (limite
`memory.high` de l'ancêtre de niveau 2), exigence 2 452 627 456 octets, swap exclu.

| fils | tâches | assemblage s | résolution s | total s | mural s [min, max] | rapport médian mural | rapport médian résolution | CPU s | RSS pic Mio |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 0,0470 | 3,8106 | 3,9510 | 3,950 [3,930, 3,960] | 1,000 | 1,000 | 3,94 | 44,8 |
| 2 | 2 | 0,0468 | 2,4655 | 2,6067 | 2,610 [2,460, 2,620] | 1,513 | 1,546 | 4,88 | 44,9 |
| 4 | 4 | 0,0467 | 1,6387 | 1,7790 | 1,780 [1,730, 2,060] | 2,219 | 2,325 | 5,64 | 45,0 |
| 8 | 8 | 0,0479 | 1,5795 | 1,7197 | 1,720 [1,700, 1,740] | 2,297 | 2,413 | 8,97 | 44,9 |
| 16 | 16 | 0,0476 | 1,5865 | 1,7281 | 1,730 [1,570, 1,740] | 2,283 | 2,402 | 15,31 | 45,0 |

Médianes des phases et temps ; min/max du mural sur les 3 essais. Meilleur mur
médian à 8 fils : 2,297× (résolution 2,413×) ; la dispersion par tour du rapport
mural 8/1 est 2,31× (tour 1), 2,27× (tour 2), 2,30× (tour 3). RSS stable :
44,7–45,1 Mio sur les 15 échantillons (médianes 44,8–45,0 Mio). Ces rapports de
médianes restent indicatifs sur une machine partagée.

Comparaison avec les campagnes conservées :

- **Sorties et témoin identiques** : une seule empreinte de sortie
  `7dc4d68993ba054f5c7af14da439a7e52b44b83a993e9b13579306865a6b82b8` pour les
  15 résolutions AT2, identique aux campagnes antérieures ; écarts au témoin
  nuls en déplacement, réaction et contrainte ; 3 107 itérations, résidu relatif
  recalculé `5,7773784889756785e-11`, réaction max `2,516e-10`,
  contrainte/déplacement `2,242e-14`, énergie/exacte
  `0,9997895191535398`.
- **Sources** : par rapport à `e3d01d94`, la différence des 38 sources se limite
  à `plane/src/at2_spectral.blood` et `plane/src/at2_spectral_tests.blood`
  (AT2 spectraux), hors du chemin linéaire élastique mesuré. Aucune causalité
  n'est attribuée aux écarts de temps absolus sur machine partagée.
- **Temps de phases (AT2)** : la résolution reste dominante à `96,45 %` du total
  médian séquentiel, contre assemblage `1,19 %`, parse `0,94 %`, appuis
  `0,18 %` et post-écriture `1,24 %`.
- **Empreintes** : JSON historique `bending-ny128-70f71081.json` inchangé
  SHA-256
  `23c13c154116f65896759154e6f03d806a013c55ca1a2402bd5427b5db0a1340` ; JSON
  `bending-ny128-ba421d34.json` inchangé SHA-256
  `a5ae4953387518c7061009afe225da5427ccbc65523aed5ad2fe553326d77f9c` ; JSON
  `bending-ny128-e3d01d94.json` inchangé SHA-256
  `2bbf9cedffdd0ea68d6b4b108865813cc0de5c1e443c5c2d3620efa68c15949a` ; nouveau
  JSON `bending-ny128-93e6d91d.json` SHA-256
  `9549b1e94443ae7a1913fc80fce08b34344fb0f4a3e16bb02f012ea6d0e81773`.

## Commandes de reproduction

Depuis une copie neuve des sources AT2 `93e6d91d` (sans `.git` ni `.blood`,
sources SHA-256 `6a928591…`), vérifier le binaire `084ca858…` (artefact de la
phase 4 non recompilé dans ce lot ; la recette générale de reconstruction
ci-dessous reste valable pour une copie neuve). `make -C plane clean` ne vide pas
`plane/src/.blood` : une copie neuve (ou une base vide dédiée via `--db`, cf.
ci-dessus) est requise. Les tests ne prennent pas de `flock` externe : le harnais
prend lui-même le verrou et refait le préflight sous ce verrou pour chaque
résolution (évite un double verrou).

Les sources courantes ne sont pas une campagne mesurée : `bench.py`,
`bench_operator.py` et `bench_pcg.py` refusent donc d'y mesurer quoi que ce
soit, et les commandes de mesure ci-dessous exigent l'arbre de leur campagne.
Les tests exercent la mécanique des harnais en ajoutant une entrée jetable à la
liste en mémoire (`campaign_fixture.py`, lu par les seuls tests) ; un test par
harnais vérifie que le harnais non modifié refuse les sources courantes.

```sh
flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path.insert(0, \"perf/phase5\"); import bench; bench.preflight_memory(128)"
make -C plane plane'
sha256sum plane/build/plane
python3 -m unittest discover -s perf/phase5 -v
python3 -I perf/phase5/bench.py --campaign 93e6d91d --ny 128 \
  --threads 1 2 4 8 16 --repeat 3 \
  --out perf/phase5/results/bending-ny128-replay-93e6d91d.json
```

Les campagnes historiques `70f71081` (`7192d8b4…` / `4384e3fd…`),
`ba421d34` (`12a6dd34…` / `fcf858a4…`) et `e3d01d94` (`4be46a69…` /
`8335398a…`) exigent leurs arbres anciens ; elles ne sont pas rejouables depuis
la copie AT2 (`6a928591…` / `084ca858…`).
`d1ddcd1` admet exactement l'archive de ce commit (`ab2ec602…` / `3adcf122…`)
comme identité de build non mesurée, sans rapport de campagne.
`a49697d` admet le commit de référence et ses 38 sources (`c4380be4…`) avec le
binaire partagé `505ba9a6…` construit et vérifié depuis l'archive `6f2f987`
aux mêmes 38 sources ; aucune reconstruction propre de `a49697d` n'est
affirmée.
`e4a4f23` admet le commit candidat J2 et ses 38 sources (`55fed97d…`) avec le
binaire `f0968d1c…` reconstruit sur `dbc909f` aux mêmes sources ; ces
empreintes proviennent de la recette isolée J2, sans campagne phase5 exécutée
ni résultat phase5 attribué, et la campagne J2 `e3d01d94` reste historique.
`70f71081` est vérifié octet pour octet par `bench.verify_archived_report`
(SHA-256 figé, rejet d'une copie altérée). Pour `ba421d34`, `e3d01d94` (comme
pour `93e6d91d`), `test_bench.CampaignReportIntegrity` ne contrôle que le schéma,
l'identité de campagne, les empreintes sources/binaire, `passed`, `rounds=3`,
les configurations et `all_outputs_identical` : pas de contrôle d'octets ni
d'empreinte figée. Vérifier les quatre rapports avec :
```sh
sha256sum perf/phase5/results/bending-ny128-70f71081.json \
  perf/phase5/results/bending-ny128-ba421d34.json \
  perf/phase5/results/bending-ny128-e3d01d94.json \
  perf/phase5/results/bending-ny128-93e6d91d.json
```
Empreintes attendues :
`23c13c154116f65896759154e6f03d806a013c55ca1a2402bd5427b5db0a1340` (`70f71081`),
`a5ae4953387518c7061009afe225da5427ccbc65523aed5ad2fe553326d77f9c` (`ba421d34`),
`2bbf9cedffdd0ea68d6b4b108865813cc0de5c1e443c5c2d3620efa68c15949a` (`e3d01d94`),
`9549b1e94443ae7a1913fc80fce08b34344fb0f4a3e16bb02f012ea6d0e81773` (`93e6d91d`).
`--out` refuse d'écraser un fichier existant : les rapports
`bending-ny128-70f71081.json`, `bending-ny128-ba421d34.json`,
`bending-ny128-e3d01d94.json` et `bending-ny128-93e6d91d.json` ne sont pas
réécrits ; le nom de rejeu ci-dessus est absent de l'arbre. Les sorties brutes
du solveur restent dans un dossier temporaire supprimé à la fin ; seul le JSON
nettoyé est conservé.

## Guides par lot

- [PCG hybride Vulkan et CPU](gpu_pcg/README.md)
- [Précision du déplacement apparié](precision/README.md)
- [Montée en taille du prototype séquentiel](scale/README.md)
- [Prototype parallèle](parallel/README.md)
- [Opérateur Kx sans matrice](operator/README.md)
- [Opérateur Vulkan compute FP64](gpu/README.md)
- [Prototype distribué local](distributed/README.md)
- [Prototype PCG sans matrice](pcg/README.md)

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
