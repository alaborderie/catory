# Phase 5 — prototype distribué local de PKx T3 (flexion plane)

Prototype **isolé** dans `perf/phase5/distributed/`, exécutable sur un seul hôte.
Chaque rang est un processus Blood séparé qui possède une bande contiguë de
lignes de nœuds `[lo, hi)`, ne lit que sa tranche possédée de `x`, échange une
ligne de halo avec chaque voisin existant à **chaque** application de `Kx` via
des sockets Unix (`AF_UNIX`, `SOCK_STREAM`, descripteurs hérités, aucun réseau),
et n'écrit que ses lignes possédées. Aucune matrice globale n'est assemblée,
stockée ni répliquée par un rang ; seul le noyau élémentaire T3 local est
appliqué aux lignes possédées. Aucun maillage global n'est stocké dans un rang.

## Fichiers

- `src/rank.blood`, `src/package.blood`, `workspace.blood`, `Makefile` : rang
  Blood distribué autonome (`p5dist`), formules T3 recopiées localement depuis
  l'opérateur `perf/phase5/operator/`, sans import des paquets solveur.
- `reference/` : copie autonome à l'identique de `perf/phase5/operator/src/`
  (`main.blood` SHA-256 `6512d87c7ce578c080c5d188fdcae258192077d9ba04c6624203214d1b36f3d9`),
  permettant de reconstruire la référence CSR Blood séquentielle sans dépendre
  du binaire déjà présent dans `operator/`. Le binaire reconstruit a SHA-256
  `6432f9fedc902c20affa2f5d6ba2e1e096256314cee48463d504fe2c8a85c4de`,
  identique à la référence historique profilée.
- `distributed.py` : lancement des rangs, création des paires de sockets Unix,
  transmission des seuls descripteurs de voisins, collecte bornée des sorties,
  agrégation, validation des lignes `timing`, délai maximal, arrêt du groupe de
  processus et nettoyage des fichiers temporaires. Bibliothèque standard seule.
- `bench_distributed.py` : campagne `ny=128`, préflight mémoire strict hôte +
  ancêtres cgroup v2 sous `flock /tmp/catory-heavy.lock` au démarrage puis
  avant chaque essai, mesures GNU time par processus, erreurs L2/max et
  rapport JSON.
- `test_distributed.py` : tests reproductibles (14 tests).
- `results/ny128.json` : rapport historique de la campagne mesurée, conservé
  intact (voir « Provenance et empreintes »).

## Dépendances

Le lot est isolé sous `perf/phase5/distributed/`. Dépendances hors lot, lues
sans modification :

- `perf/phase5/bench.py` : préflight mémoire strict et verrou `heavy_lock` ;
- `plane/validation/bending.py` : importé par `perf/phase5/bench.py` via
  `plane/validation` ajouté à `sys.path` ;
- `perf/phase5/operator/src/main.blood` : source de référence copiée à
  l'identique dans `reference/src/main.blood` (SHA-256 vérifié par le harnais).

## Interface et sémantique

```text
p5dist NY APPS LO HI DOWN_FD UP_FD VECTOR_FILE
```

- `VECTOR_FILE` contient exactement les `(HI-LO) * 2*(2*NY+1)` valeurs des
  lignes possédées de `x` (fichier régulier borné à `64*octets_par_DDL + 64`).
- `DOWN_FD` et `UP_FD` valent `-1` sans voisin ; sinon ce sont les descripteurs
  de socketpair Unix fournis par l'orchestrateur. `LO=0` impose `DOWN_FD=-1`,
  `HI=NY+1` impose `UP_FD=-1`. Toute partition/descripteur incohérent est
  refusé (code 2, stdout vide, diagnostic court).
- À chaque application, le rang envoie sa première ligne possédée au voisin bas
  (s'il existe) et sa dernière au voisin haut, reçoit une ligne de chaque voisin,
  puis calcule uniquement ses lignes possédées avec l'ordre d'accumulation
  séquentiel de l'opérateur élémentaire. Les lignes des trois DDL imposés sont
  remises à zéro comme dans la référence.
- Sortie standard : les valeurs possédées, une par ligne. Erreur standard : une
  ligne `timing mode=distributed ...` avec temps de lecture, échange, calcul,
  application, écriture, total, volume de halo envoyé par application et
  checksum. Une rupture de socket voisin (EOF/EPIPE) renvoie le code 3 avec un
  diagnostic court.
- Plafonds du petit cas : `NY` pair dans `[2, 128]`, DDL possédés `<= 70 000`,
  `APPS` dans `[1, 1 000 000]`. Aucun cas 10M, aucun réseau externe.

## Preuve et tests

```sh
flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path[:0] = [\"perf/phase5\", \"perf/phase5/distributed\"]; import bench_distributed as b; b.preflight_strict(128, 4)"
make -C perf/phase5/distributed clean
make -C perf/phase5/distributed build reference'

flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path[:0] = [\"perf/phase5\", \"perf/phase5/distributed\"]; import bench_distributed as b; b.preflight_strict(128, 4)"
make -C perf/phase5/distributed check'

flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path[:0] = [\"perf/phase5\", \"perf/phase5/distributed\"]; import bench_distributed as b; b.preflight_strict(128, 4)"
python3 -m unittest discover -s perf/phase5/distributed -v'

python3 -I perf/phase5/distributed/bench_distributed.py --ny 128 --apps 1000 \
  --repeat 3 --out perf/phase5/distributed/results/ny128-replay.json
```

La construction propre, `make check` et les tests prennent chacun le verrou
exclusif `/tmp/catory-heavy.lock` puis exécutent le préflight mémoire strict
(`preflight_strict(128, 4)`, hôte + ancêtres cgroup v2, swap exclu) sous ce même
verrou, sans verrou imbriqué. Ne pas envelopper `bench_distributed.py` dans un
`flock` externe : il prend lui-même le verrou et refait le préflight strict
sous ce verrou avant chaque essai. `check` donne `ok: check` et
`ok: 0 lint findings` pour `p5dist` et la référence. Les 14 tests passent et
couvrent :

- provenance des binaires/sources et SHA de la référence reconstruite ;
- validation des partitions (couverture contiguë complète de `0..ny+1`, bandes
  non vides, nombre de processus borné) ;
- comparaison à la référence CSR Blood séquentielle sur `ny = 4, 8, 16` avec
  **1, 2 et 4 processus** et des **partitions inégales** dont des bandes d'une
  seule ligne, pour des vecteurs généraux (LCG), des vecteurs chargés aux
  appuis, aux coins et aux interfaces entre bandes ; seuils `1e-12` en L2
  relative et max/échelle, lignes imposées exactement nulles, volume de halo
  conforme, `APPS=2` répétant l'échange à chaque application ;
- invariance de partition : `ny=32`, vecteur général, 1/2/4 processus et une
  partition inégale donnent des sorties **identiques octet pour octet** (même
  SHA-256) ;
- rejets CLI : mauvais nombre d'arguments, `ny` invalide, `APPS=0`, bande
  vide/incohérente, descripteur de voisin incohérent, fichier absent ou court
  (code 2, stdout vide, pas de backtrace) ;
- panne d'un rang (`/bin/false` à la place du rang 0) : l'autre rang échoue,
  tous les processus sont récoltés, aucun descripteur ni dossier temporaire ne
  fuit ;
- délai maximal : un rang bloqué est tué avec son groupe de processus, le PID
  disparaît, les descripteurs et dossiers temporaires sont nettoyés ;
- répertoire temporaire de test indépendant et test de mutation désactivant
  `shutil.rmtree` pour prouver que la détection de fuite échoue bien lorsqu'un
  temporaire reste ;
- chefs `/usr/bin/time` tués pendant le calcul : les groupes enfants survivants
  sont tués par `killpg`, tous les PID de rangs disparaissent dans un délai
  borné, sans descripteur ni temporaire fuité ;
- succès sans `killpg` (référence et distribué avec lanceurs `/usr/bin/time`) :
  aucun ciblage de groupe sur succès, donc aucun risque de PID recyclé ;
- succès répété sans fuite de descripteurs ni de temporaire ;
- répertoire temporaire standard `tempfile` respectant `TMPDIR` : sous-processus
  propre avec `TMPDIR` personnalisé, vérification de la création sous ce
  répertoire, du nettoyage complet et de l’absence de chemin local codé en dur.

## Mesure `ny=128`, 3 tours, 1 000 applications

Campagne du 28 décembre 2026 sur machine partagée (charge moyenne 1 min 4,3
avant et 3,6 après ; relevés `load_1min` par essai de 3,6 à 4,3), Linux
7.0.0-48-generic x86_64, Ryzen 7 3700X (8 cœurs, 16 fils), Blood `0.0.22
(#22a8a91f, store vintage #97d9c993)`, Python 3.15.3. Ordre de chaque tour :
**référence séquentielle CSR puis distribué 1, 2, 4 processus**, chacun un fil
Blood (`BLOOD_THREADS=1`, `CATORY_THREADS=1`), `APPS=1000` explicite pour
chaque essai. Chaque essai lance des processus OS séparés ; le temps mural
inclut le lancement, les échanges et la sortie. 12 préflights refaits sous le
verrou exclusif : `MemAvailable` 19 089 428 480 octets au départ, minimum de
disponible effectif 18 867 458 048 o (18,87 Go, 1 processus), 18 988 974 080 o
(18,99 Go, 2), 18 942 369 792 o (18,94 Go, 4) ; exigence conservatrice pour
4 rangs 3 368 058 880 octets, swap exclu.

Médianes (min–max sur 3 tours) :

| config | processus | mural s [min, max] | apply ms/app (rang max) | échange total max ms | CPU s | RSS somme Mio | RSS max rang Mio | halo Mio |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| référence CSR | 1 | 1,000 [1,000, 1,020] | 0,976 | - | 1,00 | 19,7 | 19,7 | - |
| distribué 1 | 1 | 1,530 [1,526, 1,532] | 1,467 | 0,025 | 1,47 | 6,9 | 6,9 | 0,00 |
| distribué 2 | 2 | 1,000 [0,853, 1,028] | 0,968 | 144,845 | 1,72 | 8,9 | 4,5 | 7,84 |
| distribué 4 | 4 | 0,566 [0,538, 0,606] | 0,547 | 114,332 | 1,82 | 12,7 | 3,2 | 23,53 |

- `apply` distribué inclut échange + calcul + contrôle de finitude/checksum ;
  l'échange total max est le cumul des 1 000 applications sur le rang le plus
  lent à échanger (`halo_bytes_per_app` du rang = octets qu'il envoie).
- Partition 1 : `[0,129)` ; 2 : `[0,65), [65,129)` ; 4 : `[0,33), [33,65),
  [65,97), [97,129)`. Volumes de halo : 0 ; 8 224 o/application (7,844 Mio sur
  1 000 applications, deux messages d'une ligne de 514 f64) ; 24 672 o/application
  (23,531 Mio, six messages). Ce sont les octets réellement transmis sur les
  paires Unix, comptés une fois par message émis.
- **Erreurs contre la référence séquentielle** : pour 1, 2 et 4 processus,
  L2 relative `1,769e-16`, max absolu `5,722e-6 N`, max / max|y| `4,286e-16`,
  lignes imposées exactement nulles, SHA-256 des sorties identique
  `76bd857f41cf031a09d3748ed3174370d54ddcff5e4b5f8a548f0edd64050c27` (le même
  que le prototype séquentiel sans matrice profilé dans `operator/`). La
  référence CSR donne `cd045f21dabbc944d6db489c1ac1adff7f3b3c0e1c8535c0286e79165afdbd4c`
  sur les 3 tours.
- **Mémoire et volumes, méthode et limites** : le RSS est le pic GNU time de
  chaque processus rang ; la somme est un majorant si tous les rangs culminent
  simultanément, le maximum par rang est donné séparément. Le parent Python
  orchestrateur (qui porte le vecteur d'entrée complet pour la référence et la
  validation) atteint 42,9 Mio de RSS propre, non inclus dans la somme par rang.
  Budget théorique des tableaux locaux par configuration (x possédé + lignes de
  halo + sortie possédée, hors runtime Blood, texte d'entrée/sortie et pages
  OS) : 1 060 896 o (1 rang), 1 069 120 o (2), 1 085 568 o (4). La référence CSR
  a 922 116 nnz (tableaux ~14,58 Mio) ; aucun rang distribué ne stocke cette
  matrice, et à 2 ou 4 rangs aucun ne détient le vecteur global (chaque rang ne
  garde que ses lignes possédées et ses halos). À 1 rang, la bande unique
  `[0,129)` possède toutes les lignes : ce rang détient donc le vecteur global
  complet. Les RSS mesurés incluent le runtime et l'arrondi des pages ; ils ne
  sont pas une mesure de consommation des seuls tableaux.
- **Biais de chronométrage historique** : le mural de la référence vient de
  `/usr/bin/time -f %e`, de résolution 10 ms, et n'inclut pas l'écriture du
  fichier d'entrée faite avant le lancement ; le mural distribué est
  `harness_wall_s` mesuré en Python, incluant l'écriture des entrées, la
  création des sockets/processus et une attente par polling avec
  `wait(timeout <= 0,05 s)`. Ces deux temps ne sont donc pas comparables
  causalement ; le tableau donne un repère local, pas une attribution de gain.
- Lecture prudente : sur cette machine partagée et 3 tours, 2 processus ne
  montrent pas de gain stable en mural (médiane égale à la référence, plage
  recouvrante) ; 4 processus divisent le mural médian par ~1,77 avec ~1,82× le
  temps CPU de la référence. Il s'agit d'un essai local sur un seul hôte, pas
  d'une mise à l'échelle multi-hôte ni d'une mesure 10M ; la charge et la
  variance limitent les conclusions.

## Provenance et empreintes

- Rapport historique : `results/ny128.json` conservé intact, SHA-256
  `a18344f743af232064fa4925f54cb1f11dd6f268510b9ba171a5ccdb8557df9b`.
  Il a été produit par le commit `6a3c13b97e0599244c7674194da05a909d60b6e6`
  et contient les anciennes empreintes du harnais
  `552f581aec2ef6f238337fa59eb819caa9d70a924ccbbc3c78aafda5af7f7a96` et de
  la bibliothèque `99c22e4a926e99544fec7d9f46b60ec0fd8225debea0534f7290cce0aa4bd6d7`.
  Les fichiers courants ayant été corrigés, leurs nouvelles empreintes sont
  données ci-dessous ; le JSON historique n'est pas réécrit et tout rejeu doit
  utiliser un nouveau chemin `--out`.
- Rang Blood : source `src/rank.blood` SHA-256
  `b3aa9c13fa87586af9f4e9d9124adf2c454676cd361284cf1565f38ef0661b36` ;
  binaire `build/p5dist` SHA-256
  `b386d7ad174c9b5710e816e527098395ec008330411b4bcac048c870080b853e`.
- Référence reconstruite : source `reference/src/main.blood` SHA-256
  `6512d87c7ce578c080c5d188fdcae258192077d9ba04c6624203214d1b36f3d9` ;
  binaire `build/operator-reference` SHA-256
  `6432f9fedc902c20affa2f5d6ba2e1e096256314cee48463d504fe2c8a85c4de`.
- Harnais `bench_distributed.py` courant SHA-256
  `ab3b453366c5c3d41c3a1a3ec3e2cc330894283ba643e32c3db81391acd4868a` ;
  bibliothèque `distributed.py` courante SHA-256
  `ce2e2ce35e60cdb39cb793a574e9a8b53f2b6c87d4998769511df09d249682df` ;
  tests `test_distributed.py` SHA-256
  `ccacd29fc1a91ddf37bbeb1c7c25181a877a44fccbeb9aef881c2d9e46b1230a`.
- Le binaire `plane` n'est pas utilisé ni reconstruit ; la référence Blood
  autonome est celle d'`operator/` (source copiée à l'identique), sans lecture
  ni modification du reste du dépôt.

## Limites

- Un seul hôte, processus locaux sur sockets Unix uniquement ; aucun calcul
  multi-hôte, aucun réseau TCP/IP, aucun 10M.
- Un seul maillage structuré `ny=128` mesuré (66 306 DDL, 3 appuis), 3 tours
  sur machine partagée, ordre fixe référence puis 1/2/4, un fil par processus.
- Seul `Kx` est distribué ; pas de PCG distribué, pas de vecteurs de Krylov ni
  de réduction globale. Le parent Python garde le vecteur complet pour vérifier
  les sorties et piloter la référence.
- Les temps incluent le lancement des processus et l'orchestration des essais ;
  ils ne séparent pas le coût du lanceur `/usr/bin/time`. Les erreurs restent
  au niveau de l'arrondi pour ce cas linéaire exact aux nœuds.
