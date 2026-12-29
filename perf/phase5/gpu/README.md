# Phase 5 — prototype Vulkan compute FP64 de l'opérateur T3 `P K x`

Lot **isolé** sous `perf/phase5/gpu/` uniquement (aucun fichier des solveurs,
de `perf/phase5/operator/`, du harnais partagé ni de la racine modifié). Il
exécute sur GPU le même opérateur `y = P K x` que `perf/phase5/operator/`
(maillage structuré T3 de flexion, appuis nuls, lignes imposées remises à
zéro), avec :

- un **cœur de référence Blood inchangé** : copie octet pour octet de
  `perf/phase5/operator/src/main.blood` au commit
  `83f2c2516e2fbc4fa518d00dbae443a80ac4ba81` (source SHA-256
  `6512d87c7ce578c080c5d188fdcae258192077d9ba04c6624203214d1b36f3d9`,
  binaire reconstruit proprement sous verrou SHA-256
  `6432f9fedc902c20affa2f5d6ba2e1e096256314cee48463d504fe2c8a85c4de`) ;
- une orchestration **Python ctypes** (`vulkan_fp64.py`) qui charge
  `libvulkan.so.1`, sélectionne explicitement le GPU et ne prend aucune
  dépendance nouvelle ;
- un **shader GLSL compute isolé** (`shader/operator.comp`) compilé hors ligne
  par `glslc` en SPIR-V (`build/operator.spv`).

## Fichiers

- `src/main.blood`, `src/package.blood`, `workspace.blood` : opérateur Blood
  autonome inchangé servant de référence CSR séquentielle à 1 fil.
- `shader/operator.comp` : shader Vulkan compute FP64 (`shaderFloat64`) ;
  une invocation par nœud, collecte de ses triangles incidents T3 sans
  atomiques, puis remise à zéro exacte des trois DDL imposés.
- `vulkan_fp64.py` : orchestration ctypes (instance/device/queue compute,
  pipeline, descripteurs, mémoires hôte visibles cohérentes, barrières,
  requêtes de timestamp, transferts, lecture complète et contrôle des
  résultats). Refuse explicitement tout GPU autre que
  `vendorID=0x1002, deviceID=0x73bf` avec `shaderFloat64`, et exclut
  `llvmpipe`.
- `bench_gpu.py` : campagne `ny=128`, 3 tours ordre référence CPU puis GPU,
  100 applications identiques par processus, préflight mémoire strict
  hérité de `perf/phase5/bench.py`, préflight GPU, verrou `flock` par processus
  lourd, rapports nettoyés et empreintes.
- `test_gpu.py` : validation contre la référence Blood à 1 fil sur vecteurs
  généraux, appuis et bords, erreurs relative L2 et max/échelle, refus,
  déterminisme et provenance.
- `results/ny128.json` : rapport mesuré nettoyé.
- `Makefile` : construction Blood + shader sous verrou, `check` Blood.

## Construction et exécution

Toutes les commandes de construction, de tests et de sonde ci-dessous prennent
le verrou exclusif `/tmp/catory-heavy.lock` puis exécutent le préflight mémoire
strict (`preflight_memory(128)` de `perf/phase5/bench.py`) **sous ce même
verrou**, dans le même `bash -c` : aucun verrou n'est imbriqué.

```sh
flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path.insert(0, \"perf/phase5\"); import bench; bench.preflight_memory(128)"
make -C perf/phase5/gpu clean
make -C perf/phase5/gpu all'

flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path.insert(0, \"perf/phase5\"); import bench; bench.preflight_memory(128)"
make -C perf/phase5/gpu check'

flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path.insert(0, \"perf/phase5\"); import bench; bench.preflight_memory(128)"
python3 -m unittest discover -s perf/phase5/gpu -v'

flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path.insert(0, \"perf/phase5\"); import bench; bench.preflight_memory(128)"
python3 -I perf/phase5/gpu/vulkan_fp64.py --probe'

python3 -I perf/phase5/gpu/bench_gpu.py --ny 128 --apps 100 --repeat 3 \
  --out perf/phase5/gpu/results/ny128-replay.json
```

Le lancement `bench_gpu.py` n'est **jamais** enveloppé dans un `flock` externe :
le harnais prend lui-même `flock(LOCK_EX)` sur `/tmp/catory-heavy.lock` et
refait `preflight_memory(128)` sous ce verrou avant chaque processus lourd
(référence ou GPU), donc un enveloppement externe provoquerait un double verrou.
Le nom `ny128-replay.json` est un nouveau fichier : `--out` refuse d'écraser un
rapport existant et le JSON historique `results/ny128.json` n'est pas réécrit.
Le harnais accepte aussi `--campaign 70f71081`, `--campaign ba421d34`,
`--campaign e3d01d94` (J2), `--campaign 93e6d91d` (AT2), `--campaign d1ddcd1`,
`--campaign a49697d` ou `--campaign e4a4f23` (identités de build non mesurées,
détection par empreinte exacte des sources si omis).

`make clean all` reconstruit proprement la référence Blood et compile le shader
sous un verrou `flock` avec préflight strict sous ce même verrou. Les tests
unitaires de validation GPU et la sonde GPU sont exécutés sous ce même verrou
avec le préflight strict préalable, car `test_gpu.py` lance directement les
processus ; le préflight GPU de `--probe` exige le device `0x1002:0x73bf` avec
`shaderFloat64` et refuse `llvmpipe`.

Outils observés pour cette campagne : Blood `0.0.22 (#22a8a91f, store vintage
#97d9c993)`, `glslc` shaderc `v2026.5-rc1 unknown hash, 2026-12-03`
(SPIR-V Tools `v2026.5 v2022.4-1469-gbae21b0e`, glslang
`11.1.0-1690-gd1af4663`), Python `3.15.3`.

## Bornes, préflight et refus explicite

- Tailles strictement bornées : `ny` pair dans `[2, 128]`, `dofs <= 70 000`,
  `apps <= 1 000 000`. Aucun cas `10M`, aucune extrapolation à `10M`.
- Lectures/écritures bornées : vecteur d'entrée régulier au plus
  `64 * dofs + 64` octets, sortie texte bornée, stderr/JSON bornés, répertoire
  temporaire supprimé.
- Préflight mémoire strict : `preflight_memory(ny)` de `perf/phase5/bench.py`
  (hôte `/proc/meminfo` + tous les ancêtres cgroup v2, `memory.high`/
  `memory.max - memory.current`, swap exclu), refait sous verrou avant chaque
  exécution lourde.
- Préflight GPU : `--probe` énumère les dispositifs, exige
  `AMD Radeon RX 6900 XT (RADV NAVI21)` (`0x1002:0x73bf`), `shaderFloat64`,
  refuse `llvmpipe` et tout autre GPU avec code 2 et message court. Les
  limites (stockage, groupe de travail, mémoire partagée, push constants,
  descripteurs, allocations) sont contrôlées avant allocation ; les valeurs
  observées sont enregistrées dans le rapport.
- `vulkan_fp64.py --probe` sans GPU approuvé renvoie explicitement code 2
  `required Vulkan GPU ... was not found; refusing llvmpipe/other devices`.

## Sémantique et mémoire

Le shader calcule exactement la même matrice élémentaire T3 normalisée
(`ke1`, `ke2`) multipliée par `E * épaisseur`, accumule en FP64 les
contributions des triangles incidents pour chaque nœud, puis annule les DDL
imposés (`milieu` en `ux,uy`, `haut gauche` en `ux`). Comme la référence, les
lignes imposées de `y` sont exactement nulles ; les colonnes imposées de `K`
ne sont pas éliminées. Aucun stockage de maillage n'est nécessaire côté GPU :
seuls deux buffers `double[dofs]` (`x`, `y`, soit `16 * dofs` octets) sont
alloués, en mémoire hôte visible cohérente (taille exacte rapportée avec le
type mémoire, le drapeau `device_local` et la taille du tas).

Dans le processus GPU, les deux buffers `x` et `y` étant en RAM hôte visible
cohérente non `device_local`, aucun de ces temps n'est une mesure isolée de
transfert PCIe :

- `upload_ns` : conversion de la liste Python `vector` en tableau
  `ctypes.c_double`, copie `memmove` de `x` dans le buffer mappé puis
  `vkFlushMappedMemoryRanges` ; ce temps inclut donc la conversion Python et
  n'est pas un transfert PCIe isolé ;
- noyau : 100 dispatches identiques séparés par des barrières compute,
  encadrés par des requêtes de timestamp GPU (`gpu_timestamp_ns`) ; le shader
  lit et écrit les buffers en RAM hôte à travers le bus PCIe, donc ce temps
  noyau inclut les accès PCIe aux buffers en RAM hôte et les barrières, pas
  seulement le calcul ;
- `readback_ns` : `vkInvalidateMappedMemoryRanges`, lecture des octets du
  buffer `y` mappé et conversion en liste Python `values` ; ce temps inclut
  la relecture et la conversion Python, pas un transfert PCIe isolé ;
- ensuite contrôle de longueur, valeurs finies, DDL imposés nuls, checksum,
  SHA-256 des doubles bruts, puis écriture texte ;
- `end_to_end_with_transfers_ns = upload_ns + record_ns + submit_wall_ns +
  readback_ns` cumule donc conversion Python, enregistrement des commandes,
  soumission/attente de file, accès noyau PCIe et relecture Python ; le temps
  processus complet (`wall_s` GNU time et `total_ns`) inclut en plus
  l'initialisation Vulkan/Python, la lecture du vecteur, la validation et
  l'écriture texte ;
- le harnais relit tous les résultats écrits, recalcule le SHA-256 canonique
  des doubles et exige son égalité avec le SHA-256 brut rapporté par le
  processus GPU : les résultats ont réellement été lus depuis le buffer GPU.

## Validation indépendante

`test_gpu.py` compare le GPU à la référence Blood CSR à 1 fil sur `ny = 2, 4,
8, 16`, avec pour chaque maillage 4 vecteurs : général (LCG), bords + appuis
non nuls, unité sur un appui, coins. Soit **16 cas**, seuil `1e-12` :

- lignes imposées exactement `0.0` dans les deux sorties ;
- pire erreur relative L2 GPU/référence : `2.173e-16` ;
- pire écart max / max|référence| : `3.606e-16` ;
- 3 applications identiques donnent les mêmes octets et le même checksum ;
- provenance : source Blood identique à celle de l'opérateur `83f2c25`
  (`6512d87c...`) et binaire reconstruit identique (`6432f9fe...`) ;
- refus testés : `ny` impair/0/130, `apps` 0/1000001, vecteur court/NaN,
  et sélection refusant `llvmpipe`, un mauvais GPU ou l'absence de
  `shaderFloat64`.

Les tests de provenance couvrent les sept versions par empreinte exacte
(`70f71081`, `ba421d34`, `e3d01d94` J2, `93e6d91d` AT2 et les identités de
build non mesurées `d1ddcd1`, `a49697d` et `e4a4f23`, identités et SHA
distincts), l'acceptation hors Git sans objet privé, le refus d'une incohérence
campagne/sources et le refus d'une source mutée via
`bench_gpu.build_provenance` ; `pinned_base_commit` suit le commit de la
version (`e4a4f23`, `a49697d`, `d1ddcd1`, `93e6d91d`, `e3d01d94`, `ba421d34` ou
`70f71081`). Le prototype GPU reste
autonome : sa référence Blood est sa propre source, sans binaire `plane` ni
dépendance aux sources `solid`.

Résultat des tests : **7/7 OK**, aucun saut. Commande exécutable (verrou et
préflight mémoire strict sous le même verrou) :

```sh
flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path.insert(0, \"perf/phase5\"); import bench; bench.preflight_memory(128)"
python3 -m unittest discover -s perf/phase5/gpu -v'
```

## Mesure `ny=128`, 3 tours, 100 applications

- Maillage : 33 153 nœuds, 65 536 T3, 66 306 DDL (66 303 libres), 3 appuis.
- Vecteur commun : LCG 64 bits, graine `0x6A09E667F3BCC909` ; SHA-256 du
  fichier texte vecteur dans le rapport.
- Chaque tour exécute un processus référence Blood à 1 fil (`BLOOD_THREADS=1`,
  `CATORY_THREADS=1`), puis un processus GPU (`vulkan_fp64.py`), chacun avec
  100 applications identiques et `/usr/bin/time -f "%e %U %S %M"`.
- Le rapport JSON contient les échantillons bruts, médianes/min/max, SHA-256
  des sorties référence et GPU, SHA-256 du shader source/SPIR-V, de la source
  et du binaire Blood, des scripts, le préflight mémoire et GPU, les limites et
  la mémoire buffers. Aucune projection ni extrapolation `10M`.

Résultats mesurés, médianes (min–max sur 3 tours) :

| mode | noyau/applications s | µs/app | bout en bout avec transferts s | mur proc s [min, max] | CPU s | RSS pic MiB |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| référence Blood CSR | 0,1025 | 1 025,2 | — (apply seul) | 0,130 [0,120, 0,140] | 0,12 | 19,8 |
| GPU Vulkan FP64 | 0,0107 | 106,7 | 0,0431 [0,0429, 0,0448] | 0,240 [0,230, 0,240] | 0,22 | 87,0 (85,6–88,0) |

- **Device physique confirmé** : `AMD Radeon RX 6900 XT (RADV NAVI21)`,
  `vendorID=0x1002` (4098), `deviceID=0x73bf` (29631),
  `shader_float64=true` ; `llvmpipe` énuméré puis explicitement exclu. La
  sonde GPU a été refaite sous verrou avant chaque exécution GPU (3 sondes
  sous verrou + 1 initiale).
- **Limites vérifiées** (toutes `true`) : `maxStorageBufferRange=4 294 967 295`,
  `maxComputeSharedMemorySize=65 536`,
  `maxComputeWorkGroupInvocations=1024`,
  `maxComputeWorkGroupSize=[1024, 1024, 1024]`,
  `maxComputeWorkGroupCount=[4294967295, 65535, 65535]`,
  `maxPushConstantsSize=256`, descripteurs storage par étage et par ensemble
  `8 388 606`, `timestamp_valid_bits=64`, `timestampPeriod=10 ns`.
- **Mémoire buffers** : deux buffers de `530 448` octets (`x`, `y`), total
  `1 060 896` octets ; allocation `530 448` octets par buffer ; type mémoire 2,
  `propertyFlags=6` (hôte visible + cohérent, `device_local=false`), tas
  `16 240 148 480` octets. Taille de groupe 128, 260 groupes pour 33 153 nœuds.
- **Préflight** : 6 re-vérifications sous verrou ; disponible effectif minimum
  `17 348 526 080` octets pour une exigence de `2 452 627 456` octets, swap
  exclu ; charge 1 min avant/après `[1,2, 1,4, 1,5]` / `[2,7, 2,0, 1,7]`.
- **Phases médianes** : référence `read=4,14 ms`, `assembly=19,02 ms`,
  `apply=102,52 ms`, `write=3,08 ms`, `total=130,15 ms` ; GPU `init=42,22 ms`,
  `upload=15,45 ms`, `record=0,73 ms`, `submit_wall=11,08 ms`,
  `timestamp GPU=10,67 ms`, `readback=16,28 ms`, `write=53,38 ms`,
  `end-to-end avec transferts=43,14 ms`, `total=183,45 ms` (les médianes par
  champ ne s'additionnent pas exactement).
- **Trois temps distincts pour 100 PKx dans cette configuration** :
  1. temps noyau GPU avec accès PCIe aux buffers en RAM hôte
     (`gpu_timestamp_ns`) : **10,67 ms** médian (106,7 µs/app), incluant les
     accès PCIe du shader aux buffers hôtes et les barrières ;
  2. temps avec conversion Python et relecture côté hôte : `upload_ns`
     **15,45 ms** (conversion liste Python + `memmove` + flush) et
     `readback_ns` **16,28 ms** (invalidation + copie + conversion en liste
     Python) ; `end_to_end_with_transfers_ns` **43,14 ms** ajoute `record_ns`
     0,73 ms et `submit_wall_ns` 11,08 ms ; aucun n'est un transfert PCIe
     isolé ;
  3. temps du processus complet : `wall_s` GNU time **0,240 s** (et `total_ns`
     interne **183,45 ms**), incluant en plus Python/Vulkan init 42,22 ms,
     lecture vecteur 34,61 ms, validation et écriture texte 53,38 ms.
- **Écarts GPU/référence à `ny=128`** : L2 relatif **2,226e-16**, max absolu
  `7,629e-6`, max / max|référence| **5,715e-16** ; lignes imposées nulles
  exactement ; sorties déterministes sur les 3 tours. SHA-256 canoniques des
  doubles : référence `70234c82...`, GPU `a9caeb3a...` ; le harnais a relu
  toutes les valeurs et vérifié l'égalité avec le SHA-256 brut du buffer GPU
  (`output_raw_sha256`), donc les résultats ont réellement été lus.
- **Empreintes** : vecteur `597ee404e93ffa494b2b2eb97ee0430e6a01d78ae3e5652b485c885878fc64b8` ;
  source Blood référence `6512d87c7ce578c080c5d188fdcae258192077d9ba04c6624203214d1b36f3d9`
  (identique à `perf/phase5/operator/src/main.blood`) ; binaire Blood reconstruit
  proprement sous verrou `6432f9fedc902c20affa2f5d6ba2e1e096256314cee48463d504fe2c8a85c4de` ;
  shader source `29aacc450082e1f9078336f529f1e3c0e54aab5585afbec434efeea92ed42ad0`,
  SPIR-V `d61214d831a5e188c296dff71d80fcaa7d1cc24da21540a501c52b887292dcaf` ;
  harnais `626e8121d8cd493a5f4acbab556380e4868b9fe32ec09bf6714bbee56f8ce5d5` ;
  script Vulkan `2ad44f90b0b9eea40713c81b557c6093d1f5db74ebfa22d2b12f571d3aa6ba63` ;
  rapport JSON `3cf881ee27cef55e8458f6cacffabe00962b663f52c562db42d19093297813f6` ;
  sources solveur historiques
  `7192d8b46245eaf1472a5477cfcc1f22353d6d2a8c4e37845175048fea7e2c13`
  (`hash_and_commit_match`, inchangées). Le harnais actualisé accepte
  explicitement les sept versions par SHA distincts — `70f71081`
  (`7192d8b4…`), `ba421d34` (`12a6dd34…`), `e3d01d94` J2 (`4be46a69…`),
  `93e6d91d` AT2 (`6a928591…`) et les identités de build non mesurées
  `d1ddcd1` (`ab2ec602…`), `a49697d` (`c4380be4…`, sources identiques à
  l'archive `6f2f987`, binaire partagé `505ba9a6…` construit depuis
  `6f2f987` sans reconstruction de `a49697d`) et `e4a4f23` (`55fed97d…`,
  sources du candidat J2 identiques à `dbc909f`, binaire `f0968d1c…`
  reconstruit sur `dbc909f`, identité de build non mesurée sans campagne
  phase5 ni résultat attribué ; la campagne J2 historique `e3d01d94` reste
  inchangée) —
  et inscrit `campaign`,
  `campaign_commit`, `pinned_base_commit` égal au commit de la campagne,
  `campaign_solver_sources_sha256` et `campaign_solver_binary_sha256` ; le JSON
  historique `results/ny128.json` reste **inchangé** avec son ancien schéma de
  provenance et conserve l'ancien libellé `maxStorageBufferOffsetAlignment`
  (corrigé en `minStorageBufferOffsetAlignment` dans `vulkan_fp64.py`).
- **Lecture** : sur cette seule configuration (`ny=128`, 100 applications,
  buffers hôtes non `device_local`, timestamps GPU incluant les accès PCIe,
  machine partagée), le noyau GPU mesuré est ~9,6× plus court que l'`apply`
  Blood ; ce rapport de médianes n'est ni une accélération générale ni un
  débit PCIe, et le processus GPU complet reste plus lourd que le processus
  référence à cause de l'initialisation Vulkan/Python, des conversions et
  relectures hôtes ; le RSS GPU est ~4,4× supérieur (pilote/libvulkan
  compris). Aucune extrapolation à 10M ni conclusion générale.


## Limites

- Un seul maillage mesuré (`ny=128`), 3 tours sur machine partagée ; pas de
  conclusion de vitesse générale ni d'extrapolation `10M`.
- Le shader suppose le maillage structuré `nx = 2 ny`, le matériau homogène et
  les trois appuis du cas de flexion ; pas d'autre géométrie ni condition.
- L'opérateur calcule `P K x` seulement : pas de PCG, pas de second membre,
  pas de résolution ni de factorisation.
- Les temps noyau GPU proviennent des timestamps RADV et englobent les
  barrières entre dispatches ainsi que les accès PCIe du shader aux buffers en
  RAM hôte (non `device_local`) ; `upload_ns` et `readback_ns` incluent les
  conversions Python et copies hôtes, pas un transfert PCIe isolé ; les temps
  de bout en bout incluent ces conversions/relectures et l'encodage des
  commandes, le temps process inclut aussi l'initialisation Python/Vulkan, la
  lecture et l'écriture texte.
- La sortie GPU n'est pas identique octet pour octet à la sortie Blood
  (ordre d'accumulation FP64 différent, écarts ~`1e-16`), mais elle est
  déterministe entre tours et validée sous le seuil `1e-12`.
- Aucun changement des solveurs, du parseur ni de l'opérateur partagé.
