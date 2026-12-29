# `perf/phase5/gpu_pcg/` — Prototype hybride PCG `f64` sur Vulkan local

Premier prototype exécutable de résolution PCG `f64` sur le cas de flexion pure
T3 en contraintes planes (`ny=8` et `ny=16` uniquement), isolé dans
`perf/phase5/gpu_pcg/` sans aucune modification hors de ce dossier.

## Architecture hybride explicite (`full_gpu = false`)

Nom d'architecture : **`hybrid_vulkan_pkx_cpu_jacobi_pcg_f64`**.
Aucune prétention *full GPU* et **aucun speedup revendiqué** :

- **GPU (obligatoire, Vulkan compute FP64, `shaderFloat64`)** : opérateur
  linéaire $y = P K x$ via le shader `perf/phase5/gpu/shader/operator.comp`
  compilé en SPIR-V (`build/operator.spv`) par le `Makefile` local avec
  `--target-env=vulkan1.0`, soit SPIR-V 1.0 cohérent avec l'API instance
  `apiVersion = 1.0` (`1 << 22`) de `perf/phase5/gpu/vulkan_fp64.py`, réutilisé
  sans modification. Un seul tampon de commandes réutilisable est enregistré par
  session PCG et réutilisé à chaque itération.
- **CPU (séquentiel déterministe `f64`)** : préconditionnement diagonal de
  Jacobi, réductions `dot` / `norm2` en ordre fixe, mises à jour vectorielles
  ($x, r, p$), logique de redémarrage (`PCG_TARGET = 5e-11`,
  `PCG_ACCEPT = 1e-10`) et vérification post-résolution ($K u$, résidu vrai,
  réactions, bilans, énergie, 5 points témoins), indépendante de la boucle
  itérative mais partagée avec la référence via `reference_cpu.py`.
- **Comptage explicite des transferts** : chaque itération PCG et chaque
  contrôle de résidu vrai comptent `h2d_transfers`, `d2h_transfers`,
  `gpu_dispatches`, `h2d_bytes`, `d2h_bytes` et séparent les temps
  (`init_ns`, `record_ns`, `upload_ns`, `submit_wall_ns`, `gpu_timestamp_ns`,
  `readback_ns`, `cpu_pcg_ns`, `verify_ns`).

## Portée réelle de la référence Python et des chronos

- **Référence CPU non indépendante de l'implémentation Python partagée** : la
  référence `cpu-ref` et le candidat hybride partagent le même module Python
  `reference_cpu.py` pour les matrices éléments finis `Ke`, les charges, la
  diagonale de Jacobi, la boucle PCG (`solve_pcg_with_operator`) et la
  vérification (`verify_solution_independently`). Seul l'opérateur linéaire
  diffère (scatter CPU `apply_k_cpu` côté référence, gather Vulkan ou simulé
  côté candidat). La comparaison valide donc la cohérence numérique de
  l'opérateur GPU, pas l'indépendance complète du solveur de référence, et ne
  constitue pas une validation indépendante du modèle (maillage, éléments T3,
  charges, solution analytique).
- **Chrono copie hôte vs PCIe** : les tampons sont en mémoire *host-visible
  mapped* cohérente. `upload_ns` mesure la copie hôte `memmove` +
  `vkFlushMappedMemoryRanges` et `readback_ns` mesure
  `vkInvalidateMappedMemoryRanges` + copie hôte, marqués
  `transfer_timing_kind = host_mapped_memory_copy_not_pcie_dma` : ce n'est
  **pas** une mesure de transfert PCIe/DMA (aucun staging device-local).
  `submit_wall_ns` inclut la soumission CPU et `vkQueueWaitIdle`, tandis que
  `gpu_timestamp_ns` est le delta de timestamps GPU lorsqu'ils existent.
- **Aucun speedup revendiqué** : chaque appel sérialise copie hôte, dispatch
  GPU, attente, lecture et préconditionnement PCG sur CPU ; le temps Python
  est partagé avec la référence et rien ne permet d'annoncer un gain.

## Modules réutilisés par import (sans modification)

- `perf/phase5/gpu/vulkan_fp64.py` (bindings Vulkan `ctypes`, sélection stricte
  RX 6900 XT RADV `0x1002:0x73bf` avec `shaderFloat64`, refus explicite de
  `llvmpipe` / autres périphériques). Le contrôle backend
  `maxMemoryAllocationCount >= 2` reste dans `VulkanOperator.initialize` ; le
  préflight local n'exige pas ce champ absent du dictionnaire `limits` exporté.
- `perf/phase5/gpu/shader/operator.comp` (opérateur T3 $P K x$ en `double`).
- `perf/phase5/scale/scale_preflight.py` (verrou `HeavyLock`, lecture
  `/proc/meminfo` et chaîne complète d'ancêtres cgroup v2 hors swap).
- `perf/phase5/parallel/parallel_common.py` (`execute_guarded` avec `RLIMIT_AS`,
  timeout, nettoyage de groupe de processus et GNU `/usr/bin/time`).
- `plane/validation/bending.py` (solution analytique et tolérances).

## Garde-fous

- Cas limités strictement à `ny in (8, 16)`.
- Refus explicite de `llvmpipe`, `lavapipe`, périphérique non RX 6900 XT RADV,
  absence de `shaderFloat64` ou limites GPU insuffisantes ; disponibilité GPU
  locale vérifiée avant tout lancement lourd non simulé.
- `ReusableVulkanPKxOperator.__enter__` libère les ressources si
  l'initialisation échoue partiellement (backend ouvert puis limites ou
  enregistrement du tampon de commandes en échec).
- Préflight mémoire strict (hôte `MemAvailable` + tous les ancêtres cgroup v2
  `memory.max` / `memory.high` − `memory.current`, swap exclu).
- Chaque processus lourd tourne sous `flock /tmp/catory-heavy.lock` (sans double
  verrou via `CATORY_GPU_PCG_LOCK_HELD`, priorité `h8`), `RLIMIT_AS` et timeout.
- Référence CPU `f64` et candidat hybride exécutés dans des processus séparés
  (temps et pic RSS mesurés séparément), même s'ils partagent
  `reference_cpu.py`.
- Arrêt au premier échec : le harnais n'enchaîne pas les cas suivants et écrit
  un rapport partiel (`stopped_early = true`, `error`, cas déjà terminés) dans
  `--out` si fourni. **Confidentialité** : rapports partiels et sorties d'essai
  (`--out`, `--vector-out`, JSON d'essai) sont des données locales à contrôler
  avant toute diffusion (provenance et chemins éventuels, métadonnées
  d'environnement, résultats non revus) ; ils ne sont pas publiables tels quels.
  Les sorties sont exclusives : aucun fichier existant n'est écrasé.

## Résultats matériels uniques `ny=8` et `ny=16` (Vulkan réel, sans speedup)

Deux essais matériels uniques et séparés sur AMD Radeon RX 6900 XT (RADV
NAVI21, `shaderFloat64`), sans répétition ni médiane, sur machine partagée.
**Aucun speedup n'est revendiqué** pour l'un ou l'autre.

### `ny=8` (`f195294`, rapport `results/ny8-hybrid.json`)

Essai unique `ny=8` enregistré par `f195294` (`simulated=false`,
`all_passed=true`, `stopped_early=false`). À 303 DDL libres (306 DDL,
256 éléments, 3876 nnz) :

- référence CPU `f64` : 173 itérations et 174 appels opérateur, résidu relatif
  vrai `3.8195e-11`, `total_ns = 107.16 ms`, processus `0.16 s` mural, pic RSS
  `21.7 Mio` ;
- candidat hybride Vulkan + CPU : 173 itérations et 174 appels opérateur,
  résidu relatif vrai `3.7429e-11`, `total_ns = 151.63 ms` (dont
  `init_ns = 66.64 ms`), 174 dispatches GPU, 174 transferts H2D et 174 D2H
  (`425 952` octets par sens, `851 904` octets au total, copies hôte *mapped*
  et non PCIe/DMA), processus `0.21 s` mural, pic RSS `87.1 Mio` ;
- accord référence/candidat : écart L2 relatif de `u` `2.93e-14`, écart
  d'énergie `4.33e-15`, écart de travail `1.32e-15`, écart maximal de réaction
  rapporté à la traction `1.34e-13`.

Cet essai `ny=8` unique est plus lent en temps total et en temps mural que la
référence CPU, avec un pic RSS plus élevé ; `ny=16` n'a pas été exécuté dans
cette campagne, mais l'a été séparément ci-dessous. Il n'y a ni répétition ni
médiane, la copie hôte *mapped* n'est pas du DMA PCIe et la référence partage
`reference_cpu.py` ; ces chiffres documentent seulement la cohérence numérique
de l'opérateur GPU sur ce petit cas.

### `ny=16` (`dc30395`, archive `9e58962`, rapport `results/ny16-hybrid.json`)

Essai matériel `ny=16` exécuté depuis une archive Git intégrale du commit
`9e58962` (`9e58962875880b705e9699be57b2c31b81ca64ff`), enregistré par
`dc30395` (`dc303955ce3693afaa867ea411a5e9311ced8d91`). Le rapport
`results/ny16-hybrid.json` fait `26 715` octets, SHA-256
`f49e4362e11026e1443b446c7c0d8c3570d47528f838be0a8a39eb8ea4326253`,
sans chemin privé ; schéma `catory-phase5-gpu-pcg-v1`, `simulated_only=false`,
`all_passed=true`, `stopped_early=false`, `error=null`, un seul cas `ny=16`.

- **DDL et vrais résidus** : `1122` DDL dont `1119` libres (`561` nœuds,
  `1024` éléments, `14 916` nnz). Candidat et référence CPU Python font `369`
  itérations en une passe `accept` et `370` appels opérateur. Candidat : résidu
  récursif `4.8072832799431794e-11`, vrai solveur `4.80834857267443e-11`, vrai
  indépendant `4.8086381334192254e-11` (norme `9.233376683829364e-06` N / RHS
  `192 016.4592893558` N). Référence CPU `f64` : récursif
  `4.647570409967291e-11`, vrai solveur `4.648002632917622e-11`, vrai
  indépendant identique (norme `8.924930083404451e-06` N). Tous
  `<= accept = 1e-10`.
- **Écarts à la référence** : `comparison.passed=true`, `failures=[]` ; écart
  relatif L2 de `u` `4.070487451161691e-14`, max/échelle
  `5.260516357879437e-14`, énergie `4.97157611670308e-14`, travail
  `2.449499181587286e-14`, réaction max/traction
  `3.7303834687918427e-13`, pire point témoin `3.3362720509874186e-14`.
- **Énergie, bilans et réactions** : candidat énergie de déformation
  `156.64143927649755` J, travail externe `313.2828785530028` J,
  `énergie/exact = 0.9868410674419346`, travail = 2 × énergie ; bilans
  `fx=-6.588270480278879e-07` N, `fy=2.4338464754691813e-07` N,
  `mz=5.874699127161875e-07` N·m ; réactions `rx_middle=5.161145963938907e-07`
  N, `ry_middle=2.4338464754691813e-07` N,
  `rx_top=-1.174939825432375e-06` N, réaction libre max
  `1.0625808499753475e-06` N. Référence CPU : énergie
  `156.64143927650534` J, travail `313.28287855301045` J,
  `énergie/exact = 0.9868410674419836`, bilans `fx=-7.073249435052276e-07` N,
  `fy=2.0441598280740436e-07` N, `mz=6.340997060760856e-07` N·m ; réactions
  `rx_middle=5.608728770312155e-07` N,
  `ry_middle=2.0441598280740436e-07` N,
  `rx_top=-1.2681994121521711e-06` N, réaction libre max
  `1.140939275501296e-06` N. Tous les contrôles internes sont vrais.
- **Appels et copies hôte (pas PCIe)** : candidat `370` H2D, `370` D2H,
  `370` dispatches GPU, `3 321 120` octets par sens, soit `6 642 240` octets
  et `740` transferts, `transfer_timing_kind =
  host_mapped_memory_copy_not_pcie_dma` ; tampons en mémoire hôte visible et
  cohérente (`memory_type_flags=6`, `device_local=false`), donc copies hôte et
  non transfert PCIe/DMA. **VRAM non mesurée** : aucun tampon device-local
  n'est alloué, les tampons restent en mémoire hôte. Chronos :
  `init_ns=51 278 508`, `record_ns=165 483`, `upload_ns=88 900 912`,
  `submit_wall_ns=52 840 167`, `gpu_timestamp_ns=8 036 560`,
  `readback_ns=88 436 243`.
- **Temps de résolution, temps internes, processus et RSS séparés** :
  référence CPU `solve_total_ns=878 118 689` (`0.878 s`), `total_ns=881 927 222`
  (`0.882 s`), avec `setup_ns=558 632`, `operator_ns=651 230 096`,
  `cpu_pcg_ns=226 888 593`, `verify_ns=2 976 724` ; processus `0.93 s` mural /
  `0.92 s` CPU / pic RSS `22.1 Mio` (`22 592 Kio`). Candidat hybride
  `solve_total_ns=489 669 483` (`0.490 s`), `total_ns=547 061 543`
  (`0.547 s`), avec `setup_ns=825 708`, `operator_ns=256 587 873`,
  `cpu_pcg_ns=233 081 610`, `verify_ns=2 944 424`, plus `init_ns` ci-dessus ;
  processus `0.60 s` mural / `0.55 s` CPU (`0.50 s` user, `0.05 s` sys) / pic
  RSS `90.2 Mio` (`92 328 Kio`). Ces niveaux ne se confondent pas : résolution
  `0.878 s` / `0.490 s`, `total_ns` `0.882 s` / `0.547 s`, processus
  `0.93 s` / `0.60 s`. La durée du parent, rapportée par le journal privé, est
  `191.740 s` ; elle inclut des attentes et verrous internes non tracés
  séparément et n'est ni un temps de résolution ni ventilée par le rapport.
- **Provenance embarquée et sources manquantes** : le rapport embarque
  `operator.comp` `29aacc450082e1f9078336f529f1e3c0e54aab5585afbec434efeea92ed42ad0`,
  `vulkan_fp64.py` `dee07a6b4cd1ffc59e47e8e529e5918660063076f03a7fc2c9420e4f1cc8b3c0`,
  `scale_preflight.py` `438a5980e9b193f4761032d75699bc113ce71f390c442777751912df92f12f3a`,
  `parallel_common.py` `ea3c851117c380608ef8e29114ba210f71614a5c9183a89d77fefc17fc21a6d5`
  et le shader `build/operator.spv` SPIR-V 1.0, `10 256` octets, SHA-256
  `bb65c2de4b5c6a73a1718c07f036e30d2126cc741ecc42bca1ada067d66bd389`.
  Cinq empreintes de sources ne figurent pas dans le rapport et sont
  consignées par le journal privé (empreintes identiques dans l'arborescence
  archivée `9e58962`) : `bench_gpu_pcg.py`
  `be201af3b07968801ea96c0525b291d700eada727e84f8a9280f608c047656b3`,
  `vulkan_pcg.py` `dd3e86822c51bacdbaca4f8665935dd9cf6bf23d7304ab0842d5df56c343764c`,
  `reference_cpu.py` `2cbe75c9e3b51a84e742dc8e449b4e245c1f7e5988de488be57136078cc4b544`,
  `gpu_pcg_preflight.py` `eba3cd4ccf99fdccf3ad3a5c03778f9db88410dad7926d58b899968dc68bde7b`,
  `plane/validation/bending.py` `7b0763ade4366115f7545fadeaaf7832c241a024db25d974a136c10eadec8bc0`.

### Comparaison `ny=8` / `ny=16` : aucun speedup

Les deux essais sont uniques, séquentiels, sans répétition ni médiane, sur
machine partagée et à tailles différentes (`303` puis `1119` DDL libres). Le
`ny=8` est plus lent que la référence CPU en temps total (`151.63` contre
`107.16 ms`) comme en temps mural de processus (`0.21` contre `0.16 s`). Le
`ny=16` affiche un `total_ns` candidat inférieur à la référence (`547.06`
contre `881.93 ms`) et un processus plus court (`0.60` contre `0.93 s`), mais
son pic RSS reste très supérieur (`90.2` contre `22.1 Mio`), la durée parent
`191.740 s` contient des attentes non ventilées, les copies sont des copies
hôte *mapped* et non du PCIe/DMA, et la référence partage le module Python.
**Aucun speedup ni gain causal n'est revendiqué** ; ces deux mesures isolées ne
forment ni une loi de passage à l'échelle ni une validation indépendante du
modèle.

### Expurgation du chemin dans les résultats

Le rapport brut privé de `f195294` contenait un chemin personnel absolu dans
`provenance.shader.path`. L'original reste intact dans cet historique privé
(SHA-256 `5daaf0827d0f8b690ad9829f5c1cf0caafff9cd27c41a0923531fb382acbdb77`).
La version destinée à l'intégration ne remplace que ce champ par le chemin
relatif canonique `build/operator.spv` ; son SHA-256 est
`cc082155e823cea92d339bf160e5f3e904a95ea25330f2f51da824af83b5c122`.
Le diff porte sur ce seul champ et aucune autre donnée privée n'est présente.
Le rapport `ny=16` ne contient pas de chemin privé. La source enregistre
désormais un nom relatif stable pour le shader standard (`build/operator.spv`),
un chemin relatif au dossier pour un shader local, et `<external>/<nom>` hors
du dossier, testé sans GPU.

## État et commandes

Deux essais matériels uniques et séparés, `ny=8` (`f195294`) et `ny=16`
(`dc30395`), sont documentés ci-dessus ; aucune autre campagne lourde n'a été
lancée. Ne pas les relancer.

1. Compilation/validation du shader (sous verrou, sans double verrou) :
   ```sh
   flock /tmp/catory-heavy.lock make -C perf/phase5/gpu_pcg shader
   ```
   Le binaire produit doit être SPIR-V 1.0 (`--target-env=vulkan1.0`), contrôlé
   par `validate_spirv_file`.
2. Tests légers CPU / simulés (aucune exécution GPU, aucun build lourd) :
   ```sh
   make -C perf/phase5/gpu_pcg test-light
   ```
   Ils couvrent notamment `ReusableVulkanPKxOperator` avec un mock du backend
   Vulkan, le schéma réel de `limits`, les erreurs d'initialisation partielle,
   `vkQueueSubmit` / `vkQueueWaitIdle`, la réutilisation du tampon de commandes
   et les transferts comptés, sans Vulkan réel.
3. Nouvel essai GPU réel éventuel (**après revue uniquement**, ne pas relancer
   les essais uniques déjà enregistrés ; le harnais prend lui-même
   `/tmp/catory-heavy.lock` pour chaque processus). Pour un nouvel essai,
   lancer **ny=8 puis ny=16 dans deux exécutions séparées** avec des sorties
   neuves, distinctes et exclusives (chemins illustratifs) :
   ```sh
   python3 -I perf/phase5/gpu_pcg/bench_gpu_pcg.py --ny 8 --out perf/phase5/gpu_pcg/build/compare-ny8-neuf.json
   python3 -I perf/phase5/gpu_pcg/bench_gpu_pcg.py --ny 16 --out perf/phase5/gpu_pcg/build/compare-ny16-neuf.json
   ```
   Chaque exécution vérifie d'abord la disponibilité locale du GPU requis et
   s'arrête au premier échec en conservant les résultats partiels déjà obtenus,
   à contrôler avant toute diffusion (voir garde-fous de confidentialité).
