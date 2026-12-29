# Phase 5 — montée en charge de la flexion T3 PCG stencil Blood

Lot isolé dans `perf/phase5/scale/` uniquement. La source Blood `perf/phase5/pcg/`
n'est ni modifiée ni reconstruite : son SHA-256
`5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025` et le binaire
PCG de référence `4ee967a481a909629bb9b80734d735347e1256b1d56a3bbbf409e5c4668a73dd`
sont vérifiés avant usage. Ce jalon prépare le passage vers 10M DDL sur la flexion
T3 exacte (mêmes charges, appuis, matériau et géométrie que
`plane/validation/bending.py`). Ce lot prépare uniquement les plafonds de
calcul à `MAX_NY=1024` / `MAX_DOFS=4200450` (4 200 450 DDL à `ny=1024`) et la
vérification explicite des critères de PAUSE avant tout palier 10M. L'essai
unique `ny=1024` a ensuite été exécuté sous copie isolée depuis l'archive
`feb14e1` ; la porte de PAUSE actuelle, distincte de celle de l'archive,
conclut `PAUSE` (trois motifs). Aucun autre calcul `ny=1024` n'est relancé
dans ce lot, et la porte reste manuelle : elle n'autorise jamais
automatiquement un essai 10M.

## Architecture et réutilisation sans divergence

- `gen_scale.py` vérifie le SHA-256 exact de `perf/phase5/pcg/src/main.blood`
  (`5054d809…`), refuse toute mutation, puis génère
  `build/gen/src/main.blood` en réutilisant le cœur solveur PCG/stencil **octet
  pour octet** (charges, Jacobi, préparation, opérateurs `witness`/`stencil`).
  Seuls changent le namespace `p5scale`, les plafonds de calcul (`MAX_NY=1024`,
  `MAX_DOFS=4200450`), les constantes budgétaires, le texte d'usage et la queue
  `command`/`main` fournie par `src/command_tail.blood`. Le générateur reste donc
  compatible avec la source PCG épinglée et refuse toute divergence.
- La queue réutilise `apply`, les matrices locales, `force_x`, `fixed_dof`,
  `dot`, `norm`, `weighted_diagonal` et `all_finite` sans les redéfinir. Elle
  ajoute un solveur enveloppe propre à l'échelle (`solve_scale_pcg`) qui :
  - exécute des passes PCG avec les seuils inchangés : cible récursive
    `PCG_TARGET=5e-11`, acceptation sur le résidu vrai `PCG_ACCEPT=1e-10` ;
  - trace chaque passe sur stderr
    (`pass index=… iterations=… total_iterations=… reported_relative_residual=… true_relative_residual=… best_true_relative_residual=… status=restart|accept`) ;
  - repart du résidu vrai recalculé et de l'itéré courant si le résidu vrai
    dépasse `1e-10`, jusqu'à acceptation ; épuisement du budget d'itérations :
    refus `NotConverged` code 1 (message inchangé) ; stagnation : au plus 16
    passes et refus `Stagnated` code 1 après 2 passes consécutives sans
    amélioration du meilleur résidu vrai, avec diagnostic incluant passes,
    itérations, résidu vrai et meilleur résidu ;
  - recalcule le résidu vrai par **assemblage élément par élément par différences
    de déplacements** relatives au premier nœud de chaque T3 (exploitant
    l'invariance par translation rigide des lignes de `ke`), avec **sommation
    compensée de Neumaier** par degré de liberté et norme compensée. Le problème
    physique et les seuils ne changent pas ; le témoin indépendant T3 en
    `decimal` (60 chiffres) vérifie que le résidu rapporté n'est ni artificiel ni
    masqué.
- La queue ajoute aussi la sortie compacte (10 lignes stderr de trace/timing
  bornées, stdout 10 lignes, aucun tableau nodal), le travail externe `f·u`,
  l'énergie de déformation `0,5 uᵀKu`, les réactions aux trois appuis, le bilan
  global `(ΣFx, ΣFy, ΣMz)` et cinq points témoins (`left_mid`, `right_mid`,
  `left_bottom`, `right_top`, `center`). `ap` contient le `Kx` assemblé par
  différences compensées, ce qui améliore les bilans sans changer l'opérateur.
- `p5scale <witness|stencil> NY MAX_ITERATIONS` est plafonné à `ny<=1024`
  (`dofs<=4200450`) ; toute entrée invalide ou plus grande est refusée code 2,
  par exemple `ny=1026` (message d'usage `[2, 1024]`), stdout vide. Le plafond
  est préparé ; l'acceptation préflight de `ny=1024`
  (`2 100 225` nœuds, `4 194 304` T3, `4 200 450` DDL, `168 018 000` octets de
  vecteurs, exigence `1 476 886 688` octets) est vérifiée par les tests sans
  lancer le solveur. `p5scale dry NY` accepte `ny` pair jusqu'à 4096 et imprime
  le cas et le budget mémoire projeté **sans allouer de vecteurs solveur**.

### Reprises, stagnation et résidu vrai

La passe 1 de `ny=256` atteint la cible récursive en 6240 itérations ; le résidu
récursif rapporté vaut `4,983119e-11` mais le résidu vrai recalculé vaut
`1,285586e-10 > 1e-10` : une reprise repart du résidu vrai et de l'itéré courant.
La passe 2 fait 2 itérations et atteint un résidu vrai `3,532308e-11 <= 1e-10`,
accepté (total 6242 itérations). Les deux passes sont tracées sur stderr et dans
le JSON (`samples[].passes`, `passes_last`). L'ancien calcul par stencil absolu
donnait `1,286e-10` puis `3,578e-11` ; l'écart est une amélioration de précision
du recalcul, pas un relâchement : l'oracle T3 `decimal` indépendant retrouve le
même résidu vrai à mieux que `1e-12`, et le plancher reste visible dans la trace.
Une reprise non amortie est refusée explicitement par `Stagnated` au lieu de
consommer indéfiniment le budget ; une cible récursive non atteinte dans le
budget reste un refus `NotConverged`.

## Préflight propre à la voie, garde dure, délais et signaux

`scale_preflight.py` ignore le parseur et toute matrice CSR : par cas calculé,
les seules grandes allocations comptées sont les 5 vecteurs `f64` de longueur
`dofs` (`x`, `r`, `p`, `Kp`, diagonale inverse de Jacobi), soit `40·dofs`
octets. Estimation `32 Mio + 40·dofs` ; exigence `2 × estimation + 1 Gio`
(facteur de sécurité 2, réserve 1 GiB). Le préflight lit `MemAvailable` dans
`/proc/meminfo`, parcourt **tous** les ancêtres cgroup v2 depuis
`/proc/self/cgroup` jusqu'à la racine du montage (interface mémoire racine
contrôlée si présente, absente des trois fichiers tolérée seulement à la
racine), et prend le minimum entre `MemAvailable` et toutes les marges
`memory.high - memory.current` et `memory.max - memory.current`. Toute interface
partielle, mal formée ou hors hiérarchie est refusée ; le swap est enregistré
mais **jamais compté** (`swap_excluded=true`). Le build utilise sa propre
estimation de base (`64 Mio × 2 + 1 Gio`).

Chaque build (`pcg` préalable **et** `scale`, `check`) et chaque charge lourde
(comparaison `ny=128`, essais `ny<=128` des tests, `dry`, tests) passent par
`flock /tmp/catory-heavy.lock` exclusif et refont le préflight sous ce verrou.
Ne pas envelopper les tests ou le harnais dans un `flock` externe : ils prennent
eux-mêmes le verrou autour de chaque processus lourd, ce qui évite tout double
verrou. Chaque processus enfant est lancé avec une garde dure `RLIMIT_AS` :
`max(256 Mio, 4 × octets_vecteurs + 256 Mio)` pour un calcul, `256 Mio` pour
`dry` (volontairement inférieur aux 400,8 Mo projetés du cas 1582, ce qui
interdit toute allocation de ses vecteurs). Le délai mural est borné par
`case_timeout(ny)` :

```text
projeté_s = 19,222150845 s × (ny/256) × (dofs/263682)
timeout_s = min(43200, max(120, 120 + 8 × projeté_s))
```

Soit `273,777 s` à `ny=256` (contre 17,45 s mesurés), `637,988 s` à `ny=384`
(contre 67,29 s mesurés), `1346,628 s` à `ny=512` (contre 181,46 s mesurés),
`4255,832 s` à `ny=768` (contre 651,69 s mesurés), `9918,674 s` à `ny=1024`
(formule ; 2433,11 s mesurés à l'essai unique ci-dessous), puis `36232,921 s` à
`ny=1582` (plafonné à 12 h).
`dry` garde 10 s. GNU time fournit le pic RSS.

`execute_guarded` protège aussi la **fenêtre de lancement** et les signaux :
SIGINT, SIGTERM et SIGHUP sont bloqués pendant le lancement, installés en
gestionnaire qui lève `HarnessInterrupted` (code de sortie 128+signal dans
`main`) **au premier signal seulement**, puis débloqués une fois le groupe
enfant enregistré (le masque d'origine est restauré dans l'enfant avant `exec`).
Après le premier signal, les signaux suivants ou mixtes (par exemple SIGINT puis
SIGTERM, ou SIGTERM puis SIGHUP) ne lèvent plus. Un signal qui arrive **après
récolte du fils ou pendant le nettoyage** (`cleanup_active`, signal masqué ou
livré à n'importe quel point du nettoyage) n'est plus avalé : le **premier**
signal est enregistré sans lever, le groupe est tué et récolté entièrement,
puis `HarnessInterrupted` est propagé **après le nettoyage**, avant tout retour
ou relance, dans le contexte `HeavyLock`. Le masque est restauré avec le
gestionnaire non levant encore installé pour enregistrer les signaux en
attente. `cleanup_active` est armé dès `except TimeoutExpired` avant de lever,
et toute la séquence lancement/attente/lecture des statistiques est sous un
`try/finally` unique : toute sortie (succès, timeout, exception, échec de
lancement ou signal) restaure masque et gestionnaires et récolte le groupe de
session enfant enregistré (`start_new_session=True`, pgid = pid du child) par
`SIGKILL`, y compris quand le chef sort à 0 en laissant un descendant vivant.
L'absence de tout membre de ce groupe enregistré est vérifiée **avant** de
rendre la main au contexte `HeavyLock`, donc avant tout déverrouillage ; seuls
les groupes des enfants enregistrés sont visés et aucun témoin tiers n'est
touché. En cas de code de sortie non nul, le diagnostic d'erreur borné conserve
aussi la **fin** de stderr (troncature tête+queue), ce qui préserve la ligne
`PCG stagnated after 16 passes` même après les 16 lignes de trace. Les tests
couvrent timeout avec descendant, succès du chef avec descendant vivant et
témoin externe, signal dans la fenêtre de lancement, signal injecté juste avant
le `finally` après timeout (nettoyage, masque/gestionnaires restaurés, signal
propagé), six scénarios répétés trois fois sur processus légers en verrou privé
sans fuite (SIGINT, SIGTERM, SIGHUP, SIGINT+SIGTERM rapprochés, lancement mixte
SIGTERM+SIGHUP, timeout interrompu par des signaux pendant le nettoyage), plus
la propagation après sortie normale, pendant un timeout et en rafale
SIGTERM+SIGINT+SIGHUP sur le nettoyage, avec enfant/petit-enfant morts, verrou
privé libre et témoin externe intact (aucune fuite).

## SHA-256 (contenu commité et artefacts construits)

| élément | SHA-256 |
| --- | --- |
| source PCG réutilisée `pcg/src/main.blood` | `5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025` |
| binaire PCG de référence `pcg/build/pcg` | `4ee967a481a909629bb9b80734d735347e1256b1d56a3bbbf409e5c4668a73dd` |
| source générée `build/gen/src/main.blood` | `97309d882195c1c0ab6ec1113ef1b3bd65dda3caf16ff83a5bcba7dde0562e84` |
| binaire `build/scale` préparé (plafond 1024) | `fde77637556c36ec011e98a9d22ed53f538682d3d6d628046700a4b39b24d561` |
| `gen_scale.py` | `077a826b917547400295a898ed80cbe7918ad81344e83f6371d8ee2503346e2a` |
| `src/command_tail.blood` | `c308ba979b01f2aff53a55e3d1aa734e5e98f0d05a83a71a1c184c62d7ade733` |
| `scale_preflight.py` | `438a5980e9b193f4761032d75699bc113ce71f390c442777751912df92f12f3a` |
| `Makefile` | `9608bd1f9f007ab2002c0a7b631fb5d7a3e5792a2b5f83175ddcc1f5d4cec285` |
| `bench_scale.py` | `805e5c72b40753436207d929d85283eb1799b33c56f1809b0192d62955febde1` |
| `test_scale.py` | `49229c42b2d4fb00cb58c98778ffa3a9e763e14988f0254628ba01c5ecd4a249` |
| `pause_gate.py` | `eea8a931298058804fcbf5baac901d2d3015b4d6afcb52d55670a4c46fcbf7b7` |
| `results/ny768-trial-traced.json` (référence, binaire `43bdef54…`) | `34babd3384e551ad55332287c1cd0bc2e08f3a73b5a393ef97cd08f39067af57` |
| `results/ny1024-trial-traced.json` (essai unique, archive `feb14e1`) | `a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10` |
| `results/ny1024-pause.json` (décision PAUSE, garde actuel) | `cf7db04ec16db93c8d6b33339ed8fae64d6ab69769541090718da4139c75ea63` |
| `results/ny384-trial-traced.json` (historique intact) | `dcda9154ee40f63b781ef8fc0c8f22ef6158b74d7b049dfeb7d0a9bf28dbce6e` |
| `results/ny512-trial-traced.json` (historique intact) | `182a4d84a13786c127e83019fc78e29d259fda0b3232622e592b8d83e687a39a` |
| `results/ny256-trial-traced.json` (historique intact) | `c095df990c272c0eadf54b4e74b4f92eaa8ad18318aae8bcc644ab934a519c70` |
| `results/ny128-compare.json` (historique intact) | `1c75baa499f03a2dad6cd1654447c6c25c3fc541b75e0401c40fe553b1455526` |
| `results/ny256-trial.json` (historique intact) | `e1f7eac0165559e116372a7bda378fb01609aee7acaf9524ade050ec044ef546` |
| `results/dry-ny1582-budget.json` (historique intact) | `c7321876c1d1dd350797a908f08eaaf38c401f18340017d42039b31cf903b0d5` |

Chaque rapport JSON fige les SHA-256 des scripts, de la source générée et du
binaire **au moment de sa campagne**. Les rapports historiques conservent donc
les empreintes de leurs scripts d'époque, différentes des scripts courants
listés ci-dessus (par exemple harnais `d6fa03fe…` pour `ny256-trial.json`,
`62f75802…` pour `ny256-trial-traced.json`, `34a5cc2e…` pour `test_scale.py`
historique). En particulier, l'essai `ny768-trial-traced.json` (mesuré avant
`feb14e1`) garde le harnais de mesure `bench_scale.py`
`be2c998bab434b16a8980b3454034b58c3e0c7a7a99e5a97802227f4f47b3124`,
`test_scale.py`
`11e429d2a8a4a4c8f4f7257deeae9bbecce8c6ad483bf95c428fb0abc67ab28d`,
`scale_preflight.py`
`d75cb6ba0c163ce9aa199a97ac3af954b38fe23f8d0ee97fa2c8330d1a58f423`,
`gen_scale.py`
`b8d61e21ec28dfe039c15469e4d5f178f46d55414f5b6d4e2974853e28869108`
et ne contient pas `pause_gate.py` dans `harness_files_sha256` ; la porte
actuelle reste compatible avec ce rapport original `feb14e1`. Le candidat
`ny1024-trial-traced.json`, produit sous copie isolée de l'archive `feb14e1`
(`git_head` nul), porte les empreintes de cette archive :
`bench_scale.py` `1ef5f6e5…`, `test_scale.py` `7425771f…`,
`scale_preflight.py` `438a5980…`, `gen_scale.py` `077a826b…`, sans
`pause_gate.py` dans `harness_files_sha256`. La porte actuelle
(`pause_gate.py` `eea8a931…`) diffère de celle de l'archive `feb14e1`
(`3dc23b76…`) et a évalué ce candidat ainsi que la référence `ny=768` sans
modifier les seuils. Les futurs rapports `bench_scale.py` ajoutent
`pause_gate.py` à `harness_files_sha256`.
Ces rapports historiques ne sont ni réécrits ni rejoués sur le binaire courant. Le
binaire et la source générée restent dans `build/` ignoré par Git et sont
reconstruits par `make -C perf/phase5/scale scale` à partir de la source PCG
vérifiée. Un binaire reconstruit hors de ce dossier présente un SHA-256 variable
selon le chemin de construction et la source générée : pour la source
historique `a99f1508…` (campagne `ny=256`), `7d5e0c07…`, `da8b7856…` (binaire
de référence du lot `parallel/`) et `77e04cc1…` ont été observés ; pour les
sources antérieures `7d13a212…`, `27257565…` (JSON) et `f3ae25af…` (archive
Opus) ont été observés ; pour la source courante `42625cd6…`, `43bdef54…`
(JSON et build courant dans un répertoire neuf, avec cache utilisateur non
isolé) a été observé ; pour la source préparée
`97309d88…` (plafond 1024, utilisé pour l'essai unique `ny=1024` sous copie
isolée `feb14e1`), `fde77637…` a été observé.
Vérification manuelle des empreintes de binaires, sans rejouer ni modifier les
rapports : le candidat `ny=1024` de la campagne isolée `feb14e1` porte le
binaire `fde77637556c36ec011e98a9d22ed53f538682d3d6d628046700a4b39b24d561`
et la référence `ny=768` porte le binaire
`43bdef545dd5112d01d6b4e4158bd57eb7ce1f832446ad6dfe27c49211a2ac31`.
La cause de cet écart n'est pas établie et aucune valeur de SHA-256 de binaire
n'est garantie hors du dossier de build courant. Les empreintes des rapports historiques restent inchangées.

Pour la source `97309d88…` (plafond 1024) avec Blood 0.0.22, le témoin
`fde77637556c36ec011e98a9d22ed53f538682d3d6d628046700a4b39b24d561` a été
reproduit depuis une archive vierge de `6e20ea2` (également obtenu sur
`feb14e1`). Série initiale de quatre archives vierges de `6e20ea2` : trois
enchaînements avec compilation avant tout `check` (`make -C perf/phase5/scale
clean scale` ou `make -C perf/phase5/scale clean scale check`) donnent
`fde77637…` ; un enchaînement `make -C perf/phase5/scale check scale` (check
avant scale dans le même appel) donne `d737dabe…` (1 octet de `.text` et 1986
`.blood_blame` différents). Une cinquième archive vierge de `6e20ea2`, utilisée
pour confirmation avec `make -C perf/phase5/scale clean scale` puis
`make -C perf/phase5/scale check` séparé, donne `fde77637…` inchangé, soit
quatre succès au total. Le mécanisme interne de cet écart n'est pas établi.
`clean` supprime `build/` et donc les `.blood` locaux sous `build/gen` ; l'effet
de caches préexistants n'a pas été testé et le cache utilisateur n'est ni isolé
ni supprimé. Aucune empreinte de binaire n'est garantie hors de ce protocole.

## Commandes

`6e20ea2` est la référence interne des essais de ce lot. Le lecteur public
sans accès à ce commit peut partir d'une extraction vierge du lot publié
contenant ces mêmes sources (`perf/phase5/scale/` hors ce README et
`perf/phase5/pcg/` identiques, vérifiés par la phase 3). Les commandes
ci-dessous s'appliquent à cette extraction ; aucune empreinte de binaire
identique n'est promise sur d'autres environnements.

Depuis une archive vierge de `6e20ea2` (ou l'extraction vierge du lot publié
équivalent), avec un
`flock /tmp/catory-heavy.lock` par
build et le préflight strict sous ce verrou (aucun verrou externe imbriqué),
construire d'abord le PCG préalable (source et binaire épinglés), puis `scale`
avec `clean scale` avant tout `check` et `check` dans un appel séparé :

```sh
flock /tmp/catory-heavy.lock bash -c \
  'set -e; python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/scale\"); import scale_preflight as p; p.preflight_build()" && make -C perf/phase5/pcg pcg'
flock /tmp/catory-heavy.lock bash -c \
  'set -e; python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/scale\"); import scale_preflight as p; p.preflight_build()" && make -C perf/phase5/scale clean scale'
flock /tmp/catory-heavy.lock bash -c \
  'set -e; python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/scale\"); import scale_preflight as p; p.preflight_build()" && make -C perf/phase5/pcg check'
flock /tmp/catory-heavy.lock bash -c \
  'set -e; python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/scale\"); import scale_preflight as p; p.preflight_build()" && make -C perf/phase5/scale check'
python3 -m unittest discover -s perf/phase5/scale -v
python3 -I perf/phase5/scale/bench_scale.py --ny 128 --compare-pcg --repeat 3 \
  --out perf/phase5/scale/results/ny128-compare-replay.json
python3 -I perf/phase5/scale/bench_scale.py --ny 256 --repeat 1 \
  --out perf/phase5/scale/results/ny256-trial-traced-replay.json
python3 -I perf/phase5/scale/bench_scale.py --ny 384 --repeat 1 \
  --out perf/phase5/scale/results/ny384-trial-traced-replay.json
python3 -I perf/phase5/scale/bench_scale.py --ny 512 --repeat 1 \
  --out perf/phase5/scale/results/ny512-trial-traced-replay.json
python3 -I perf/phase5/scale/bench_scale.py --ny 768 --repeat 1 \
  --out perf/phase5/scale/results/ny768-trial-traced-replay.json
python3 -I perf/phase5/scale/bench_scale.py --dry-ny 1582 \
  --baseline-report perf/phase5/scale/results/ny768-trial-traced.json \
  --out perf/phase5/scale/results/dry-ny1582-budget-replay.json
# Décision de PAUSE sur l'essai unique ny=1024 (archive feb14e1) et la
# référence ny=768 ; code 1 attendu (PAUSE), sortie inédite dans un répertoire
# temporaire puis comparée à la décision versionnée :
(
  set -e
  cd perf/phase5/scale
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  rc=0
  python3 -I pause_gate.py \
    --candidate results/ny1024-trial-traced.json \
    --baseline results/ny768-trial-traced.json \
    --out "$tmp/ny1024-pause-replay.json" || rc=$?
  test "$rc" -eq 1
  cmp "$tmp/ny1024-pause-replay.json" results/ny1024-pause.json
)
flock /tmp/catory-heavy.lock bash -c \
  'python3 -I -c "import sys; sys.path.insert(0,\"perf/phase5/scale\"); import scale_preflight as p; p.preflight_memory(1582, allocated=False)" && perf/phase5/scale/build/scale dry 1582'
```

`--out` refuse d'écraser tout fichier existant : les noms `*-replay.json` ci-dessus
doivent être inédits (y compris les rejeux `ny384-trial-traced-replay.json`,
`ny512-trial-traced-replay.json` et `ny768-trial-traced-replay.json`) ; les
rapports historiques `ny128-compare.json`, `ny256-trial.json`,
`dry-ny1582-budget.json` et `ny256-trial-traced.json`, ainsi que les rapports
mesurés `ny384-trial-traced.json`, `ny512-trial-traced.json`,
`ny768-trial-traced.json`, `ny1024-trial-traced.json` et la décision
`ny1024-pause.json`, restent distincts et intacts. Ni les tests ni le harnais ne sont enveloppés dans un
`flock` externe : le code prend lui-même le verrou autour de chaque charge
lourde (aucun double verrou, verrou non conservé entre paliers). Les sorties
brutes et fichiers temporaires sont supprimés ; les
JSON nettoyés conservent seulement les mesures et empreintes, sans chemin privé
(les champs `stdout_path`/`stderr_path` historiques pointent vers des fichiers
temporaires éphémères supprimés).

## Résultats mesurés (machine partagée, 1 fil Blood explicite)

### Essai `ny=256` tracé de la vague précédente (`ny256-trial-traced.json`)

`131 841` nœuds, `262 144` T3, `263 682` DDL, `263 679` libres. 1 fil Blood
(`BLOOD_THREADS=1`, `CATORY_THREADS=1`), binaire `77e04cc1…`, source générée
`a99f1508…`, harnais `62f75802…`, sources PCG inchangées. Préflight sous verrou
et garde `RLIMIT_AS=310 624 576` octets, délai borné `273,777 s` ; charge
avant/après `[1,79, 2,27, 2,51]` / `[1,48, 2,14, 2,46]`. **17,45 s** murales,
résolution `17,4403 s`, **RSS pic 11,9 Mio**, `6 242` itérations, résidu
récursif `3,518493e-11`, **résidu vrai `3,532308e-11`** ; trace : passe 1
`6240` itérations, vrai `1,285586e-10` (`restart`) ; passe 2 `2` itérations,
vrai `3,532308e-11` (`accept`). Travail `317,443606 J`, énergie
`158,721803 J`, rapport exact `0,999947358` ; réactions `rx_middle=4,57e-5 N`,
`ry_middle=2,06e-5 N`, `rx_top=-4,47e-5 N` ; bilan
`(-2,91e-8 N, 2,92e-8 N, 4,14e-8 N·m)` ; écart max des 5 témoins à
l'analytique `1,50e-3` (marche T3 au coin, tolérance `5e-3`). Tous les contrôles
passent, empreinte de sortie
`c81306131a4f7a62857099d56573c11fa64959c3b44bb2b233f085fa83e598f0`.

### Essais `ny=384` puis `ny=512` tracés sur le binaire final

Les deux essais complets séquentiels ont été lancés une seule fois chacun, dans
l'ordre, sous le verrou et le préflight strict hôte + tous ancêtres cgroup
(charge avant/après et empreintes dans les JSON ; préflight strict seulement
avant le calcul, pas de préflight après), avec `BLOOD_THREADS=1`,
`CATORY_THREADS=1`, seuils inchangés `PCG_TARGET=5e-11` et `PCG_ACCEPT=1e-10`,
garde `RLIMIT_AS` et délai borné adaptés. Aucun calcul au-delà de `ny=512`
lors de cette vague.

- **`ny=384`** (`ny384-trial-traced.json`) : `296 065` nœuds, `589 824` T3,
  `592 130` DDL, `592 127` libres ; préflight `16 965 763 072` octets
  disponibles pour `1 188 221 088` requis (marge `15 777 541 984`), garde
  `RLIMIT_AS=363 176 256` octets, délai `637,988 s` ; **67,29 s** murales,
  résolution `67,2687 s`, **RSS pic 24,4 Mio** (`24 964` Kio), **9 406
  itérations**, résidu récursif `3,679371e-11`, **résidu vrai
  `3,740616e-11`**. Trace : passe 1 `9 403` itérations, vrai
  `2,665101e-10` (`restart`) ; passe 2 `3` itérations, vrai `3,740616e-11`
  (`accept`). Travail `317,452889 J`, énergie `158,726445 J`, rapport exact
  `0,999976602` ; réactions `rx_middle=1,02e-4 N`, `ry_middle=5,52e-5 N`,
  `rx_top=-1,00e-4 N` ; bilan `(-4,34e-8 N, 4,38e-8 N, 6,23e-8 N·m)` ; écart
  max des 5 témoins à l'analytique `7,24e-4` (tolérance `5e-3`). Tous les
  contrôles passent, sortie SHA `0f46f10a…`, charge `[1,49, 2,35, 2,74]` →
  `[1,28, 2,10, 2,62]`.
- **`ny=512`** (`ny512-trial-traced.json`), lancé après conformité et marge
  mémoire confirmées du `ny=384` : `525 825` nœuds, `1 048 576` T3,
  `1 051 650` DDL, `1 051 647` libres ; préflight `17 382 031 360` octets
  disponibles pour `1 224 982 688` requis (marge `16 157 048 672`), garde
  `RLIMIT_AS=436 699 456` octets, délai `1346,628 s` ; **181,46 s** murales,
  résolution `181,4235 s`, **RSS pic 41,9 Mio** (`42 884` Kio), **12 527
  itérations**, résidu récursif `3,781206e-11`, **résidu vrai
  `3,976261e-11`**. Trace : passe 1 `12 523` itérations, vrai
  `4,629179e-10` (`restart`) ; passe 2 `4` itérations, vrai `3,976261e-11`
  (`accept`). Travail `317,456139 J`, énergie `158,728070 J`, rapport exact
  `0,999986838` ; réactions `rx_middle=1,81e-4 N`, `ry_middle=9,23e-5 N`,
  `rx_top=-1,80e-4 N` ; bilan `(-5,80e-8 N, 5,79e-8 N, 8,21e-8 N·m)` ; écart
  max des 5 témoins à l'analytique `4,30e-4` (tolérance `5e-3`). Tous les
  contrôles passent, sortie SHA `772bd67c…`, charge `[1,18, 2,07, 2,61]` →
  `[1,99, 2,02, 2,49]`.
- **Marge mémoire** : le pic RSS reste très inférieur à la garde `RLIMIT_AS`
  et au modèle de préflight aux deux paliers (24,4/346,4 Mio à `ny=384`,
  41,9/416,5 Mio à `ny=512` ; marge disponible > 15 Gio). Aucun refus ni
  stagnation ; le témoin analytique reste sous tolérance et le résidu vrai
  sous `1e-10`.

### Essai `ny=768` tracé sur le binaire final

Essai unique, complet, séquentiel, un processus et un fil (`BLOOD_THREADS=1`,
`CATORY_THREADS=1`), lancé après les essais `ny=384`/`ny=512` et la validation
de leurs marges ; aucun calcul `ny=1024` n'avait été lancé à ce stade. Construit
sous un seul `flock` et le préflight de build, puis charge sous le verrou et le préflight
strict hôte + tous ancêtres cgroup (swap exclu), avec `RLIMIT_AS` et délai
adaptés ; seuils inchangés `PCG_TARGET=5e-11` et `PCG_ACCEPT=1e-10`.

- **`ny=768`** (`ny768-trial-traced.json`) : `1 181 953` nœuds, `2 359 296` T3,
  `2 363 906` DDL, `2 363 903` libres ; préflight `12 196 864 000` octets
  disponibles (dont `memory.high` niveau 2, `MemAvailable` hôte
  `18 383 347 712`) pour `1 329 963 168` requis (marge `10 866 900 832`,
  vecteurs `94 556 240` octets), garde `RLIMIT_AS=646 660 416` octets, délai
  `4255,832 s` ; **651,69 s** murales, résolution `651,5864 s`, **RSS pic
  92,0 Mio** (`94 212` Kio ; garde ~6,7× le RSS, délai ~6,5× le mesuré),
  **19 621 itérations**, résidu récursif `4,884282e-11`, **résidu vrai
  `5,475648e-11`**. Trace : passe 1 `19 616` itérations, vrai `1,082170e-9`
  (`restart`, reprise de longueur `19 616`), passe 2 `5` itérations, vrai
  `5,475648e-11` (`accept`). Travail `317,458460 J`, énergie `158,729230 J`,
  rapport exact `0,999994151` ; réactions `rx_middle=4,0938e-4 N`,
  `ry_middle=1,9317e-4 N`, `rx_top=-4,0823e-4 N` ; bilan
  `(-8,70e-8 N, 8,70e-8 N, 1,23e-7 N·m)` ; écart max des 5 témoins à
  l'analytique `2,05e-4` (tolérance `5e-3`). Tous les contrôles passent, sortie
  SHA `60e95b92…`, charge `[2,22, 3,21, 3,10]` → `[1,98, 2,37, 2,71]`.
- **Tendance versus `ny²`** : de `ny=512` à `ny=768`, `ny²` et `dofs` croissent
  d'environ `2,25×` ; les réactions croissent de `2,259×` (`rx_middle`),
  `2,094×` (`ry_middle`) et `2,266×` (`rx_top`), cohérentes avec la tendance
  `ny²` ; le RSS passe de `41,9` à `92,0 Mio` (`2,20×`, proche des DDL) ; les
  itérations passent de `12 527` à `19 621` (`1,566×`, sous-linéaire en `ny²`)
  et le temps de `181,46` à `651,69 s` (`3,59×`, cohérent avec
  itérations × DDL ≈ `3,52×`). L'énergie reste constante (`~158,73 J`,
  rapport exact `0,999994`) et le travail double l'énergie.
- **Contrôles et limites** : refus `ny=770` code 2, stdout vide, message
  `[2, 768]` ; source PCG `5054d809…` et binaire PCG `4ee967a4…` vérifiés ;
  suite `20/20` OK. Aucune archive antérieure réécrite ; aucun calcul `1024`,
  aucune prétention au palier 10M, aucune extrapolation causale des temps sur
  machine partagée.

### Essai unique `ny=1024` tracé (archive `feb14e1`) et décision de PAUSE

Essai unique, `--repeat 1`, séquentiel à un fil (`BLOOD_THREADS=1`,
`CATORY_THREADS=1`), lancé une seule fois sans relance ni interruption depuis
une copie isolée hors Git de l'archive `feb14e14ea3bf8ab5f53d59683b2e8e0906d0cd8`
(base complète) ; code 0, `passed=true`, `failures=[]`, provenance
`git_head=null`. Source PCG `5054d809…` inchangée, source générée `97309d88…`,
binaire `fde77637…`. Répétition unique (`--repeat 1`) : aucune preuve de
déterminisme par second calcul, même si le contrôle de cohérence interne
`determinism_stdout_sha_equal=true` est vrai ; le SHA de stdout (`a977ebf4…`)
n'est pas revérifiable après suppression de la sortie brute. Contrôles
effectués sans oracle nodal complet (sortie compacte) et rapport des erreurs
sans conclusion physique. Aucun autre calcul `ny=1024` n'est lancé dans ce lot.

- **`ny=1024`** (`ny1024-trial-traced.json`) : `2 100 225` nœuds, `4 194 304`
  T3, `4 200 450` DDL, `4 200 447` libres ; préflight strict hôte + 8 niveaux
  cgroup, swap exclu : `17 575 616 512` octets disponibles pour
  `1 476 886 688` requis (marge `16 098 729 824`), garde `RLIMIT_AS=940 507 456`
  octets, délai `9918,674 s` ; **2433,11 s** murales (résolution `2432,929 s`,
  `guarded_monotonic_s=2433,119 s`, utilisateur `2432,39 s`, système `0,1 s`),
  **RSS pic 162,0 Mio** (`165 880` Kio), **41 363 itérations**, résidu récursif
  `4,715652e-11`, **résidu vrai `6,528116e-11`** (excès vs récursif
  `4,514302e-11`, sous les seuils `8e-11` et `5e-11`). Trace : passe 1
  `26 187` itérations, vrai `1,913536e-9` (`restart`) ; passe 2 `15 169`
  itérations, total `41 356`, vrai `2,105707e-9` (`restart`, meilleur résidu
  inchangé à `1,913536e-9`, donc passe non améliorante) ; passe 3 `7`
  itérations, total `41 363`, vrai `6,528116e-11` (`accept`). Réactions brutes
  `rx_middle=-1,4266e-7 N`, `ry_middle=9,3171e-8 N`, `rx_top=-4,0139e-8 N` ;
  bilan `(-1,1611e-7 N, 1,1616e-7 N, 1,6474e-7 N·m)` ; travail
  `317,459273 J`, énergie `158,729636 J`, ratio `0,999996709` ; écart max des
  5 témoins à l'analytique `1,2108e-4` (tolérance `5e-3`). Charge
  `[1,58, 2,35, 2,74]` → `[1,29, 1,27, 1,43]`. Sortie SHA `a977ebf4…`
  (non revérifiable après suppression de la sortie brute). La cause des
  réactions mesurées proches de zéro (`~1e-7 N`) n'est pas établie : le bruit
  d'arrondi n'est qu'une hypothèse, d'autres erreurs algébriques restent
  possibles ; les rapports entre ces valeurs ne portent aucune conclusion
  physique.
- **Décision de PAUSE** (`ny1024-pause.json`, code `1`, `decision=PAUSE`,
  `pause_required=true`, `authorizes_10m=false`,
  `automatic_10m_authorization=false`, seuils inchangés) : trois motifs
  déclenchés, sans extrapolation :
  1. **stagnation** : la passe 2 n'améliore pas le meilleur résidu vrai
     (`2,105707e-9` contre `1,913536e-9`) ; la détection d'une passe
     non améliorante comme stagnation (absente de `feb14e1`) a été ajoutée
     à la porte entre l'archive `feb14e1` et le rapport de décision ; cette
     chronologie est déduite des dates (commits et fichier de rapport), sans
     horodatage direct du départ du calcul. La porte initiale `feb14e1`
     donnait déjà `PAUSE` sur les deux autres motifs (`iterations_above_30000`,
     `normalized_reaction_outside_20pct_vs_ny768`), sans `stagnation` ;
  2. **plus de 30 000 itérations** : `41 363` ;
  3. **réactions normalisées `/ny²` hors ±20 % vs `ny=768`** : les trois
     rapports normalisés valent environ `-0,000196`, `0,000271` et `0,0000553`
     (soit ~`1e-4×` la référence), très en dessous de la bande `[0,8; 1,2]` ;
     la cause des réactions proches de zéro n'est pas établie (bruit
     d'arrondi seulement hypothèse, autres erreurs algébriques possibles) :
     ces rapports comparent des valeurs de magnitudes très différentes,
     `1,9e-4` à `4,1e-4 N` pour `ny=768` contre l'ordre de `1e-7 N` pour
     `ny=1024`, et ne concluent rien physiquement.
- **Non déclenchés** : résidu vrai `6,528116e-11 <= 8e-11`, excès
  `4,514302e-11 <= 5e-11`, 3 passes (limite `<= 3`), temps `2433,119 s <=
  3200 s`, RSS `165 880 Kio <= 256 000 Kio`, préflight et contrôles valides,
  identité/schéma valides. Seule la **décision PAUSE** (sortie de
  `pause_gate.py`) a été reproduite vers un autre chemin : sortie identique
  octet pour octet (SHA-256
  `cf7db04ec16db93c8d6b33339ed8fae64d6ab69769541090718da4139c75ea63`), code
  `1` ; la mesure `ny=1024` elle-même n'a pas été reproduite. Écrasement
  refusé code `2`. Tests unitaires du garde seuls : **25/25 OK** ; aucun
  rejeu du solveur ni montée en charge. Aucun palier 10M ni `ny=1582` n'est
  lancé.

### Rapports historiques conservés (binaires `95e66870…` et `77e04cc1…`)

Ils ne sont pas réécrits et gardent leurs empreintes ci-dessus. L'ancien essai
`ny=256` (`ny256-trial.json`) donnait 19,23 s, `6 242` itérations, résidu vrai
`3,578043e-11` avec l'ancien recalcul stencil absolu (passe 1 `1,286e-10` non
tracée dans ce rapport) ; limites identiques. L'ancienne comparaison `ny=128`
(`ny128-compare.json`, 3 tours alternés) : `3 107` itérations, résidu vrai
`5,763809e-11`, écarts témoins nuls, énergie `1,19e-11` ; le binaire de la
campagne précédente redonne `3 107` itérations, résidu vrai `5,762825e-11` (PCG séquentiel
`5,763809e-11`, oracle Python `7,48e-16` d'écart), témoins et réactions nuls,
énergie `5,9e-14`, et la suite de tests vérifie cette comparabilité. L'ancien
`dry-ny1582-budget.json` reste valable : `5 010 195` nœuds, `10 010 896` T3,
`10 020 390` DDL, `400 815 600` octets de vecteurs, exigence
`1 942 481 888` octets, garde `268 435 456` octets inférieure aux vecteurs ;
projection historique de `dry-ny1582-budget.json` : `38 574` itérations /
~`4 514 s` en linéaire `ny`, ou `237 207` / ~`27 759 s` en linéaire `dofs` ;
elle provient de `ny256-trial.json`, rapport **non tracé** (sans trace de
passes), et non d'un essai tracé. Projections indicatives actualisées à partir
de l'essai **tracé** `ny768-trial-traced.json` (à re-mesurer, sans prétention
au palier 10M) : ~`40 417` itérations / ~`5 689 s` en linéaire `ny`, ou
~`83 172` / ~`11 708 s` en linéaire `dofs`. Aucun calcul `ny>256` n'avait été
lancé lors de la vague précédente ; les essais `ny=384`, `ny=512` et `ny=768`
ci-dessus ont ensuite été exécutés séparément ; l'essai unique `ny=1024` a
été exécuté depuis l'archive `feb14e1` et a conduit à la PAUSE ci-dessus.

## Tests

`python3 -m unittest discover -s perf/phase5/scale -v` : **48 tests** au
total, aucun saut dans la suite complète. Couvrent : source PCG exacte et refus
de mutation ; génération conforme et présence des bornes/trace (plafonds
`MAX_NY=1024`, `MAX_DOFS=4200450`) ; porte de PAUSE explicite (`pause_gate.py`)
sur rapports synthétiques `ny=1024` vs `ny=768` : résidu vrai/excès quadratique,
passes et stagnation, itérations, temps, RSS, réactions normalisées `/ny²`
±20 %, préflight refusé/absent et contrôle en échec, sans jamais d'autorisation
automatique 10M, et contre-exemples stricts : passes vides, dernière passe
`not_converged`, passe non améliorante, résidu `NaN` non masqué par
l'échantillon, résidus contradictoires, `wall_s` absent, déterminisme faux,
référence `ny=768` en échec, rapport `ny=768` renommé `1024` (dimensions/DDL),
`validation:null` sans exception, types/champs requis sur les deux JSON, refus
code 2 sans sortie ni autorisation ; comparaison `ny=2,4,8,16` et `ny=128`
(2 tours) au PCG séquentiel exact ; oracle T3 `decimal` indépendant du résidu
vrai (`ny=8,16`) ; mode témoin ; sortie compacte 10 lignes sans table nodale et
trace de passe acceptée ; `dry 1582` sous garde inférieure aux vecteurs ; refus
d'arguments (**19 cas**), refus `ny=1026` avec message `[2, 1024]`,
acceptation préflight de `ny=1024` (`4 200 450` DDL) sans lancement, `ny=768`
accepté par le préflight, refus `dry` invalides ; non-convergence
`ny=8, max=1` et `ny=16, max=350` (code 1, stdout vide) ; rejet des traces de
passe mal formées/non acceptées ; préflight avec ancêtres cgroup, marge
haute/max, interface partielle, swap exclu, meminfo basse ; comptage des
allocations et plafonds ; garde `RLIMIT_AS` active ; timeout tuant et récoltant
le groupe avec descendant ; signal dans la fenêtre de lancement ; six scénarios
de signaux répétés trois fois sur processus légers en verrou privé sans fuite
(SIGINT, SIGTERM, SIGHUP, signaux mixtes, lancement, timeout interrompu pendant
le nettoyage), propagation après sortie normale, timeout et rafale
SIGTERM+SIGINT+SIGHUP pendant le nettoyage avec témoin externe intact ;
diagnostic final `Stagnated` conservé malgré une longue stderr,
y compris régression à 9 passes dont stderr dépasse légèrement 2000 octets
(`seed` sur la fin et sortie bornée à 2000) ; modèle de délai borné et croissant
aux paliers futurs ; porte de PAUSE : résidus négatifs ou invalides jamais
utilisés pour calculer l'excès (`-1e200` sans exception), statut contenant un
substitut Unicode isolé `U+D800` échappé en JSON ASCII strict sans
`UnicodeEncodeError` (CLI et `--out`), borne brute `peak_rss_kib <= 256000`
(`256040` Kio arrondi à `250,0` Mio déclenche quand même), cohérence d'arrondi
(`400000` Kio contradictoire avec `250,0` Mio refusé), `guarded_monotonic_s >
3200`, SHA-256 tout zéro refusé, non-amélioration de la référence `ny=768`,
exactement un échantillon `ny=1024`, entiers énormes et résidus `1e200` sans
exception avec sortie JSON numérique finie et PAUSE explicite, compatibilité du
rapport original `ny=768` de `1317359` (et des rapports `feb14e1`).

## Critères de PAUSE explicites avant tout 10M (`pause_gate.py`)

La porte `pause_gate.py` lit seulement deux rapports JSON déjà produits
(`ny=1024` candidat et `ny=768` référence), sans lancer de calcul et sans
toucher aux seuils physiques `PCG_TARGET=5e-11` et `PCG_ACCEPT=1e-10`. Elle est
en échec fermé et déclenche `pause_required=true` si au moins un critère est
vrai :

- résidu vrai `ny=1024` `> 8e-11`, ou excès
  `sqrt(max(0, vrai² − récursif²)) > 5e-11` ;
- plus de `3` passes, ou trace de stagnation (`stagnated`) ;
- plus de `30 000` itérations ;
- temps mural, résolution ou `guarded_monotonic_s` `> 3 200 s` ;
- RSS pic brut `peak_rss_kib > 256000` (250 Mio ; cohérence d'arrondi avec
  `peak_rss_MiB` exigée) ;
- réaction normalisée par `ny²` hors de `±20 %` par rapport à `ny=768` (pour
  chacune de `rx_middle`, `ry_middle`, `rx_top`) ;
- préflight (ou préflight de build) refusé/absent sur l'un des deux rapports,
  ou tout contrôle en échec, rapport incomplet/mal formé ou identité `ny=1024`
  vs `ny=768` invalide.

La validation est stricte et en échec fermé sur **les deux JSON** : schéma,
`kind`, provenance (source PCG épinglée inchangée, empreintes de harnais),
`case` avec géométrie exacte attendue pour `ny` (`nx=2·ny`, `nodes`, `elements`,
`dofs`, `free_dofs`), échantillons non vides avec `wall_s`, `solve_ns`,
`guarded_monotonic_s`, itérations, résidus finis, `peak_rss_MiB` cohérent avec
l'arrondi de `peak_rss_kib` brut, `output_sha256` non nul et `passes` non vides
(un seul échantillon `ny=1024` exigé par le protocole), `parsed_last` complet
(en-tête, résidus, réaction, bilan, témoins), `validation_last` (et
`validation` d'échantillon si présent), `passed`/`failures`, déterminisme vrai,
préflight et préflight de build, `hard_guard`, SHA-256 non nuls (provenance,
harnais et sortie). La trace de passes exige des index séquentiels, des totaux
cumulatifs, le dernier statut `accept`, et un meilleur résidu strictement
améliorant à chaque passe (passe non améliorante => `stagnation`, y compris
sur la référence `ny=768`) ; une passe finale `not_converged` ou un contrôle en
échec => `check_failed`. Les entiers énormes (> 2^63−1), résidus négatifs
(dont `-1e200`) et résidus `1e200` sont refusés ou mis en PAUSE sans exception,
sans calcul d'excès sur un résidu négatif ou invalide, avec une sortie JSON
ASCII stricte (`ensure_ascii=True`, chaînes et substituts isolés échappés) et
numériquement finie. Les résidus
et itérations de `parsed_last` doivent concorder avec le dernier échantillon et
la dernière passe ; un résidu `NaN` dans `parsed_last` n'est jamais masqué par
un échantillon fini. Une référence `ny=768` en échec, des dimensions/DDL de
`ny=768` sous un nom `ny=1024` ou `validation:null` déclenchent la PAUSE sans
exception. Aucun seuil PAUSE ou solveur n'est modifié.

Même sans déclenchement (`pause_required=false`), la sortie porte toujours
`authorizes_10m=false` et `automatic_10m_authorization=false` avec la décision
`NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY` : aucune autorisation automatique de
l'essai 10M n'est possible. La sortie enregistre les SHA-256 et tailles des
deux JSON lus, ainsi que le SHA-256 de `pause_gate.py` (`inputs`). Codes : `0`
sans déclenchement (revue manuelle seulement), `1` PAUSE requise, `2` entrée
illisible/mal formée ou refus d'écraser (refus = PAUSE, jamais autorisation).
La porte a été exécutée sur le vrai rapport `ny=1024` (archive `feb14e1`) et la
référence `ny=768`, avec code `1` et décision `PAUSE` (trois motifs
ci-dessus) ; les critères restent testés sur des rapports synthétiques légers
sous verrou privé, sans solveur.

## Limites et suites

- Plafond de calcul **préparé** à `ny=1024` (`MAX_NY=1024`,
  `MAX_DOFS=4200450`) ; un seul essai `ny=1024` a été exécuté depuis l'archive
  `feb14e1`, aucun autre calcul `ny>128` dans ce lot, aucune mesure directe 10M
  ni validation de la loi d'échelle. Les essais `ny=384`, `ny=512`, `ny=768`
  et l'essai unique `ny=1024` sont séquentiels et sur machine partagée ; la
  formule de délai reste prévisionnelle pour les paliers futurs.
- Résolution séquentielle à 1 fil Blood uniquement ; pas de parallélisme CPU,
  GPU ni distribué ici. `ny=256` a été mesuré une fois, `ny=384`, `ny=512` et
  `ny=768` une fois chacun sur machine partagée (charges ~1,2–3,2), sans liaison
  CPU ; `ny=128` 3 tours historiques et 2 tours de test. Les temps absolus ne
  sont pas comparés causalement entre campagnes.
- La stagnation est bornée par construction (16 passes, 2 passes sans
  amélioration) mais aucun cas naturel ne l'a déclenchée dans les tailles
  `<=768` ; les tests vérifient la présence du refus/diagnostic (dont 9 passes
  légèrement au-delà de 2000 octets de stderr) et la stricte validation des
  traces, pas un déclenchement artificiel sur le binaire.
- Le résidu vrai amélioré est vérifié par oracle `decimal` sur petits maillages
  et par comparabilité PCG `ny=128` ; les résidus `ny=256`, `ny=384`, `ny=512`
  et `ny=768` n'ont pas d'oracle nodal complet faute de sortie nodale (sortie
  compacte volontaire).
- La sortie est compacte et `O(1)` ; un futur pilote devra échanger des vecteurs
  binaires (pas de texte nodal) pour comparer une solution complète à grande
  taille. La trace est bornée à 16 lignes de passe + 1 ligne timing.
- Mesures sur machine partagée ; les rapports historiques restent distincts des
  nouveaux rapports tracés et ne sont pas remesurés.
- La porte exige exactement un échantillon pour le candidat `ny=1024` (essai
  unique) et lit le RSS brut `peak_rss_kib` ; les champs `peak_rss_MiB`
  historiques restent contrôlés pour cohérence d'arrondi. Aucun déclenchement
  de PAUSE ne vaut autorisation automatique 10M.
- **Contention possible (non démontrée)** : la machine est partagée et un autre
  worker restait actif hors périmètre ; pendant la fenêtre du `ny=768`, des tests
  `scale` en copie externe ont été arrêtés à `110 s` après un échec non
  diagnostiqué. Aucun chemin interne n'est identifié et aucun impact causal sur
  l'essai `ny=768` n'est affirmé (tous ses contrôles passent, `651,69 s` pour un
  délai de `4255,832 s`) ; la suite `scale` sur le build courant a été vérifiée
  après : **20/20 OK en 15,753 s**, sans rejeu lourd.
- **Reproductibilité du binaire temporaire** : `fde77637…` a été reproduit
  depuis une archive vierge de `6e20ea2` (également obtenu sur `feb14e1`) avec
  compilation avant tout `check` : trois archives de la série initiale
  (`clean scale` ou `clean scale check`) et une cinquième archive de
  confirmation avec `clean scale` puis `check` séparé donnent ce témoin, soit
  quatre succès au total ; l'enchaînement `check scale` donne `d737dabe…`
  (1 octet `.text` et 1986 `.blood_blame`
  différents, mécanisme inconnu). `clean` supprime `build/` et les `.blood`
  locaux sous `build/gen` ; l'effet de caches préexistants n'a pas été testé et
  le cache utilisateur n'est ni isolé ni supprimé.

### Mesures ultérieures prévues

1. Paliers croissants suivants sous le même verrou/préflight/garde : l'essai
   unique `ny=1024` a déclenché la PAUSE (`ny1024-pause.json`, trois motifs) ;
   aucun palier `ny=1582` ni 10M avant revue humaine explicite des motifs,
   validation du modèle mémoire (5 vecteurs + base) et du budget temporel ;
   enregistrer RSS pic vs octets d'allocations,
   itérations vs `ny`/`dofs`, temps de stencil et de réduction. Les paliers
   `ny=384`, `ny=512` et `ny=768` sont déjà mesurés ci-dessus.
2. Parallélisme CPU du PCG stencil (partitionnement par blocs de lignes avec
   halos, réductions `dot`/normes reproductibles, Jacobi par bloc), seuil
   séquentiel, nombre de fils configurable ; balayage 1/2/4/8/16 fils et cœurs
   disponibles avec témoin séquentiel, temps d'assemblage/résolution/total,
   mémoire et accélération, chaque configuration sous le même verrou et le même
   préflight.
3. Avant tout 10M : la porte `pause_gate.py` a rendu `PAUSE` sur l'essai
   unique `ny=1024` et `ny=768-trial-traced.json` ; corriger ou trancher les
   trois motifs en revue humaine, confirmer la projection temporelle et les
   paliers suivants, vérifier reprise/refus aux grandes tailles, et seulement
   ensuite `ny=1582` dans une vague dédiée avec préflight et garde adaptés à la
   mesure. Aucun déclenchement de PAUSE ne vaut autorisation automatique 10M.

## Fichiers publiables

**20 fichiers publiables** du lot (hors `build/`, `__pycache__/` et journal privé
`perf/phase5/JOURNAL.md`) :

- `perf/phase5/scale/.gitignore`
- `perf/phase5/scale/Makefile`
- `perf/phase5/scale/README.md`
- `perf/phase5/scale/workspace.blood`
- `perf/phase5/scale/gen_scale.py`
- `perf/phase5/scale/scale_preflight.py`
- `perf/phase5/scale/bench_scale.py`
- `perf/phase5/scale/test_scale.py`
- `perf/phase5/scale/pause_gate.py`
- `perf/phase5/scale/src/package.blood`
- `perf/phase5/scale/src/command_tail.blood`
- `perf/phase5/scale/results/ny128-compare.json` (historique)
- `perf/phase5/scale/results/ny256-trial.json` (historique)
- `perf/phase5/scale/results/dry-ny1582-budget.json` (historique)
- `perf/phase5/scale/results/ny256-trial-traced.json` (historique)
- `perf/phase5/scale/results/ny384-trial-traced.json` (historique intact)
- `perf/phase5/scale/results/ny512-trial-traced.json` (historique intact)
- `perf/phase5/scale/results/ny768-trial-traced.json` (référence, binaire `43bdef54…`)
- `perf/phase5/scale/results/ny1024-trial-traced.json` (essai unique, archive `feb14e1`)
- `perf/phase5/scale/results/ny1024-pause.json` (décision PAUSE, garde actuel)
