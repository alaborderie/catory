# Rendu scientifique hors ligne `ui/bloodshot`

Film et preuve 3D produits par [Bloodshot](https://github.com/anomalyco/bloodshot)
0.1.1 à partir des vrais états calculés. Distinct de
l'[application interactive](../native/README.md) (`pkg/ui`). Aucune physique
n'est calculée ici. Entrées : [export GLB](../glb/README.md) et
[pont texte](../bridge/README.md). Prototype local, observé sous Linux x86_64 ;
ce n'est pas une validation.

## Commandes (depuis la racine du ZIP extrait ou du dépôt)

Ni `.git`, ni `tools/`, ni états calculés ne sont nécessaires : les commandes
produisent les entrées du jeu `e3d01d9`, puis le rendu. Linux x86_64 avec
Blood 0.0.22 dans `~/.local/bin/blood` (sinon `make ... BLOOD=/chemin/blood`),
Python 3 (essayé : 3.15.3), `flock`, `make`, Clang avec C23, `glslc`, `ffmpeg`,
`git`, `curl`, `unzip`, `rsync`, `apt-get`, `dpkg-deb`, `/usr/bin/time`,
`systemd-run --user`, un GPU Vulkan et les bibliothèques d'exécution que
`setup.sh` vérifie.

```sh
chmod +x ui/bloodshot/scripts/*.sh               # si l'extraction a perdu les droits
flock /tmp/catory-heavy.lock make -C solid solid
flock /tmp/catory-heavy.lock make -C plane plane
python3 ui/glb/run.py --output ui/glb/out/e3d01d9
python3 ui/bridge/run.py at2-strip 300 ui/bridge/out/e3d01d9/at2.txt
ui/bloodshot/scripts/setup.sh                    # dépendances, réseau requis une fois
ui/bloodshot/scripts/render.sh e3d01d9 stills    # 7 PNG 1920×1080 dans ui/bloodshot/out/e3d01d9/stills
ui/bloodshot/scripts/render.sh e3d01d9 movie     # ui/bloodshot/out/e3d01d9/catory.mp4
ui/bloodshot/scripts/verify.sh e3d01d9           # tests + deux rendus identiques au bit près
```

`ui/glb/run.py` et `ui/bridge/run.py` prennent le verrou eux-mêmes : ne pas les
préfixer par `flock`. S'ils le signalent occupé, les relancer.

Le premier argument, obligatoire, nomme un manifeste suivi `data/<nom>.json`
(`e3d01d9`, `ba421d3` ou `historique`) ; les sorties vont dans `ui/bloodshot/out/<nom>/`.
Le jeu `historique` est facultatif et n'est pas fourni. Dans le worktree
d'origine, le film rendu avec `7d3913b` reste dans `out/catory.mp4` et
`out/scene.glb`, qu'aucun script n'écrit plus.

`render.sh` prend `/tmp/catory-heavy.lock` lui-même (ne pas le préfixer par
`flock`), attend au plus 900 s (`CATORY_LOCK_WAIT`), borne la mémoire à 10 Gio
et la durée à 1500 s. Durée et pic RSS de chaque étape sont écrits dans
`out/<nom>/time-*.txt`. Un seul rendu à la fois.

## Contenu

- `out/<nom>/scene.glb` : la preuve 3D, avec les 7 états (`solid:025`,
  `solid:050`, `solid:100`, `at2:0` à `at2:3`, couleurs `COLOR_0`) et leurs
  repères (`solid:frame`, `at2:frame`). Mètres, repère glTF Y-haut.
- **Dans un lecteur GLB ordinaire, les 7 états et les deux repères sont
  superposés** : ce sont des nœuds d'une seule scène, sans animation. Pour en
  lire un, n'afficher que son nœud et le repère de sa famille (par exemple
  `at2:2` et `at2:frame`, via l'arbre des objets du lecteur). Le film fait ce
  choix lui-même. Les textes (valeurs, provenance, noms d'axes) sont dans le
  film et les PNG, pas dans le GLB.
- Film : 7 états d'une seconde, 60 images/s, une seule caméra, sans
  interpolation et sans son.
- Barre : déplacements amplifiés ×100, |u| réel en mm sur une échelle commune.
- Plaque AT2 : coordonnées exactes du solveur (nœud + 100 × déplacement), axes
  x et y partant de l'origine (0 ; 0), E = 1000 Pa, nu = 0,3, épaisseur 100 mm,
  Gc = 1e-5 J/m², longueur interne 100 mm, eta = 1e-4, contraintes planes,
  force en mN, endommagement d sur [0, 1].
- `out/<nom>/manifest.json` : SHA-256 des sources et de la scène, provenance et
  valeurs affichées.

## Provenance : attestation et reproduction

Un manifeste fixe les chemins, les empreintes SHA-256, l'amplification, le
contexte AT2 et le libellé affiché à chaque état. Rien n'est déduit d'un nom de
dossier ni choisi selon les fichiers présents.

- **Attestation.** Le libellé (révision, binaire, égalité d'octets) décrit la
  campagne du 28 décembre 2026 consignée par les auteurs dans le champ
  `attestation` du manifeste : binaires `1bd6da17` et `8335398a` pour
  `e3d01d9`, `644fc5da` et `fcf858a4` pour `ba421d3`. Ce n'est pas une preuve
  cryptographique du code ou du binaire.
- **Reproduction.** Les commandes ci-dessus recalculent les entrées avec vos
  sources et votre compilateur. Une empreinte égale prouve que les octets sont
  ceux du manifeste, pas que vous avez compilé la révision nommée ni obtenu les mêmes
  binaires. Le libellé affiché reste celui de la campagne d'origine.

`render.sh <nom>` est strict : entrée absente ou empreinte différente du jeu
demandé, il échoue sans rien substituer (pour d'autres valeurs, écrire un
nouveau manifeste). Les tests, eux, vérifient chaque campagne présente et
signalent comme ignorés une campagne non disponible et le filtre de publication
privé (`tools/`) absent : un test ignoré n'est pas une preuve.

- `e3d01d9` : `ui/glb/out/e3d01d9/` et `ui/bridge/out/e3d01d9/at2.txt`.
- `ba421d3` : `ui/glb/out/ba421d3/` et `ui/bridge/out/ba421d3/at2.txt`.
- `historique` : `ui/glb/out/` et `ui/bridge/out/at2.txt`.

## Versions

Blood 0.0.23 isolé sous `.cache/` (la toolchain partagée 0.0.22 n'est ni
utilisée ni modifiée), wgpu-native v29.0.1.1, en-têtes Ubuntu 26.04 dépaquetés
sous `deps/sysroot/`. Seul Linux x86_64 est câblé. Deux écarts avec l'amont, appliqués
à la copie ignorée : `patches/ffmpeg-8.0.patch` (un champ FFmpeg 8.1 absent de
8.0) et `-Wno-deprecated-builtins` pour Clang 23. Le film est copié dans
`src/examples/studies/` de cette copie.

## Mesures du 28 décembre 2026 (jeu `ba421d3`)

Ryzen 16 fils, Radeon RX 6800 XT, `/usr/bin/time -v`, attente du verrou
exclue. Après `setup.sh` avec `deps/sysroot` et caches de compilation vidés :
première construction 38 s (pic RSS 1,1 Go). Ensuite : construction 2,6 s
(307 Mo), 7 images fixes 2,1 s (296 Mo), film 420 images 7,8 s (567 Mo).
`verify.sh ba421d3` (à `743dc6e`, 13 tests alors) : 7 images distinctes, deux rendus
identiques. Empreintes : `scene.glb` `b6ecf62e…6123`, `catory.mp4`
`2a759bf1…f924`. Film historique inchangé : `554df395…b464`.

La suite compte 14 tests depuis `f1969ed` : 14 réussis avec les deux
campagnes et `tools/`. En archive avec les deux campagnes, seul le filtre privé
est ignoré ; chaque campagne absente est signalée par test ou sous-test ignoré.
Vérifié le 28 décembre 2026 sur une archive sans `.git` ni `tools/`, avec les
commandes de la section « Commandes » appliquées alors au jeu `ba421d3` : 14 tests, 5 ignorés (`historique` et filtre privé), sept
PNG et `scene.glb` identiques à ceux du worktree sur la même machine. Le binaire
`plane` recompilé y différait de `fcf858a4` alors que `at2.txt` était identique.

## Mesures du 28 décembre 2026 (jeu `e3d01d9`)

Sources `e3d01d9`, binaires `solid` `1bd6da17` et `plane` `8335398a`. Les trois
GLB statiques, le GLB animé et `at2.txt` sont égaux octet pour octet à ceux de
`ba421d3` ; `proof.json` est propre à chaque exécution. Même machine, copie sans
cache de compilation, dépendances déjà présentes, réseau coupé.
`verify.sh e3d01d9` complet : 56,8 s, 7 images distinctes, deux rendus
identiques. Durées par étape : reconstruction du film à chaud 2,5 s (311 Mo),
7 images fixes 2,2 s (304 Mo), film 420 images 7,1 s (565 Mo).
Le 28 décembre 2026, avec le code et les manifestes de `b96a4fe`, en archive sans
`tools/` avec les données des trois campagnes : 14 tests dont 1 ignoré (filtre
privé). Avec les données d'une seule campagne, davantage de tests ou de
sous-tests sont ignorés, faute des autres données.
Empreintes : `scene.glb` `b8a8b392…f1af`, `catory.mp4` `d5db4383…3090` ; elles
diffèrent de celles de `ba421d3`, dont le libellé de provenance est autre.

## Limites

- Les couleurs passent par le même rendu (éclairage blanc uniforme, courbe
  tonale de Bloodshot) pour les surfaces et l'échelle : comparer à l'échelle
  affichée, pas aux valeurs viridis brutes.
- Couleur interpolée dans chaque triangle entre valeurs aux nœuds.
- Maillages grossiers, sans estimation d'erreur de discrétisation.
- L'endommagement AT2 est quasi uniforme sur cet exemple.
