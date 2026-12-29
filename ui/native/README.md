# Application native Catory

Prototype d'interface ingénieur native en Blood, avec `pkg/ui` de Blood 0.0.22 (rendu GPU, sans web ni Rust).
Tous les nombres affichés viennent du solveur Blood `plane`, via le [pont texte](../bridge/README.md)
(`python3 ui/bridge/run.py`) pour un calcul simple ou `python3 ui/compare/run.py` pour une comparaison A/B. Prototype local, observé sous Linux x86_64 ; ce n'est pas une validation.
L'application ne calcule aucune physique.

## Construire et lancer

Depuis la racine du dépôt :

```sh
flock /tmp/catory-heavy.lock make -C plane plane   # solveur, une fois
ui/native/scripts/setup.sh                         # dépendances sous ui/native, réseau requis une fois
ui/native/scripts/build.sh                         # prend le verrou lui-même
ui/native/build/catory-native
```

Il faut Blood 0.0.22, Python 3 et Clang 19 ou plus. Sous Linux, un pilote Vulkan et les bibliothèques
Wayland, XCB, xkbcommon, FreeType, HarfBuzz, Fontconfig et D-Bus du système. `setup.sh` utilise `git`,
`curl`, `unzip`, `apt-get download` et `dpkg-deb` : rien n'est installé. L'application n'accède pas au réseau.

Pour relire un fichier écrit par le pont (format `CATORY 1`), sans calcul :
`CATORY_RESULT=chemin ui/native/build/catory-native`. L'écran indique que le résultat est préproduit et ne montre que le nom du fichier.

L'application cherche la racine du dépôt à partir de son emplacement ; `CATORY_ROOT` l'impose.

## Utiliser

1. Choisir le mode (**Simple** ou **Comparer A / B**) et l'exemple.
2. En mode **Simple** : régler le déplacement imposé (− et +), puis « Calculer » (touche C).
3. En mode **Comparer A / B** : régler les courses A et B (par défaut 200 / 100 µm pour la bande élastique, 300 / 150 µm pour AT2), puis « Comparer (C) ». L'application exécute `python3 ui/compare/run.py` dans un dossier neuf sans collision ni écrasement (`a.txt`, `b.txt`, `comparison.csv`, `manifest.json`). Chaque dossier est validé avant ouverture (trois empreintes du manifeste, cohérence des données et du CSV) via `ui/native/scripts/compare_bundle.py`. Le bouton « Exporter » revalide la source puis publie une copie reproductible complète par staging atomique sans écrasement.
   - Le pas A est sélectionnable (`◀ ▶`, flèches, `P` pour animer) ; le pas B associé est le plus proche en déplacement imposé (égalité : plus petit déplacement B puis premier indice ; aucune extrapolation hors du domaine de B, affiché « indisponible »).
   - Les deux champs partagent la même échelle de couleurs et la même amplification de déformée ; les courbes A et B sont superposées en unités communes (`mN` ou `kN`) ; les écarts affichés sont signés `B − A`.
4. La fenêtre ne répond pas pendant le calcul. Si un autre calcul détient `/tmp/catory-heavy.lock`, le calcul est refusé avec un message visible sans conserver d'ancien résultat.
5. Choisir le champ (`|u|`, `ux`, `uy`, `d`), l'amplification (`÷2`, `×2`, `Auto`), et cliquer près d'un nœud (ou « Nœud − / + ») pour lire ses valeurs.

Variables de lancement scripté :
- Mode simple : `CATORY_RESULT=FICHIER` ou `CATORY_AUTORUN=elastic-strip|at2-strip`.
- Mode comparaison : `CATORY_COMPARE_DIR=DOSSIER` (ex. `ui/compare/out/at2`) ou `CATORY_COMPARE_AUTORUN=elastic-strip|at2-strip` (avec `CATORY_LOAD_A`, `CATORY_LOAD_B`, `CATORY_COMPARE_FRAME` et `CATORY_COMPARE_OUT` optionnels). Un `CATORY_COMPARE_OUT` relatif est résolu en chemin absolu depuis le répertoire courant, puis utilisé tel quel par l'application et par `ui/compare/run.py` quel que soit leur `cwd`.

## Notice

- Couleurs : valeurs aux nœuds, couleurs interpolées dans chaque triangle. L'échelle est la même pour tous les états.
- La déformée est amplifiée par le facteur affiché ; le contour clair est la géométrie initiale.
- La courbe ne porte que les états calculés. Rien n'est interpolé ni ajouté à l'origine.
- L'animation parcourt ces mêmes états.
- Modèle mécanique, conditions aux limites et limites des deux exemples : voir [`../README.md`](../README.md).

## Versions et portabilité

| Élément | Version | État |
| --- | --- | --- |
| Blood | 0.0.22 | utilisé |
| `pkg/ui`, `pkg/abi` | tag `v0.0.22`, commit `0d07ddc` | copie locale non modifiée dans `pkg/` (non versionnée) |
| `wgpu-native` | v29.0.1.1, SHA-256 vérifié | Linux |
| Linux x86_64 | Ubuntu 26.04 | compilé et rendu hors écran |
| macOS | Metal, Xcode CLT 16.3 ou plus selon `pkg/ui` | prévu par `pkg/ui`, **non essayé** |
| Windows | expérimental dans `pkg/ui` | non essayé |

`pkg/ui` est copié dans l'espace de travail parce que Blood refuse, pour une dépendance externe, les en-têtes
situés hors du paquet.

## Limites

- Maillages plans à triangles, 4 000 triangles et 20 000 nœuds au plus. Essayé seulement sur les 8 triangles des exemples.
- Pas de lecture d'écran sous Linux (`pkg/ui` 0.0.22 n'y active pas AT-SPI).
- « Calculer » bloque la fenêtre ; il n'y a pas d'annulation.

## Vérifier

```sh
ui/native/scripts/test.sh            # format, comparaison A/B, validation/export, affichage, clic, clavier, animation, erreurs
ui/native/scripts/capture.sh         # PNG hors écran, calcul réel des deux exemples (mode simple)
ui/native/scripts/capture_compare.sh # PNG hors écran, comparaisons A/B réelles sous ui/native/build/compare/
```

Compilations, tests et calculs se partagent le verrou `/tmp/catory-heavy.lock`. `build.sh` et `test.sh`
le prennent eux-mêmes et attendent au plus 30 minutes : ne pas les préfixer de `flock`. Sans `flock`,
ils refusent de tourner ; hors Linux seulement, `CATORY_ALLOW_UNLOCKED=1` les lance sans verrou avec un
avertissement. Le calcul de l'application n'attend pas le verrou : il échoue s'il est pris.

`capture.sh` sort avec un code non nul si un calcul est refusé, un fichier illisible ou un rendu manqué,
et ne laisse alors aucun PNG de ce nom. `. scripts/env.sh` doit être sourcé avant tout appel direct à `blood`.
