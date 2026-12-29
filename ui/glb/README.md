# Preuve GLB 3D scientifique `ui/glb`

Preuve indépendante locale, hors ligne et sans dépendance hors bibliothèque
standard Python (hors API Python `catory` du dépôt), qui exporte en glTF 2.0
binaire les états déformés réels d'un petit exemple solide 3D Catory existant.
Aucun calcul n'est réimplémenté : le solveur Blood `solid` est appelé via
`catory.SolidModel`.

Prototype local, observé sous Linux sur un seul maillage grossier ; ce n'est pas
une validation. Prérequis : Python 3 et le solveur `solid` compilé avec Blood.

## Commande

Depuis la racine du dépôt :

```sh
python3 ui/glb/run.py
```

Sorties par défaut (ignorées par Git) dans `ui/glb/out/` :

- `solid-tension-state-025.glb`, `solid-tension-state-050.glb`,
  `solid-tension-state-100.glb` : GLB statiques des trois états réels déformés ;
- `solid-tension-animation.glb` : GLB à cibles de morphing et animation `STEP`
  entre les trois états réellement résolus ;
- `proof.json` : source, axes, unités, amplification, empreintes SHA-256,
  concordance numérique avant/après float32, durées et RSS.

Options : `--output DOSSIER` (un argument positionnel `DOSSIER` reste accepté
comme alias historique, mais pas les deux à la fois), `--amplification F`
(défaut `100`), `--binary CHEMIN`, `--timeout S` (défaut `60`). Le binaire
Blood `solid` doit être
compilé une fois, par exemple :

```sh
flock /tmp/catory-heavy.lock make -C solid solid
```

Le script prend lui-même `/tmp/catory-heavy.lock` en mode exclusif non
bloquant avec attente bornée autour des trois calculs réels, puis le libère
sans jamais le supprimer. **Ne pas préfixer `python3 ui/glb/run.py` par
`flock`** : cela provoquerait une double prise du même verrou.

## Source réelle

Géométrie, matériau et conditions de l'exemple existant
`python/examples/solid_tension.py` : barre d'acier `1 m × 0,1 m × 0,1 m`,
maillage `catory.box(..., nx=10, ny=2, nz=2)` (99 nœuds, 240 tétraèdres T4,
surface extérieure 90 sommets et 176 triangles), `E = 210 GPa`, `nu = 0,3`.
Conditions : `ux = 0` sur `xmin`, `uy = 0` sur `ymin`, `uz = 0` sur `zmin`,
traction `tx` sur `xmax`. Trois paliers réels indépendants : 25, 50 et
100 MPa (force appliquée 0,25, 0,5 et 1 MN). La solution uniaxiale exacte
`u_x = sigma L / E` sert de contrôle avant conversion.

## Unités, axes, amplification

- **Unités** : mètres pour toutes les positions et cibles ; indices sans unité.
- **Axes** : repère glTF 2.0 droitier Y-haut, rotation propre de déterminant
  `+1` : `(X, Y, Z)_gltf = (x, z, -y)_catory`, inverse
  `(x, y, z)_catory = (X, -Z, Y)_gltf`. Le repère Catory est conservé dans les
  métadonnées `asset.extras` et dans `proof.json`.
- **Amplification explicite** : `100` par défaut. Les positions des GLB
  statiques valent `reference + 100 × déplacement_réel_du_solveur` (et les
  cibles de morphing valent `100 × déplacement_réel`). Le facteur, la formule
  et le déplacement réel maximal sont inscrits dans chaque GLB (`asset.extras`)
  et dans `proof.json`. Les positions GLB ne sont donc pas les positions
  physiques non amplifiées.
- **Surface** : peau triangulée extérieure extraite des T4, sommets partagés,
  triangles orientés par normales sortantes (vérifiées face au sommet opposé
  de chaque tétraèdre) et volume signé positif après décodage. Aucune normale
  n'est stockée : le client glTF doit calculer des normales plates.
- **Types** : `POSITION` et cibles `POSITION` en `FLOAT` (5126, VEC3,
  little-endian), indices en `UNSIGNED_INT` (5125, uint32, SCALAR), mode
  `TRIANGLES`. Les `min`/`max` des accesseurs sont recalculés sur les valeurs
  float32 réellement écrites.
- **Animation** : base = maillage de référence non déformé, trois cibles de
  morphing = déplacements amplifiés des trois états réels, poids par défaut
  `[1, 0, 0]`, clés à `0, 1, 2, 3 s`, interpolation `STEP`. La clé `3 s`
  répète les poids de l'état 100 MPa afin de le maintenir visible sur
  l'intervalle `[2, 3] s` sans inventer d'autre calcul. Seuls les états
  réellement résolus sont affichés ; aucune interpolation physique n'est
  revendiquée (`physical_interpolation_claimed: false`,
  `hold_last_state_s: [2, 3]`).

## Décodage indépendant et concordance

`ui/glb/glb.py` contient l'encodeur et un décodeur strict distinct
(`decode_glb`, `decode_static_glb`, `decode_morph_glb`) qui contrôle :
en-tête et longueur GLB, chunks JSON/BIN alignés et bourrés, `byteLength`,
bornes et alignements des vues/accesseurs, types et bornes d'indices,
`min`/`max` exacts, finitude des flottants, volume signé positif, absence de
cible sur un statique, présence de l'animation `STEP` et cohérence des poids.

`proof.json` conserve pour chaque état l'écart maximal avant/après conversion
float32 entre les positions attendues calculées en binary64 depuis le
déplacement réel du solveur et les positions relues dans le GLB, ainsi que
l'écart du solveur avant conversion face à l'élongation analytique exacte.
Un écart float32 supérieur à `1e-6` (absolu en mètres ou relatif normalisé)
fait échouer l'export.

## Tests

```sh
python3 -m unittest discover -s ui/glb/tests -v
```

La suite compte 14 tests : 12 sans solveur et 2 avec le solveur `solid`
compilé, qui échouent s'il manque.

- Tests sans solveur : géométrie de surface d'un tétraèdre (orientations et
  volume), boîte T4, rejet des maillages invalides, aller-retour GLB statique
  et morphologique, en-tête/chunks/accesseurs, rejet de corruption, bornes,
  erreurs d'entrée, verrou occupé/relâché sur un fichier de verrou temporaire.
- `RealSolveTests` (2 tests) : trois calculs réels Blood via `catory.SolidModel` sous le
  verrou partagé, concordance avant conversion avec la solution exacte
  (`u_x`, contraction latérale `u_y`, réaction), concordance après conversion
  float32 des trois GLB statiques et du GLB animé, relecture de `proof.json`.

## Mesures du 28 décembre 2026

Base `617daad34a9c293994dca54240148ce52dc23ae2`, binaire `solid/build/solid`
compilé sous `flock /tmp/catory-heavy.lock make -C solid solid`, commande
`python3 ui/glb/run.py` (prise de verrou interne, sans `flock` externe) :

- Sorties réelles dans `ui/glb/out/` (ignoré Git) : 3 GLB statiques de
  4 952 à 4 956 octets, `solid-tension-animation.glb` de 9 328 octets,
  `proof.json` de 6,3 Kio. Surface : 90 sommets, 176 triangles, volume de
  référence 0,01 m³.
- Déplacements réels maximaux : 0,1191547 mm (25 MPa), 0,2383094 mm (50 MPa),
  0,4766189 mm (100 MPa) ; amplifiés ×100 : 11,92 / 23,83 / 47,66 mm.
  Écart du solveur avant conversion face à `sigma L / E` : au plus
  `7,6e-19 m` ; réactions `-0,25 / -0,50 / -1,00 MN`.
- Concordance après conversion float32 (attendu binary64 vs GLB relu) :
  écart absolu maximal `5,68e-8 m`, relatif normalisé maximal `5,42e-8` pour
  les statiques ; base animée `2,38e-8 m`, cibles `1,74e-9 m`. Volumes signés
  relus positifs (`0,01005`, `0,01009`, `0,01018` m³ pour les états amplifiés,
  `0,0100000003` m³ pour la base).
- Durées : solveur réel 0,0882 s, export/encodage/décodage/écriture 0,0103 s,
  attente du verrou partagé 250,86 s (verrou tenu par un calcul concurrent,
  non attribuée à l'export), mur total 4 min 11 s mesuré par
  `/usr/bin/time -v`. Pic RSS processus `26 616 Kio` (26,0 Mio), processus
  enfant Blood `26 488 Kio`.
- Validation avant publication : tous les GLB, leurs décodages stricts, les
  concordances et `proof.json` sont construits et vérifiés en mémoire avant
  toute écriture ; une erreur de validation ne crée ni ne modifie aucune
  sortie. Après validation complète, chaque fichier est remplacé atomiquement
  l'un après l'autre, sans garantie d'atomicité du lot : une panne d'écriture
  après le remplacement de certains fichiers peut laisser une sortie partielle
  ou mélangée. Les sorties historiques de `ui/glb/out/` sont préservées telles
  quelles ; les tests écrivent uniquement dans un dossier temporaire isolé.
- Empreintes SHA-256 : animation `dee697e2…39e2`, états `89ff7628…139f`,
  `da0ff58b…fca2`, `c6f06a22…5fa4` (valeurs complètes dans `proof.json`).
- Tests `python3 -m unittest discover -s ui/glb/tests -v` (suite d'alors, avant
  les 14 tests actuels) : 12/12 réussis,
  42,366 s (attente du verrou partagé comprise), pic RSS 28 068 Kio.
- Rejeu des `RealSolveTests` de `ui/bridge` sans modifier leurs fichiers :
  `python3 -m unittest -v ui.bridge.tests.test_bridge.RealSolveTests` →
  3/3 réussis en 0,234 s (0,39 s et 29 368 Kio mesurés par
  `/usr/bin/time -v`).

### Correctifs de revue

- CLI : `--output DOSSIER` correspond à l'option documentée ; l'alias
  positionnel historique reste accepté seul, avec erreur si les deux sont
  fournis. Test de régression avec exporteur simulé, sans calcul lourd.
- Validation préalable du lot puis remplacement atomique par fichier : tous
  les encodages, décodages, concordances et la preuve sont complets en mémoire
  avant toute écriture ; chaque fichier est ensuite remplacé atomiquement,
  sans garantie d'atomicité du lot entier. Tests d'un deuxième état invalide
  sur dossier neuf et sur dossier préexistant (fichiers historiques intacts).
- Animation `STEP` : clés `0, 1, 2, 3 s`, état 100 MPa maintenu sur
  `[2, 3] s` par répétition de ses poids ; champ `hold_interval_s` dans la
  preuve et `hold_last_state_s` dans les métadonnées du GLB.
- Validation exécutée dans un dossier temporaire isolé, sans toucher aux
  sorties historiques `ui/glb/out/` (SHA-256 vérifiés avant/après). Les
  sources `solid` sont identiques à `ba421d3` (`git diff --quiet ba421d3 --
  solid python/catory` vrai) et le binaire `solid/build/solid` a pour SHA-256
  `644fc5da429c066092497a12d13bb9ee23a7452e0326620280323054ce26b4bd`.
  Tests synthétiques de structure, publication, CLI, verrou et animation trois
  états : 12/12 réussis en 0,170 s. Le rejeu réel `RealSolveTests` a été
  différé : le verrou partagé `/tmp/catory-heavy.lock` était détenu par un
  calcul concurrent (attente bornée sans contournement ni nouvelle prise).

## Campagne `e3d01d9` du 28 décembre 2026

```sh
python3 ui/glb/run.py --output ui/glb/out/e3d01d9
```

Binaire `solid` compilé à `e3d01d9`, SHA-256
`1bd6da17dd0a6f733fd990edb8904417521e77716cfd2224f3479348ae6225db`. Les trois
GLB statiques et le GLB animé sont égaux octet pour octet à ceux de `ba421d3`
(`89ff7628…`, `da0ff58b…`, `c6f06a22…`, `b87fcf64…`). Les 14 tests passent,
dont les 2 calculs réels. Non-régression de l'exemple élastique seulement : il
n'exerce pas la plasticité.

L'empreinte ci-dessus identifie le binaire de cet essai historique. La reconstruction
propre pour la publication 31 produit le même binaire dans les deux archives
(SHA-256 `500687b50ba930f16018d228011cee8ad0abb2d60fd3f6b3dd8e09f7cf447efb`).
Les sources de `solid` et de `fem` sont inchangées. Les adresses relatives diffèrent
dans le code compilé.

## Limites

- Exemple linéaire élastique 3D à maillage grossier ; aucune estimation
  d'erreur de discrétisation n'est fournie.
- Géométrie de surface tétraédrique uniquement, sans normales stockées, sans
  matériaux ni textures glTF.
- Preuve locale hors ligne, sans ressource ni dépendance externe.
- L'animation ne crée pas de trajectoire physique : elle commute entre états
  réels amplifiés avec `STEP`.
