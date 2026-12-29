# Adaptateur texte `ui/bridge`

Adaptateur stdlib, sans dépendance ni modification de l'interface web, entre
les exemples réels `ui.examples` / `ui.solver` (solveur Blood `plane`) et les
consommateurs du fichier texte : l'[application native](../native/README.md) et
le [rendu hors ligne](../bloodshot/README.md). Aucun calcul n'est
réimplémenté ici et aucun scénario ou ressource externe n'est utilisé.

Prototype local, observé sous Linux sur les deux exemples ; ce n'est pas une
validation. Prérequis : Python 3 et le solveur `plane` compilé avec Blood
(`flock /tmp/catory-heavy.lock make -C plane plane`).

## Commande

Depuis la racine du dépôt :

```sh
python3 ui/bridge/run.py ID LOAD_UM OUTPUT
```

- `ID` : `elastic-strip` ou `at2-strip` (alias acceptés vers les identifiants
  internes de `ui.examples`).
- `LOAD_UM` : charge en micromètres, décimale finie, dans les bornes de
  l'exemple (élastique 10 à 500 µm, AT2 20 à 300 µm).
- `OUTPUT` : fichier texte à écrire atomiquement ; les répertoires parents
  manquants sont créés.
- En cas de succès : code 0, stdout vide, fichier complet. En cas d'erreur :
  code non nul, message explicite en français sur stderr, stdout vide et aucun
  fichier partiel ni modification du fichier cible existant.

Le calcul passe par `ui.solver.solve`, qui prend lui-même le verrou partagé
`/tmp/catory-heavy.lock` en mode non bloquant, avec un délai maximal de 60 s
(`HEAVY_TIMEOUT_S`). L'adaptateur ne reprend jamais ce verrou (pas de double
prise), ne le supprime pas et n'envoie aucun signal. Un calcul lourd déjà en
cours produit une erreur française explicite et un code non nul.

## Contrat du fichier

Texte ASCII strict, lignes terminées par LF (`\n`), jetons séparés par une
seule espace, aucun jeton supplémentaire, indentation absente, indices de
nœuds à partir de 0, nombres décimaux sans exposant, précis au flottant près
(relecture exacte du nombre binaire par `float(token)`). Les coordonnées sont
en millimètres, les déplacements en micromètres, les forces en newtons, le
damage est sans dimension. L'ordre des nœuds et des cellules est exactement
celui de `ui.examples.geometry`.

```text
CATORY 1
NODES n
x_mm y_mm            (n lignes, nœud 0 à n-1)
CELLS m
i j k                (m lignes, triangles à 3 nœuds, indices 0 à n-1)
FRAMES f
FRAME displacement_um force_n
ux_um uy_um damage   (n lignes par frame, même ordre que NODES)
...
END
```

`damage` vaut `-1` lorsqu'il est absent (modèle élastique) et une valeur dans
`[0, 1]` pour l'AT2. Le fichier se termine par `END\n`. Les fichiers produits
ne sont pas suivis par Git (`ui/bridge/out/` est ignoré) ; le
[rendu hors ligne](../bloodshot/README.md) donne la commande qui recalcule son
entrée AT2.

## Bornes et vérifications

- Bornes héritées de `ui.solver` : au plus 50 000 nœuds et 16 frames.
- Sortie limitée à 64 Mio (`MAX_OUTPUT_BYTES`), vérifiée pendant l'écriture :
  dépassement = erreur, fichier cible inchangé, fichier temporaire supprimé.
- Délai de calcul borné à 60 s par `ui.solver` ; le solveur Blood est seul à
  faire le calcul.
- Validation complète avant écriture et pendant la sérialisation : géométrie
  non vide, coordonnées finies, triangles à indices entiers dans les bornes,
  nombre de nœuds cohérent avec chaque frame, déplacements et forces finis,
  force non négative, damage présent et dans `[0, 1]` pour l'AT2, absent pour
  l'élastique. Toute valeur non finie (`NaN`, `Infinity`) est refusée.
- Écriture atomique : fichier temporaire caché dans le répertoire cible,
  `fsync`, puis `os.replace` ; en cas d'échec, le temporaire est supprimé et
  la cible antérieure reste intacte.

## Tests

```sh
python3 -m unittest discover -s ui/bridge/tests -v
```

Les tests couvrent le format strict (ASCII, LF, jetons, indices), les unités
et l'ordre des nœuds face à `ui.examples.geometry`, la concordance avec les
résultats réels de `ui.solver.solve` pour les deux exemples, les valeurs non
finies, les erreurs françaises et l'absence de sortie partielle ou de
temporaire résiduel. Les tests réels utilisent le vrai verrou partagé via
`ui.solver` ; en cas de verrou occupé par un calcul concurrent, ils attendent
en réessayant sans jamais prendre le verrou eux-mêmes.

## Mesures (28 décembre 2026)

Sur la base `7dd0c5c`, avec le verrou partagé tenu par `ui.solver` :

- Part adaptateur seule (validation complète + sérialisation + écriture
  atomique d'un résultat réel relu, sans le calcul Blood) : 1,57 ms pour
  `elastic-strip` et 1,17 ms pour `at2-strip`.
- Pic de mémoire résidente du processus adaptateur mesuré par
  `/usr/bin/time -v` : environ 20,6 Mio (interpréteur Python et imports
  compris). Le solveur Blood `plane` est un sous-processus distinct borné par
  le délai de 60 s de `ui.solver`.
- Les deux calculs réels de préparation (`elastic.txt` à 100 µm et `at2.txt` à
  300 µm) ont été exécutés sous le verrou partagé et ont produit les fichiers
  de `ui/bridge/out/`. La mesure du temps total d'un calcul réel complet n'a
  pas pu être refaite ensuite : le verrou partagé était tenu par un calcul
  concurrent, et l'adaptateur ne le contourne ni ne le double.

## Campagne `e3d01d9` du 28 décembre 2026

```sh
python3 ui/bridge/run.py elastic-strip 100 ui/bridge/out/e3d01d9/elastic.txt
python3 ui/bridge/run.py at2-strip 300 ui/bridge/out/e3d01d9/at2.txt
```

Binaire `plane` compilé à `e3d01d9`, SHA-256
`8335398af79ecc7a434833748e65ac0550a0319722804a185e140aee935ee9f1`. Les deux
fichiers sont égaux octet pour octet à ceux de `ba421d3` : `elastic.txt`
`edd3cd9a…`, `at2.txt` `9c7b026f…`. Les 14 tests passent. Non-régression de ces
deux exemples seulement, qui n'exercent pas la plasticité.

## Campagne `93e6d91` du 29 décembre 2026

Campagne originale : binaire compilé depuis l'archive de `93e6d91` dans
`ui/bridge/out/93e6d91/bin/plane`, sorties écrites dans
`ui/bridge/out/93e6d91/`. Empreintes SHA-256 complètes vérifiées localement :

- `ui/bridge/out/93e6d91/bin/plane` :
  `084ca858945cbfdeb05de4210d0d0d96253a562ad03d18bf8d6b390a5a98491b`
- `ui/bridge/out/93e6d91/elastic.txt` (100 µm) :
  `edd3cd9a757c592278359248e29fc370390ed34aa5a9f517ec4a4843c582f0f0`
- `ui/bridge/out/93e6d91/at2.txt` (300 µm) :
  `9c7b026f8ba8cc4759b23b886f54840cc80164f779c4e2cb1fdebab4ce03e083`

Les deux fichiers étaient égaux octet pour octet à ceux de `e3d01d9`. Les 14
tests du pont passaient. Non-régression de ces deux exemples seulement, sans
exercer l'AT2 spectral ; `solid` n'a été ni recompilé ni retesté.

### Reproduction depuis un ZIP public

La reproduction ne nécessite ni `.git`, ni `tools/`, ni le SHA privé
`93e6d91` : extraire un ZIP public frais dans un nouveau dossier de travail,
avec Blood `0.0.22` (`blood 0.0.22 (#22a8a91f, store vintage #97d9c993)`) et
Python 3. Blood est cherché par défaut dans `~/.local/bin/blood` ; passer
l'option `BLOOD=/chemin/vers/blood` à `make` si nécessaire. Le cache Blood
global n'est pas vérifié. Compilation sous verrou, puis binaire local absolu et
sorties dans un répertoire neuf créé par `mktemp -d`, sans écraser
d'artefacts historiques :

```sh
WORK=$(mktemp -d)
unzip -q /chemin/vers/archive-publique.zip -d "$WORK"
cd "$WORK" # ou "$WORK/<dossier-racine>" si le ZIP contient un dossier racine
flock /tmp/catory-heavy.lock make -C plane plane
OUT=$(mktemp -d)
PLANE="$PWD/plane/build/plane"
CATORY_PLANE="$PLANE" python3 ui/bridge/run.py elastic-strip 100 "$OUT/elastic.txt"
CATORY_PLANE="$PLANE" python3 ui/bridge/run.py at2-strip 300 "$OUT/at2.txt"
TMPDIR="$OUT" CATORY_PLANE="$PLANE" python3 -m unittest discover -s ui/bridge/tests -v
sha256sum "$PLANE" "$OUT/elastic.txt" "$OUT/at2.txt"
```

Aucun `flock` externe n'entoure les calculs ni les tests : `ui.solver` prend
lui-même le verrou partagé. Si le verrou est occupé, relancer les commandes
`run.py` après sa libération. Le SHA-256 du binaire n'est comparable à celui de
la campagne originale que si les sources `plane` et `fem` correspondent à
`93e6d91` et que l'environnement de construction est identique ; sinon
comparer seulement les deux sorties, notamment avec les ZIP antérieurs. Si les
sorties historiques `ui/bridge/out/e3d01d9/` sont présentes localement, `cmp`
en lecture seule permet de vérifier l'égalité octet pour octet sans les
modifier.
