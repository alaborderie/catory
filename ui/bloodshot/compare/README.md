# Restitution hors ligne Bloodshot de comparaison A/B (`ui/bloodshot/compare`)

Rendu hors ligne 1920×1080 produit par Bloodshot 0.1.1 (compilateur Blood 0.0.23
isolé sous `ui/bloodshot/.cache/` et dépendances sous `ui/bloodshot/deps/`, sans
installation ni réseau) à partir d'un export vérifié de `ui/compare/run.py`
(`ui/compare/out/at2`, `ui/compare/out/elastic` ou
`ui/compare/out/93e6d91/at2-offset`). Aucune physique n'est calculée ni
extrapolée ici.

## Commandes reproductibles

Depuis la racine du dépôt ou d'une archive extraite sans `.git` ni `tools/`
(après `ui/bloodshot/scripts/setup.sh` déjà présent dans le cache isolé et les
exports `ui/compare/out/{at2,elastic}` et
`ui/compare/out/93e6d91/at2-offset`) :

```sh
python3 -B -m unittest discover -s ui/bloodshot/compare/tests -t . -v
ui/bloodshot/compare/scripts/verify.sh at2 ui/bloodshot/out/compare/at2-verified
ui/bloodshot/compare/scripts/render.sh at2 movie ui/bloodshot/out/compare/at2-verified
ui/bloodshot/compare/scripts/render.sh elastic stills
# Cas décalé 93e6d91 (200/150 µm, répertoire distinct, sans écraser l'historique) :
ui/bloodshot/compare/scripts/verify.sh at2-offset
ui/bloodshot/compare/scripts/render.sh at2-offset movie
```

Les tests `RenderScriptSafetyTests` exécutent `render.sh` et exigent donc un `systemd-run --user` fonctionnel ; s'il est absent, ces tests échouent. Les autres tests, dont ceux de `prepare.py`, n'en dépendent pas.

`render.sh` prend un verrou unique `/tmp/catory-heavy.lock` couvrant toute la
séquence (contrôles, préparation, copie de la scène, compilation/rendu, staging
et publication), sans collision entre exécutions concurrentes. Il borne la
mémoire (`MemoryMax=10G`, `MemorySwapMax=0`) et la durée (`timeout 900`), écrit
`/usr/bin/time -v` dans `time-build.txt`, `time-stills.txt` et `time-movie.txt`
(uniquement ces trois noms connus), et prépare/rend dans un répertoire
temporaire local nettoyé ; `OUT_DIR` n'est publié qu'après succès complet. Un
échec `stills` ou `movie` laisse donc le lot existant intact, sans nouveau
manifeste orphelin.

- **Mode `lint`** : entièrement isolé, il n'écrit ni ne supprime rien dans
  `OUT_DIR` (même existant) et nettoie son staging ainsi que ses artefacts de
  cache ; il ne crée pas `OUT_DIR` s'il est absent.
- **Refus `OUT_DIR`** : les contrôles sont refaits sous verrou puis juste avant
  toute mutation. Sont refusés avant mutation `OUT_DIR` symbolique ou non
  répertoire, `manifest.json` étranger (format autre que
  `catory-bloodshot-compare-1`), tout fichier réservé tiers sans manifeste
  Catory (`plan.txt`, `scene.glb`, `compare.mp4`, `checksums.sha256`,
  `time-build.txt`, `time-stills.txt`, `time-movie.txt`), tout
  `stills/f[0-9]*.png` tiers sans manifeste, ainsi que tout lien symbolique
  dangereux ou nom réservé non régulier (répertoire, FIFO, etc.) sur ces
  sorties, le dossier `stills` ou ses captures. Le dossier `stills` doit être
  un vrai répertoire (pas un lien ni un fichier). Les autres fichiers tiers
  (dont `time-*.txt` inconnus) sont conservés. **Recommandation : utiliser un
  `OUT_DIR` dédié et vide**, ne jamais le partager avec d'autres fichiers d'un
  projet. Dans un dossier déjà marqué par un manifeste
  `catory-bloodshot-compare-1` valide, les noms réservés réguliers précités et
  les captures réservées exactement définies ci-dessous sont considérés comme
  sorties du lot et peuvent être remplacés ou retirés (un nom réservé non
  régulier ou symbolique reste refusé) ; les autres noms restent tiers.
- **Captures réservées dans un lot marqué** : un fichier `stills/f<chiffres>.png`
  est réservé si le nom comporte 1 à 5 chiffres (zéros initiaux acceptés) et
  que sa valeur numérique vaut `30 + 60k` avec `0 <= k <= 15`, soit `30, 90,
  150, …, 930` : `f30.png`, `f030.png` et `f930.png` sont réservés (même si
  `f930.png` dépasse le plan courant), tandis que `f31.png` (hors suite),
  `f990.png` (au-delà de 930) et `f30-x.png` (motif différent) sont conservés
  comme tiers. Tout lien symbolique ou nom non régulier sur `stills/f[0-9]*.png`
  reste toutefois refusé avant mutation.
- **Alternance de cas** : `stills` remplace les captures du plan courant et
  retire `compare.mp4`, `time-movie.txt` et les captures réservées définies ci-dessus.
  `movie` ne certifie jamais de captures sauf si `preserve_stills=true`, ce qui
  exige `scene.glb` ET `plan.txt` précédents présents et identiques au nouveau
  rendu ainsi que les empreintes des captures vérifiées par
  `checksums.sha256` ; sinon il nettoie les captures réservées selon l'union
  des indices provenant de l'ancien manifeste, de l'ancien plan même corrompu
  (comptage plafonné à 16), du nouveau plan et des fichiers `stills/f<chiffres>.png`
  présents correspondant à la définition exacte ci-dessus, puis retire les
  temps devenus obsolètes (dont `time-build.txt` après `stills A` puis
  `movie B`). Les publications de fichiers se font par copie dans un
  temporaire du même système de fichiers puis renommage atomique (les liens
  durs externes ne sont pas modifiés) ; `checksums.sha256` est vérifié sur ce
  temporaire et publié en dernier, sans certification partielle en cas d'échec
  antérieur. Un 3e argument optionnel `[OUT_DIR]` permet d'écrire dans un
  répertoire distinct afin de préserver les rendus historiques.

## Vérifications effectuées avant rendu (`prepare.py`)

- Empreintes SHA-256 et tailles exactes de `a.txt`, `b.txt` et `comparison.csv`
  contre `manifest.json`.
- Schéma `catory-compare-1` strict : clés exactes à tous les niveaux
  (`manifest.json`, `example`, `parameters`, `summary`, `outputs`, `binary`,
  `provenance`, `units`, `checks`, `comparison_rules`), types JSON stricts
  (booléens et entiers non confondus). Sont acceptés uniquement :
  - le **contrat complet actuel** : contrôles incluant
    `binary_unchanged_across_runs: true` et règles incluant
    `matching_tolerance_um` ; la chaîne de tolérance et les unités sont
    vérifiées contre `ui/compare/run.py` ;
  - le **contrat historique cohérent** (exports `e3d01d9` et `93e6d91/at2`,
    `93e6d91/elastic`) : mêmes contrôles et règles sans ces deux clés. Aucune
    garantie nouvelle ne leur est attribuée et le manifeste rendu conserve
    exactement leurs règles historiques.
- Tout schéma hybride (une seule des deux clés nouvelles, ou contrôles et règles
  de générations différentes), toute clé inconnue, toute valeur fausse ou
  altérée, toute tolérance différente et toute manipulation des sections ou des
  sorties est refusé.
- Lecture stricte `CATORY 1` de `a.txt` et `b.txt`, identité des maillages A/B,
  bornes d'endommagement `[0, 1]` pour AT2 ou sentinelle `-1` pour `elastic`.
- Concordance ligne à ligne de `comparison.csv` recalculée depuis `a.txt` et
  `b.txt`, valeurs comparées exactement au décimal relu. Contrat actuel :
  tolérance absolue en µm
  `8 * 2.220446049250313e-16 * max(1, |u_A|, max(|u_B|))`, hors plage
  uniquement au-delà de cette marge, égalité si `distance <= min + marge`
  (plus petit déplacement B puis premier indice). Contrat historique : bornes
  strictes `[min(B), max(B)]` et plus proche exact, sans la tolérance
  ultérieure. Écarts signés `B − A` calculés sur les valeurs brutes, colonnes B
  et Δ strictement vides sur `out_of_b_range`.

## Contenu rendu (sorties ignorées sous `ui/bloodshot/out/compare/<nom>/`)

- `scene.glb` : preuve 3D glTF 2.0 (champs A et B déformés ×100 sur la même
  échelle viridis, courbes `F(u)` superposées avec marqueur `max(B)` et curseur
  d'état courant, cadre hors plage B sans champ inventé).
- `plan.txt`, `manifest.json` : plan de rendu, provenance complète (empreintes
  `ui/compare/run.py`, `plane`, `a.txt`, `b.txt`, `comparison.csv`) et limites.
- `stills/f30.png`, `f90.png`, `f150.png`, `f210.png` : 4 captures 1920×1080
  (un état par pas du plan, apparié ou `out_of_b_range` explicite).
- `compare.mp4` (`at2`, `at2-offset`) : court film H.264 1920×1080, 60 ips,
  4,0 s (240 images, coupes franches de 1 s par état, aucune interpolation).
- `checksums.sha256` : empreintes SHA-256 vérifiées après écriture de
  `manifest.json`, `plan.txt`, `scene.glb`, des captures exactes du plan
  courant présentes (`stills/f30.png`, `f90.png`, … selon le nombre d'états) et
  de `compare.mp4` s'il existe. Il exclut les fichiers tiers (par exemple
  `stills/keep.png`, `f31.png`, `f990.png` ou `f30-x.png`) et tous les
  `time-*.txt` (`time-build.txt`, `time-stills.txt`, `time-movie.txt` ou
  autres).

## Mesures et preuves (28–29 décembre 2026, exports `e3d01d9` et `93e6d91`)

- Tests : 33 tests `ui/bloodshot/compare/tests` OK (régressions flottantes
  `A=13,2/B=39,6` et `A=12,4/B=24,8`, export réel généré par le sérialiseur
  `ui/compare/run.py`, concordance tolérance/unités avec `run.py`, contrat
  historique accepté sans garanties inventées ni tolérance actuelle, schémas
  hybrides, clés inconnues, valeurs fausses, altération infime de CSV, erreurs
  d'empreintes, fichiers manquants, unités/règles altérées, extrapolation CSV
  injectée, répertoire distinct `at2-offset`, concordance `at2`, `elastic` et
  `at2-offset`, filtre de publication, et sur moteur factice sans rendu lourd :
  `lint` isolé/nettoyé, `stills`/`movie` en panne laissant le lot intact,
  fichiers réservés tiers `time-*.txt` refusés sans manifeste, conservation
  `movie` seulement si scène+plan identiques et captures vérifiées, temps
  obsolètes retirés sans toucher `time-extra.txt`, revalidation sous verrou et
  juste avant publication contre liens tardifs, concurrence sérialisée,
  variante `stills A`/plan tronqué/`movie B` sans recertification de captures
  périmées, refus des noms réservés non réguliers et dossier `stills` invalide,
  renommage atomique préservant les liens durs externes) ; 14 tests
  `ui/bloodshot/tests` OK.
- Archive sans `.git` ni `tools/` avec cache et dépendances Bloodshot locaux :
  lors de la vérification d'archive du 29 décembre (20 tests de l'époque OK, 1
  ignoré pour `tools/publish.py` absent), `verify.sh at2-offset` et
  `render.sh at2-offset movie` OK, empreintes identiques au worktree
  (`scene.glb` `a41fe965…`, `compare.mp4` `3d9e7d17…`), sans réseau ni
  recompilation du solveur.
- `verify.sh at2 ui/bloodshot/out/compare/at2-verified` (après `render.sh at2 movie`
  dans le même dossier distinct, préservant `out/compare/at2/` intact) :
  suppression confirmée du `compare.mp4` obsolète en mode `stills`, 4 états
  distincts, deux rendus identiques octet pour octet et `checksums.sha256`
  validé (`f30` `9018d540…`, `f90` `e3491c5e…`, `f150` `2f248615…`, `f210`
  `5cf096ca…`).
- `at2` (`at2-strip` 300 µm vs 150 µm, binaire `plane` `8335398a…`) :
  - `scene.glb` : `e78b2ab9…` (45 144 octets)
  - `compare.mp4` : `35df1440…` (1920×1080, H.264, 60 ips, 240 images, 4,00 s)
  - Durée / pic RSS (`/usr/bin/time -v`, hors attente verrou) : construction
    `2,31 s` / `309 328 KiB`, 4 captures `1,50 s` / `291 808 KiB`, film
    `5,89 s` / `516 812 KiB`.
- `elastic` (`elastic-strip` 200 µm vs 100 µm, binaire `plane` `8335398a…`) :
  - `scene.glb` : `8e985a92…` (45 164 octets)
  - Durée / pic RSS : construction `2,47 s` / `309 656 KiB`, 4 captures
    `1,39 s` / `291 832 KiB`.
- `at2-offset` (`at2-strip` 200 µm vs 150 µm, binaire `plane` `084ca858…`,
  export `e64e7509…`, sortie dédiée
  `ui/bloodshot/out/compare/93e6d91/at2-offset/`, historique intact) :
  - `verify.sh at2-offset` : 4 états distincts (3 appariés dont écarts
    `Δu = −12,5 µm`, `+12,5 µm`, `0` et 1 `out_of_b_range` à 200 µm), deux
    rendus identiques octet pour octet, `checksums.sha256` validé.
  - `scene.glb` : `a41fe965…` (48 764 octets) ; `manifest.json`
    `53451d15…` ; `plan.txt` `99e3c2be…`.
  - Captures : `f30` `84050364…`, `f90` `2c6c99f4…`, `f150` `d1635ec7…`,
    `f210` `ad93bc48…` (4 PNG distincts 1920×1080).
  - `compare.mp4` : `3d9e7d17…` (1920×1080, H.264, 60 ips, 240 images,
    4,00 s) ; aucune sortie de `at2` ni `elastic` modifiée (diff d'empreintes
    limité aux 12 nouveaux fichiers de `93e6d91/at2-offset/`).
  - Durée / pic RSS (`/usr/bin/time -v`, hors attente verrou) : construction
    `2,46 s` / `307 780 KiB`, 4 captures `1,46 s` / `300 564 KiB`, film
    `6,81 s` / `502 344 KiB`.

## Limites

- Maillages grossiers (8 triangles), sans estimation d'erreur de discrétisation.
- Comparaison restreinte aux pas calculés présents dans `a.txt` et `b.txt` ;
  hors plage B (`[37,5 ; 150] µm` pour AT2, `[25 ; 100] µm` pour `elastic`),
  aucune extrapolation n'est effectuée.
- Déplacements amplifiés ×100 à l'écran ; les couleurs des champs et de
  l'échelle viridis passent par le même rendu Bloodshot (comparer à l'échelle
  affichée).
- Provenance figée sur les exports présents dans `ui/compare/out/`
  (`e3d01d9`, `93e6d91/at2-offset`) ; aucun solveur `plane`/`solid` n'est
  reconstruit ici. Les exports historiques ne déclarent ni intégrité binaire
  inter-exécutions ni tolérance d'appariement : ces garanties ne leur sont pas
  prêtées.
- Limite d'interruption : une interruption ou panne pendant la courte phase de
  publication multi-fichiers (après le staging réussi), y compris un `KILL`,
  peut laisser un lot partiel sans `checksums.sha256` ou avec un mélange
  transitoire ; aucune empreinte n'est publiée avant la fin des renommages. Le
  verrou limite les exécutions concurrentes, pas un arrêt brutal.
  - **Interruption avant l'écriture de `manifest.json`** (premier rendu non
    marqué) : il n'y a aucune reprise automatique. Le rendu suivant refuse
    protectivement les noms réservés présents comme fichiers tiers ; choisir un
    `OUT_DIR` neuf, ou inspecter puis déplacer manuellement uniquement ses
    propres fichiers incomplets sans toucher aux fichiers tiers.
  - **Lot déjà marqué** (`manifest.json` présent) : une nouvelle exécution du
    même cas est possible ; vérifier ensuite `sha256sum -c checksums.sha256`.
  - **Temporaires après `KILL`** : des fichiers `.catory-publish.*` (dans
    `OUT_DIR` ou `stills/`) ou `.checksums.*` (dans `OUT_DIR`) peuvent subsister
    et ne sont pas nettoyés automatiquement à la relance. Après s'être assuré
    qu'aucun rendu ni verrou n'est actif, inspecter puis supprimer manuellement
    uniquement ces temporaires cachés nommés, sans suppression large ni
    toucher aux autres fichiers tiers.
