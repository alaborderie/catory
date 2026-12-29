# Comparateur reproductible `ui/compare`

Outil stdlib Python 3, sans dépendance ni modification des interfaces web ou
natives, qui compare deux vrais calculs Blood `plane` d'un même exemple
(`elastic-strip` ou `at2-strip`) via `ui.solver` et `ui.bridge`.

## Commande

Depuis la racine du dépôt :

```sh
python3 ui/compare/run.py ID A_UM B_UM OUTPUT_DIR
```

- `ID` : `elastic-strip` ou `at2-strip`.
- `A_UM`, `B_UM` : charges imposées en micromètres, décimales finies dans les
  bornes de l'exemple (`10` à `500` µm pour `elastic-strip`, `20` à `300` µm
  pour `at2-strip`).
- `OUTPUT_DIR` : répertoire neuf à créer ; si la cible existe déjà (répertoire,
  fichier ou lien), le script échoue sans rien modifier.
- En cas de succès : code `0`, stdout vide, dossier complet contenant `a.txt`,
  `b.txt` (format `CATORY 1`), `comparison.csv` et `manifest.json`.
- En cas d'erreur : code non nul (`2` pour mauvais nombre d'arguments, `1` pour
  erreur d'entrée, de calcul ou d'écriture), diagnostic en français sur stderr,
  stdout vide, aucun résultat partiel ni répertoire temporaire résiduel.

Le binaire Blood `plane` est résolu par `catory.engine.find_binary` (`CATORY_PLANE`,
`CATORY_HOME`, ou `plane/build/plane` du dépôt) ; aucun chemin local n'est imposé
par le produit. Chaque calcul passe par `ui.solver.solve`, qui prend lui-même le
verrou partagé `/tmp/catory-heavy.lock` sans double prise ni attente.

## Règles de comparaison

- Direction : chaque pas de `A` est apparié au pas de `B` le plus proche en
  déplacement imposé (`displacement_um`), avec une marge flottante absolue
  `marge = 8 * 2.220446049250313e-16 * max(1, abs(uA), max(abs(uB)))` µm.
- Égalité de distance (`distance <= minimum + marge`) : le plus petit
  déplacement imposé de `B` l'emporte, puis le premier indice de frame de `B`
  en cas de doublon exact.
- Hors plage calculée de `B` seulement au-delà de cette marge
  (`uA < min(B) - marge` ou `uA > max(B) + marge`) : statut `out_of_b_range`,
  colonnes `B` et écarts vides, aucune extrapolation.
- Les valeurs brutes sont conservées pour les écarts signés `B - A`
  (`delta_displacement_um`, `delta_force_n`, champs nodaux `delta_ux_*`,
  `delta_uy_*`, `delta_damage_*` pour AT2, et norme maximale `delta_u_norm_max_um`).
- Intégrité binaire : le binaire `plane` est haché avant `A`, puis revérifié
  après `A` et après `B` ; toute modification fait échouer la commande sans
  rien publier. Une interruption (`KeyboardInterrupt`) nettoie le répertoire de
  staging sans résultat partiel.
- Aucun pourcentage n'est calculé ni écrit.

## Fichiers produits

- `a.txt`, `b.txt` : sorties `CATORY 1` générées par `ui.bridge.run.write_result`.
- `comparison.csv` : CSV ASCII, fins de ligne LF, décimales exactes sans exposant.
- `manifest.json` : JSON reproductible (clés triées, aucun champ temporel ni
  chemin privé hors dépôt) contenant unités, paramètres du modèle, règles de
  comparaison, empreinte SHA-256 du binaire `plane` et des sorties, provenance
  et contrôles.

Des sorties de référence ignorées par Git sont préparées sous
`ui/compare/out/at2` (`at2-strip 300 150`) et `ui/compare/out/elastic`
(`elastic-strip 200 100`) pour l'UI et Bloodshot.

## Tests

```sh
python3 -m unittest discover -s ui/compare/tests -v
```

Précondition : le binaire Blood `plane` doit être compilé pour les tests réels. Depuis la racine du dépôt :

```sh
flock /tmp/catory-heavy.lock make -C plane plane
```

Le binaire peut aussi être fourni via `CATORY_PLANE=/chemin/vers/plane` (ou `CATORY_HOME`). Sans binaire compilé, les tests réels ne peuvent pas s'exécuter.
