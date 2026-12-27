# Article

`catory.html` est autonome : lisible hors ligne et imprimable. Il est généré, ne pas le
modifier à la main.

```sh
python3 -I article/build.py                 # réécrit catory.html depuis les résultats du dépôt
python3 -I article/build.py --check         # catory.html est-il à jour ?
python3 -m unittest discover -s article -v  # chiffres, HTML, mise à jour
```

Python 3.9+, bibliothèque standard seule. Entrées : la table `SOURCES` de `build.py`. La 3D vient
de `ladder-797eff4.json`, comparé à la campagne historique `ladder.json`.

Après une nouvelle mesure, relancer les trois commandes. Une phrase qui n'est plus soutenue
par les chiffres arrête la construction (`claim`). Les cas et les niveaux attendus sont listés
dans `CMP_LEVELS` et `C3M_LEVELS`. La mesure de flexion 2D sur le moteur intégré (`m2di`)
vérifie aussi l'empreinte des sources publiées `workspace.blood`, `fem/*.blood` et
`plane/src/*.blood`. La section cohésive vérifie les états, les bilans, les points de référence
et les empreintes du rapport `benchmarks/cohesive/results.json`, ainsi que la concordance des
sources présentes, depuis `benchmarks/cohesive/README.md` et `damage/README.md`.

## Cas publics de référence

`public_cases.json` décrit chaque cas : source publique, données, valeurs de référence. Avec
`"result": null`, la page affiche la référence et dit qu'aucun résultat Catory n'est enregistré.
LE1 conserve le verdict négatif du critère initial de convergence dans son rapport.
Pour un autre cas, remplacer `null` par un objet de cette forme

```json
{"file": "plane/validation/le1/results.json",
 "command": "commande qui produit le fichier",
 "require": {"case/reference_sigma_yy_D_Pa": 92700000.0},
 "levels": "levels",
 "columns": [{"label": "DDL libres", "path": "free_dofs", "format": "int"},
             {"label": "σyy en D (MPa)", "path": "sigma_yy_D_Pa", "format": "f2", "op": "mega"}]}
```

`path` est relatif à un niveau. `require` compare des valeurs du fichier ; y ajouter l'indicateur
de réussite du banc. Les noms ci-dessus sont à vérifier contre le fichier livré. Mettre aussi à
jour `protocol` avec la définition de l'évaluation au bord.
