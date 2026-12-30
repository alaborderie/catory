# Article

`catory.html` est autonome : lisible hors ligne et imprimable. Il est généré, ne pas le
modifier à la main.

```sh
python3 -I article/build.py                 # réécrit catory.html depuis les résultats du dépôt
python3 -I article/build.py --check         # catory.html est-il à jour ?
python3 -m unittest discover -s article -v  # chiffres, HTML, mise à jour
```

Python 3.9+, bibliothèque standard seule. Entrées : la table `SOURCES` de `build.py`. La 3D vient
de `ladder-797eff4.json`, comparé à la campagne historique `ladder.json`. L'étude spatiale Ep121
conserve les quatre maillages historiques dans `python/studies/notched_beam/mesh_refinement/results.json`
(binaire pré-J2). Le fichier `h8_direct.json` du même dossier décrit séparément les vingt pas
du maillage de 8 mm avec le nouveau classement des corrections d'arrondi. Les deux refus
antérieurs restent documentés dans le README de l'étude. Les
paliers PCG isolés séquentiels viennent de `perf/phase5/scale/results/ny384-trial-traced.json`,
`ny512-trial-traced.json`, `ny768-trial-traced.json` et `ny1024-trial-traced.json`, avec la décision
`ny1024-pause.json` ; les campagnes complètes du prototype parallèle viennent de
`perf/phase5/parallel/results/ny128-parallel-traced.json` et `ny256-parallel-traced.json`. Le rapport partiel
`ny512-parallel-traced.json` documente l’arrêt à deux fils sur le témoin `left_bottom`.
Ces deux prototypes restent distincts du moteur `plane` intégré. La note sur le tirant couplé vient de
`reinforced/README.md`. La commande `make -C reinforced test verify-tie2d` vérifie
les cas non affines et la comparaison analytique du béton élastique avec acier
élastoplastique. La validation expérimentale reste ouverte.

Après une nouvelle mesure, relancer les trois commandes. Une phrase qui n'est plus soutenue
par les chiffres arrête la construction (`claim`).

### Reproductibilité sans écrasement des références

La section `Sources des chiffres` de `catory.html` classe chaque source en trois statuts :

- **rejeu sur copie vierge (fichier distinct)** : les commandes écrivent dans un fichier séparé (`*.new.json`, `*-replay.json`, `integrated.json`, `fit.json`, `NEW.json` ou `/tmp/cohesive.json`) ou exécutent une vérification sans écraser le fichier de référence versionné (`results.json`, etc.), y compris pour les scripts à chemin par défaut (`comparisons/run.py --json ...`, `benchmarks/bench.py --output ...`).
- **commande historique figée** : commande rattachée à une révision, une campagne antérieure ou des sorties externes (`bar`, `s3d`, `m2d`, `m2dv`, `t256`, `thr`, `direct`, `c3m`, `refine`, `spatial`, `uncertainty`), avec sortie redirigée vers un fichier distinct ; les campagnes gelées ne sont pas suggérées au rejeu. Pour `c3m`, `comparisons/cast3m.py verify` compare Catory aux sorties Cast3M fournies sans écrire `comparisons/cast3m_results.json` (seule la sous-commande `compare` écrit ce fichier).
- **archive non rejouable** : archives historiques (`*_old`, `*_pre_*`, `s3dh`, `ny1024`, `par512`, `spatial_h8`), manifestes et preuves compactes hors ligne (`h8_bisect*`, `tie2d_*`, `exploratory_*`) conservés sans relance.

Les commandes historiques attestées à l'intérieur des rapports JSON (`PLASTIC_COMMANDS`, `CHAIN_COMMANDS`) restent inchangées. Lorsque des tests `unittest` sont affichés après une mesure vers `.new.json` (`bilayer`, `plastic`, `chain`), ils relisent le fichier de référence `results.json` (et non `.new.json`), tandis que `contact`, `finite_strain` et `cohesive` recalculent en mémoire sans lire le fichier écrit. Le générateur (`check_source_commands`) contrôle dans `SOURCES` et dans les blocs `<pre>` les options `--json`/`--output`/`--out`, les redirections `>`/`>>`/`>|`, les continuations `\`, les variables shell simples et `cd`, les chemins par défaut de `comparisons/run.py` et `benchmarks/bench.py`, ainsi que l'absence d'appel à `comparisons/cast3m.py compare`.

Les cas et les niveaux attendus sont listés
dans `CMP_LEVELS` et `C3M_LEVELS`. La flexion 2D sur le moteur intégré (`m2di`), la flexion, LE1, le bicouche et le
thermoélastique vérifient l'empreinte des sources `workspace.blood`, `fem/*.blood` et
`plane/src/*.blood` enregistrée dans leurs rapports. Pour ces mesures historiques, cette
empreinte est figée exactement sur celle mesurée avant l'évolution de `plane/src/at2_spectral.blood`
(correction d'itéré AT2 spectral), sans rejeu de ces campagnes depuis. Pour le bicouche et le
thermoélastique, l'empreinte des sources thermiques est également figée sur celle mesurée en
publication quarante (`thermal/src/*.blood` a évolué depuis en publications quarante-quatre et
quarante-cinq, sans rejeu de ces deux mesures). Les dossiers `plane/validation/history/` et
`perf/pcg/results/history/` conservent notamment les mesures effectuées avant chacune
des quatre modifications du solveur que décrit l’article (correctif J2, correction
mécanique spectrale, recherche par triplets et classement mécanique des corrections d’arrondi). La section cohésive vérifie les
états, les bilans, les points de référence
et les empreintes du rapport `benchmarks/cohesive/results.json`, ainsi que la concordance des
sources présentes, depuis `benchmarks/cohesive/README.md` et `damage/README.md`.
La section de confrontation quantitative vient de
`python/studies/notched_beam/uncertainty/results.json`, de son README et de son manifeste
`provenance.json` ; elle contrôle les rôles non aveugles, le calage `Ep134` séparé, les
contrôles `Ep235` et `Ep121`, la dispersion interéprouvettes, les sensibilités numériques,
le niveau `h = 8 mm` isolé et l’absence d’extrapolation ou de convergence. Le rejeu hors
ligne minimal est documenté depuis
`python/studies/notched_beam/uncertainty/replay/README.md`, `replay.py` et
`minimal_histories.json` ; aucune courbe tierce ni aucun chemin privé n’est publié.
Le raffinement emboîté du pas de charge à huit millimètres vient des preuves compactes
`python/studies/notched_beam/h8_refinement/bisect1_proof.json`,
`bisect2_proof.json` et `bisect3_refusal.json`, avec leurs notices ; il ne démontre ni
convergence ni validation. Le contrôle élastique du tirant T3 non affine vient de
`reinforced/validation/tie2d_nonaffine/PROOF.json` et de ses notices, avec six cas réels
sur trois maillages et deux domaines, sans ordre de convergence ni validation
expérimentale ou structurelle. Ces lots ne relancent aucun solveur.

L'extension française des études exploratoires sépare la minuscule source publique
`article/wu_elastic_source.json` (notice bibliographique Wu, DOI
`10.26190/unsworks/23066`, sans table tierce ni identifiant individuel) des agrégats
dérivés originaux `article/exploratory_aggregates.json`, avec la notice
`article/exploratory_notice.md`. Elle couvre la plage signée H1 sur 0→10 kN, la sensibilité
d'origine H3, l'inversion de signe sur 10 kN→Pcr pour la série à retrait élevé contextualisée
par la série à faible retrait, le bilan incrémental énergie-travail conditionnel du niveau
h = 8 mm et la vérification numérique `T3-NONAFF-PLAST` (6/6 cas complets en 80 pas, béton
élastique sans fissuration et acier élastoplastique en adhérence parfaite, aucun essai
expérimental, aucun ordre de convergence démontré, `p_obs` purement descriptif, invariance au
pas sous charge monotone sans décharge, exclusion de la famille plastique à 3,0 mm et lien
`ΔE_total = ½ U ΔR_x`, plafond 256 nœuds, sans résolution des problèmes ouverts
Ep121/h8/`first2` ni Mazars `gxy`), sans chemins privés, empreintes
privées, rapport brut ni prétention de reproductibilité publique de données absentes. Les
tests de mutation correspondants figurent dans
`article/test_article.py`. Aucune donnée brute ni aucun rapport privé n'est copié dans
`article/` ; le HTML est régénéré uniquement par `python3 -I -B article/build.py`.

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

## Mesures GPU citées dans le texte

Sur Radeon RX 6900 XT, voir le [produit Vulkan FP64](../perf/phase5/gpu/results/ny128.json)
et les essais hybrides [ny = 8](../perf/phase5/gpu_pcg/results/ny8-hybrid.json)
et [ny = 16](../perf/phase5/gpu_pcg/results/ny16-hybrid.json).
Chaque taille hybride a fait l’objet d’un seul essai. Ces archives documentent
la répartition du calcul entre CPU et GPU et ne démontrent aucun gain de vitesse.
