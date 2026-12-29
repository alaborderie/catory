# Diagnostic des témoins — écart `left_bottom` à `t2` (`ny=512`)

Lot strictement en lecture sur les preuves archivées, hors solveur. Nouveaux
fichiers uniquement : `diagnose_witness.py`, `test_diagnose_witness.py`,
`WITNESS.md`. Aucun ancien rapport, code, seuil, journal, `main`, binaire ou
verrou n'est modifié ; aucune campagne, aucun rejeu solveur, aucun build, aucun
GPU, aucun réseau, aucun fichier temporaire. Le mandat et la porte de PAUSE
avant `10M` restent inchangés et ne sont pas contournés.

## Outil et commandes

Outil Python standard, sans dépendance ni import du harnais :

```sh
python3 -B perf/phase5/parallel/diagnose_witness.py
python3 -B perf/phase5/parallel/diagnose_witness.py --json
python3 -B -m unittest perf.phase5.parallel.test_diagnose_witness -v
```

Il lit les quatre archives `results/ny512-parallel-traced.json`,
`results/ny256-parallel-traced.json`, `results/ny128-parallel-traced.json` et
`results/ny128-regression-512-cap.json`. Lorsque `raw_stdout` est présent et
non tronqué, il re-parse les 10 lignes, vérifie le SHA-256 contre
`stdout_sha256_set`, vérifie `raw_quantities` contre le stdout re-parsé, puis
recalcule tous les témoins (composantes `ux_m`/`uy_m`, différences absolues,
dénominateur `max(|ux_ref|, |uy_ref|, 1e-30)`, gap relatif, seuil et ratio au
seuil), les réactions, l'énergie, le travail, le bilan, l'écart de résidu vrai
et les écarts analytiques. Il compare aussi les traces de passes à la référence
et localise la première passe divergente. Pour `ny=256` et l'ancien `ny=128`,
`raw_stdout`/`raw_quantities` ne sont pas archivés : l'outil le signale et ne
recalcule rien depuis le brut ; il relit seulement les comparaisons dérivées
stockées (`worst_gaps_vs_reference`, `samples_detail[].comparison_to_reference`)
et les traces de passes.

Vérifications d'intégrité observées sur les archives actuelles :

| archive | SHA-256 | `raw_stdout` |
| --- | --- | --- |
| `ny512-parallel-traced.json` | `5700ee41b2be45d7cebcdecd44772ea0a5a9be727dc876c25c0a05863cd58ce5` | référence, `t1`, `t2` (SHA et quantités brutes conformes) |
| `ny256-parallel-traced.json` | `71b50c4b602cf1b9a7e6dad6edf34256f2948302449115e4dce34b73953c9414` | absent |
| `ny128-parallel-traced.json` | `d7809f9c2441233f256b29a008111027df5cec80ff3d52cc5e9c17c61ecb7e67` | absent |
| `ny128-regression-512-cap.json` | `0c8eb1badcf767982311d2ee3b45d06f46c675a36a96607b988bc5a5e887f8b5` | référence, `t1` à `t16` (SHA et quantités brutes conformes) |

Pour `ny=512` et la régression `ny=128`, les six champs
`worst_gaps_vs_reference` recalculés depuis le stdout brut sont exactement égaux
aux champs stockés (`stored_matches_recomputed.exact_equal_all=true`), et les
écarts analytiques stockés sont reproduits exactement. `t1` a des quantités
brutes exactement égales à la référence ; seul l'en-tête `p5scale`/`p5parallel`
change son SHA stdout, comme documenté.

## Recalcul `ny=512` : seul `witness_gap_tight` échoue, sur `left_bottom`

Comparaison `t2` vs référence, recalculée depuis `raw_stdout` (seuil témoin
inchangé `1e-10`, dénominateur de référence) :

| témoin | `ux_ref` | `uy_ref` | `Δux = ux_t2 − ux_ref` | `Δuy = uy_t2 − uy_ref` | dénominateur | gap | gap / seuil |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `left_mid` | `0` | `0` | `0` | `0` | `1e-30` | `0` | `0` |
| `right_mid` | `-3.887004211488583e-13` | `-1.9047148907652201e-3` | `+2.868425829597699e-16` | `+3.086506744631734e-15` | `1.9047148907652201e-3` | `1.6204560375919193e-12` | `0.0162` |
| `left_bottom` | `-1.0005987914798142e-8` | `-3.5698937885725662e-5` | `-9.153816967469198e-15` | `+2.2215343171809454e-14` | `3.5698937885725662e-5` | **`6.222970342401232e-10`** | **`6.2230`** |
| `right_top` | `9.5234743926198191e-4` | `-1.940413828523119e-3` | `-1.8765371201379111e-15` | `+3.7832150606709192e-15` | `1.940413828523119e-3` | `1.9496949594254266e-12` | `0.0195` |
| `center` | `-1.8475790809740713e-10` | `-4.7617327824939063e-4` | `+2.2938322796629292e-16` | `+1.9278740930050997e-15` | `4.7617327824939063e-4` | `4.048681816192543e-12` | `0.0405` |

Tous les autres contrôles `t2` vs référence sont dans les seuils inchangés :
`all_values_finite=true` ; réaction normalisée `4.691485989605226e-11 <= 1e-10` ;
énergie `1.961234608808387e-11 <= 1e-10` ; travail
`9.801696567677546e-12 <= 1e-10` ; bilan `4.28985913458746e-15 <= 1e-10` ;
écart absolu de résidu vrai `2.962011890610075e-14 <= 1e-12` ; seuls
`witness_gap_tight=false` et `failures=["witness_gap_tight"]`. Les résidus vrais
finaux restent acceptés : référence/`t1` `3.976260914990405e-11`, `t2`
`3.979222926881015e-11` (`<= 1e-10`). Aucun seuil n'est modifié.

Le dénominateur du gap est `max(|ux_ref|, |uy_ref|)`. À `left_bottom`
(noeud `0`, `y=-0.5`), le déplacement est petit (`|uy|≈3.57e-5`, `|ux|≈1e-8`)
alors qu'à `right_mid`/`right_top`/`center` il vaut `1.9e-3`/`1.9e-3`/`4.8e-4`.
Le gap relatif de `left_bottom` est donc amplifié par un dénominateur plus
petit que celui de `center` (facteur 13,3), de `right_mid` (facteur 53,4) et de
`right_top` (facteur 54,4), et son écart absolu maximal `|Δuy|=2.22e-14` est aussi
le plus grand des cinq (facteurs ~5.9 à 11.5 vs les autres écarts maximaux).
Cette observation explique pourquoi le seul seuil franchi est `left_bottom`
avec la métrique actuelle ; elle ne démontre pas à elle seule la cause
numérique interne de l'écart.

## Première divergence observable dans les archives

Pour `t2` vs référence à `ny=512`, la première passe archivée diffère déjà à
son terme :

| passe | config | itérations passe / total | résidu récursif rapporté | résidu vrai | statut |
| --- | --- | ---: | ---: | ---: | --- |
| 1 | référence / `t1` | `12523 / 12523` | `4.9773903264328205e-11` | `4.6291790774841803e-10` | `restart` |
| 1 | `t2` | `12508 / 12508` | `4.99029250646604e-11` | `4.646931311517858e-10` | `restart` |
| 2 | référence / `t1` | `4 / 12527` | `3.781206483210602e-11` | `3.976260914990405e-11` | `accept` |
| 2 | `t2` | `4 / 12512` | `3.7944724891345704e-11` | `3.979222926881015e-11` | `accept` |

L'archive ne contient ni trace par itération, ni vecteurs intermédiaires, ni
sommes partielles de blocs, ni stdout/stderr brut par-delà les champs extraits :
la première divergence **observable** est donc la fin de la passe 1
(`t2` : `-15` itérations, résidus récursif et vrai différents). Il est impossible
de savoir depuis ces seules archives à quelle itération la trajectoire diverge
pour la première fois, ni si le premier écart vient de `initial_rz`, de
`curvature`, de `next`, de `dot`, de `weighted` ou d'un autre site ; `bnorm` et
`rnorm` n'interviennent que dans l'arrêt et la normalisation, et
`final_recursive` (ligne 699) seulement dans le résidu rapporté. Les autres
paliers archivés montrent le
même type de première divergence en fin de passe 1 :

- `ny=128` régression (brut) et ancien rapport (dérivé identique) : une seule
  passe `accept` à `3107` itérations ; `t2`..`t16` ont le même stdout ; la passe
  diffère par `reported=4.902676841198416e-11` vs `4.909225485167984e-11` et
  `true=5.77829690642469e-11` vs `5.762825168472339e-11`, avec le même nombre
  d'itérations. Témoin le plus grand stocké/recalculé : `left_bottom`
  `3.90281903023278e-11` (`0.3903 × seuil`), sous le seuil.
- `ny=256` : deux passes, `6241` itérations (`t2`..`t16`) vs `6242`
  (`référence`/`t1`) ; passe 1 `6239` vs `6240` itérations, résidus différents ;
  témoin stocké le plus grand `left_bottom` `6.485401297152331e-11`
  (`0.6485 × seuil`), sous le seuil. Sans `raw_stdout` dans cette archive, ces
  valeurs par témoin restent des champs dérivés stockés, non recalculés depuis
  le brut ; seul le stdout brut de la régression `ny=128` permet de recalculer
  les témoins `ny=128`.

## Audit source Blood : noyaux vs réductions

Sources lues : `reference/pcg/main.blood`,
`reference/scale/src/command_tail.blood`, `src/parallel_tail.blood`.

- **Noyaux stencil et mises à jour.** Le chemin séquentiel `scale` appelle
  `apply` -> `apply_stencil` (`reference/pcg/main.blood:335-372`) avec blocs
  intérieurs `block_row` dans l'ordre fixe `a,b,c,d,e,f,g` et lignes de bord
  `boundary_row`. Le chemin parallèle `solve_pcg_parallel` appelle
  `apply_stencil_parallel` (`src/parallel_tail.blood:342-360`) vers
  `stencil_rows_part` (`310-340`) : chaque rangée complète est possédée par une
  tâche, chaque DDL est écrit une fois, les formules intérieures et
  `boundary_row_part` (`266-308`) conservent l'ordre des additions de
  `apply_stencil`/`boundary_row`. Les mises à jour `init_p_part`,
  `update_x_part`, `update_r_part`, `direction_p_part` (`174-238`) sont
  élément par élément avec la même expression et le même ordre que le cœur
  séquentiel. Le noyau de résidu vrai est identique dans les deux chemins :
  `apply_difference` (`440-460`, Neumaier) et `norm_compensated` (`397-413`)
  sont les mêmes fonctions pour `solve_scale_pcg` (`550-567`) et
  `solve_pcg_parallel` (`702-719`).
- **Réductions.** Le chemin séquentiel utilise `dot` (`reference/pcg/main.blood:423-427`),
  `weighted_diagonal` (`429-436`) et `norm` (`438-451`), qui accumulent sur
  tout le vecteur dans l'ordre des indices. Le chemin parallèle utilise
  `reduce_block`/`reduce_planned` (`src/parallel_tail.blood:9,82-152`) avec
  blocs fixes de `4096` termes accumulés en ordre puis blocs combinés en ordre
  (`1` à `257` blocs à `ny=512`), pour `initial_rz` (`645`), `curvature`
  (`668`), `next` (`weighted`, `680`), le contrôle fini (`690-691`), `rnorm`
  (`656`), `bnorm` (`norm_planned`, `154-161`, appelé ligne `622`) et
  `final_recursive` (ligne `699`). Le résultat est indépendant du nombre de
  tâches > 1, car les bornes de blocs ne dépendent que de `n`.
- **Conséquence sans sur-attribution.** Au niveau source, les seuls sites
  arithmétiques qui diffèrent entre `t1` et `t2` sont l'ordre/groupement des
  réductions ; les noyaux stencil et mises à jour sont écrits dans le même ordre
  par DDL. Mais il faut distinguer leur rôle : `bnorm` (ligne `622`) et `rnorm`
  (ligne `656`) n'interviennent que dans le critère d'arrêt (`target`,
  `rnorm <= target`) et la normalisation (`reported`, `true_relative`), sans
  modifier directement `x`, `r` ou `p` ; `final_recursive` (ligne `699`) ne sert
  qu'au résidu rapporté (`reported = final_recursive / bnorm`, ligne `701`).
  En revanche `initial_rz` (`645`), `curvature` (`668`) et `next` (`680`)
  alimentent `alpha = rz / curvature` et `beta = next / rz`, qui modifient
  `x`, `r` et `p` avant l'arrêt et peuvent donc faire diverger la trajectoire.
  Après le premier arrondi différent dans ces réductions actives, les deux
  trajectoires reçoivent des vecteurs différents : les noyaux évalués sur ces
  vecteurs différents contribuent aussi à l'écart final. Les archives ne
  permettent donc pas d'attribuer l'écart `left_bottom` à la seule réduction ni
  de quantifier séparément cette contribution sur la trajectoire réelle
  `ny=512`.

## Mini-test numérique discriminant à entrées fixes

`diagnose_witness.py` reproduit en Python standard les ordres exacts des
réductions séquentielles et fixes par blocs de `4096`, ainsi que les formules
de `apply_stencil`/`apply_stencil_parallel` (matrices locales T3, blocs
stencil, découpage par rangées). Les entrées sont fixes et construites pour
être exactes en binaire64 ; la référence haute précision utilise
`fractions.Fraction` (sommes exactes) et `decimal.Decimal` à 100 chiffres
(racine carrée).

| cas fixe | séquentiel | blocs fixes 4096 | référence haute précision | différence |
| --- | ---: | ---: | ---: | ---: |
| `dot` (`n=8192`, `2^53` puis `4096×2^-10`) | `2^53` | `2^53+4` | `2^53+4` exact | `4` |
| `weighted` (`n=8192`, `2^53` puis `4096×2^-10`) | `2^53` | `2^53+4` | `2^53+4` exact | `4` |
| `norm` (`n=8192`, `4096×1` puis `4096×2^-22`) | `64` | `64.0000000000018189…` | `sqrt(4096+2^-32)≈64.000000000001818989…` | `≈1.819e-12` |
| `dot` bloc partiel (`n=4103`, bloc final de 7 termes `0.5`) | `2^53` | `2^53+4` | `2^53+3.5` exact | `4` |

Dans ce mini-cas, le bloc fixe est exact pour `dot`/`weighted` et plus proche de
la référence que le séquentiel pour `norm` ; ce n'est pas une propriété
générale de l'ordre par blocs, seulement une vérification discriminante de
l'ordre des sommes. Les résultats des blocs fixes sont identiques pour
`1,2,4,8,16` tâches simulées (`task_independent=true`), conformément à la
décomposition réelle où seules les bornes de blocs comptent après la
parallélisation des blocs.

Séparation noyaux/réductions sur mini-cas `ny=4` (`nx=8`, `90` DDL), entrée
fixe : `apply_stencil_sequential` et `apply_stencil_parallel` sont **bit à bit
égaux** pour `2,3,4,8,16` tâches (`max_abs_difference=0`, `all_bitwise_equal=true`,
lignes fixes nulles vérifiées), tandis que les réductions ci-dessus diffèrent.
Cette égalité des bords du microtest est acquise par construction : les chemins
séquentiel et parallèle appellent tous deux `_boundary_row_part` (et
`_zero_fixed_rows` pour les lignes fixes nulles) ; le test vérifie donc la
cohérence du partitionnement, pas une équivalence indépendante avec le noyau
Blood. Le rapport `separation` de l'outil résume :
`reduction_order_differs_on_fixed_input=true`,
`kernel_partition_differs_on_fixed_input=false`. Cela sépare les deux sources
au niveau modèle source pour des entrées identiques ; cela ne remplace pas une
mesure sur le binaire réel.

## Sommes de bord initiales (`boundary_sums.py`)

Diagnostic source en lecture seule des scalaires initiaux `initial_rz =
dot(r, p)` et `bnorm = norm(r)` pour `r=b`, `p=inverse_diag*r`, `x0=0`. Il ne
reconstruit que les termes x des bords gauche/droit, conserve leurs indices
globaux `2*node` et les blocs fixes de `4096` DDL, sans vecteur global.
Complexité `O(ny + nombre de blocs)`, avec `nombre de blocs =
ceil(dofs/4096)` (`257` à `ny=512`).

```sh
python3 -B perf/phase5/parallel/boundary_sums.py
python3 -B perf/phase5/parallel/boundary_sums.py --json
python3 -B -m unittest perf.phase5.parallel.test_boundary_sums -v
```

À `ny=512` : `1 051 650` DDL, `1 024` termes x de bord libres (`511` gauche,
`513` droite) après exclusion des `2` DDL x fixes, dont `1 023` non nuls et
`1` terme nul conservé : `right_mid`, `j=256`, DDL global `526848`, avec
`r=p=r*p=+0.0`. Zéros totaux : `1 050 627 = 1 051 650 - 1 023`, dont
`1 050 626` omis (`= 1 051 650 - 1 024`) puisque ce terme nul est conservé.
Les `1 023` autres termes ont un carré et un `r*p` strictement positifs.

Résultats exacts (chemin blocs fixes moins chemin séquentiel) : `initial_rz`
`0x1.ab5ae002ee173p-2` (séquentiel) vs `0x1.ab5ae002ee16ep-2` (blocs), soit
`-5 ULP` (`-2.7755575615628914e-16`) ; `bnorm` `0x1.1964962791455p+15`
(séquentiel) vs `0x1.1964962791452p+15` (blocs), soit `-3 ULP`
(`-2.1827872842550278e-11`).

Limites : les fractions exactes portent sur les termes binaire64 déjà arrondis
(`r`, `p`, `r*p`), pas sur les valeurs physiques exactes ; le modèle source
binaire64 sans FMA ni réassociation n'est pas une preuve du binaire Blood
`0.0.22` ; ces scalaires initiaux ne figurent pas dans les archives ; un écart
initial ne prouve pas la cause de l'écart `left_bottom` archivé à `ny=512`.

## Limites de transposition et conditions de reprise

- **Modèle source, pas le binaire.** Le mini-test suppose une arithmétique
  IEEE-754 binary64, arrondi au plus proche pair, sans contraction FMA ni
  réassociation du compilateur. Il ne désassemble pas le binaire Blood
  `0.0.22`, ne mesure pas son code généré et ne rejoue pas le solveur
  (`description` de l'outil : « not a solver replay »). L'environnement
  `ny=512` archivé est un AMD Ryzen 7 3700X, Blood `0.0.22`, mais la
  transposition exacte au code machine n'est pas prouvée ici.
- **Archives partielles.** À `ny=512`, seuls référence, `t1`, `t2` existent
  (campagne unique arrêtée à `t2`, `t4`/`t8`/`t16` absents) ; les
  enregistrements bruts ne contiennent que les 5 témoins finaux et le stdout
  compact, pas les vecteurs nodaux, ni les scalaires par itération, ni les
  sommes partielles de blocs, ni le stderr brut complet (seules les passes
  extraites figurent dans le JSON). À `ny=256` et l'ancien `ny=128`, le stdout
  brut n'est pas archivé ; seule la régression `ny=128` permet un recalcul
  complet depuis le brut, et elle concorde exactement avec les champs dérivés
  de l'ancien rapport.
- **Cause non isolée.** Les preuves établissent le dépassement
  `left_bottom` (`6.222970342401232e-10 > 1e-10`) et la première divergence
  observable en fin de passe 1, ainsi que la présence d'un groupement de
  réductions différent au niveau source. Elles n'établissent pas l'itération
  exacte de première divergence, ni la part respective réduction/noyaux dans
  l'écart réel `ny=512`, ni que l'ordre par blocs serait plus ou moins précis
  que le séquentiel sur la trajectoire réelle. Aucun seuil n'est relâché et
  aucune conclusion de performance ou de répétabilité `ny=512` n'est tirée
  (`repeat=1`, campagne unique en échec).
- **Conditions de reprise, sans contournement de PAUSE.** Toute isolation
  causale plus fine sur le `ny=512` réel nécessiterait un nouveau mandat
  explicite autorisant un diagnostic borné du binaire réel (par exemple trace
  par itération de `bnorm`/`rnorm`/`initial_rz`/`curvature`/`next`, sommes
  partielles de blocs, ou comparaison bit à bit des sorties de noyaux et
  réductions sur vecteurs fixes identiques entre chemins séquentiel et
  parallèle), avec sorties brutes conservées et règles de garde/préflight
  inchangées. Ce diagnostic n'est pas exécuté ici : aucune nouvelle campagne,
  aucun build, aucun rejeu `ny=512`/`ny=1024` et aucune écriture de seuil ne
  sont proposés. La décision de PAUSE (`pause_gate.py` et ses critères,
  notamment avant `10M`) reste intacte ; toute reprise devra attendre
  l'autorisation explicite prévue par le mandat, sans modifier les seuils ni
  relancer automatiquement un calcul.
