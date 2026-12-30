# Diagnostic et amélioration du benchmark NAFEMS LE1

Ce dossier (`plane/validation/le1_diagnostic/`) contient un diagnostic scientifique indépendant de l'échec du critère d'ordre de l'estimation extrapolée du benchmark NAFEMS LE1 (`estimate_order = -0,04495291047054602` à `n = 512`), ainsi que l'évaluation sur champs connus et hors échantillon d'estimateurs et de variantes de maillage sans ajustement à la cible.

> **Invariant préservé :** le dossier historique [`plane/validation/le1/`](../le1/) (`le1.py`, `results.json`, `replay.json`, `test_le1.py`, `README.md`), ses seuils, ses données et son verdict `FAIL` (`passed: false`) sont strictement intacts.
>
> **Artefact vérifié :** les tableaux des sections 2 et 3 proviennent de [`results_diagnostic.json`](results_diagnostic.json) (généré par `run_diagnostic.py`, porte de vérification bloquante passée ; complété par [`plane/validation/le1/replay.json`](../le1/replay.json) pour les grandeurs archivées). La suite [`test_diagnostic.py`](test_diagnostic.py) (10 tests OK, aucun sauté) contrôle les invariants clés, les patch tests et la cohérence du JSON.

---

## 1. Synthèse des résultats

1. **Séparation des trois sources d'écart sur les preuves archivées (`replay.json`, `results.json`) :**
   - **Erreur du solveur écartée :** `results.json` et `replay.json` concordent à `0,000e+00` (reproductibilité entre versions du moteur). Un résidu relatif ne borne pas à lui seul une contrainte locale sans le conditionnement, mais deux éléments indépendants écartent l'erreur de résolution : (i) sur `n = 4..64`, notre solveur direct indépendant par Cholesky bande (`solver.py`) reproduit `replay.json` à `≤ 5,58e-12` relatif (`2,53e-12` à `n = 64`, pour un résidu PCG de `5,0e-11`), et (ii) l'énergie de déformation converge proprement à l'ordre 2 jusqu'à `n = 512` (`1,524 → 1,826 → 1,946 → 1,984 → 1,996 → 1,999`, résidu vrai `5,70e-10`, écart énergie/travail `4,09e-13`). Le saut inter-maillages $|\Delta_{512}| = 0,0694$ MPa ($7,49 \times 10^{-4}$ relatif) reste hors d'échelle face à l'erreur itérative.
   - **Arrondi de la référence (`92,7 MPa`) sans effet sur `-0,04495` :** `add_orders()` calcule `estimate_order` uniquement à partir des différences inter-maillages $\Delta_k = \hat\sigma(h_k) - \hat\sigma(h_{k-1})$. La référence publiée n'entre pas dans ce calcul. L'arrondi ($\pm 0,05$ MPa, soit $[92,65 ; 92,75]$ MPa) n'affecte que `error_vs_reference` ; les limites asymptotiques à 3 points (`n = 128, 256, 512`) de `extrapolated` (`92,665` MPa) et de `corner_cell` (`92,663` MPa) se situent toutes deux dans l'intervalle d'arrondi de `92,7` MPa.
   - **Cause arithmétique de l'ordre `-0,04495` :** l'estimation historique `E0 = 1,5 * cell(0) - 0,5 * cell(1)` suit un développement $\hat\sigma(h) = \sigma_0 + c_1 h + c_2 h^2$ ($h = 1/n$) dont les termes $O(h)$ et $O(h^2)$ sont de **signes opposés** : sur `n = 128, 256, 512`, $\sigma_0 = 92,6646$ MPa, $c_1 = +53,87$ MPa, $c_2 = -3126,8$ MPa. Cette compétition crée un maximum local près de `n ≈ 116–128` (`92,895` MPa), un changement de signe de $\Delta_k$ entre `n = 128` et `n = 256` (`estimate_order = null`), puis une décroissance lente en $O(h)$ par au-dessus donnant $\log_2(\Delta_{256}/\Delta_{512}) = -0,04495$.

2. **Mécanisme identifié (protocole [`PROTOCOL.md`](PROTOCOL.md)) :**
   - **H3 (géométrie courbe / interpolation) n'est pas la cause première :** sur l'interpolant nodal exact $I_h u$ du maillage elliptique LE1 (`K3a`, `diag_NE`), l'erreur de `E0` est purement $O(h^2)$ ($p_{\text{exact}} = 1,94$, $c_1 = +0,08$ MPa). À l'inverse, sur un rectangle droit sans aucune courbure (`K1`), la solution de Galerkin $u_h$ reproduit qualitativement le dépassement non monotone de LE1 (`c1 = +13,95` MPa contre `+53,87` MPa sur LE1, $p_{\text{exact}} = -0,28$).
   - **Effet de couche limite de Galerkin au bord (H1) couplé à la topologie locale des diagonales (H2) :** avec `u_y = 0` sur `y = 0`, le maillage réfléchi reste symétrique par construction, mais la topologie locale au coin $D$ (2 triangles touchant $D$ pour `diag_NE` contre 1 pour `diag_NW`) et l'anisotropie directionnelle des diagonales unidirectionnelles près du bord induisent une perturbation de Galerkin en $O(h)$ présentant un saut positif marqué entre la cellule de bord `i = 0` et `i = 1` : sur `K1` et `K2` (bord libre), l'erreur normalisée est fortement positive en `i = 0` (`+7,35/n` et `+1,88/n` MPa) contre négative ou quasi nulle en `i = 1` (`-1,74/n` et `-0,004/n`) ; sur `K3b` (arc interne chargé), les deux cellules sont négatives (`-3,99/n` et `-6,98/n` à `n = 32`, soit `K3b − K3a ≈ -2,8/n` et `-5,8/n`), conservant le même sens de saut `cell(0) − cell(1) > 0`. L'extrapolation linéaire `1,5 * cell(0) - 0,5 * cell(1)` **amplifie** ce saut de couche limite. Inverser les diagonales (`diag_NW`) inverse le signe de $c_1$ (`+13,95 → -8,65` sur `K1`, `+3,47 → -2,30` sur `K2`, `+6,15 → -7,32` sur `K3b`).

3. **Résultat négatif majeur sur maillage fixe `diag_NE` :**
   - Sur le maillage unidirectionnel `diag_NE`, **aucun estimateur de post-traitement local testé** (`E0`, `E0x`, `E1`, `E2a`, `E2b`, `E3`) n'élimine de façon fiable le terme $O(h)$ sur les cas courbes (`K2` à bord libre, `K3b` et `V1` avec tractions sur l'arc interne) :
     - `E1` (sautant la cellule 0) réduit $c_1$ sur `K1` (`+0,014`) et d'un facteur ~3 sur `K2` (`+3,70 → +1,11`), mais `p_exact` bondit à `3,55` à `n = 64` sur `K2` (signe d'un dépassement imminent) et `E1` échoue au critère `p_exact ∈ [1,8 ; 2,2]` sur `V1` (`p_exact = 1,74`, $c_1 = -1,75$).
     - `E2a` (SPR quadratique) conserve $c_1 = +8,54$ sur `K1`, $+1,90$ sur `K2`, $+3,51$ sur `V1`. `E2b` (SPR décalé `i=1..3`, mesuré jusqu'à `n = 64`) conserve $c_1 = +4,93$ sur `K1`, $+1,68$ sur `K2`, $+2,30$ sur `V1` (et $-2,87$ sur `K3b` à `n = 32`). `E0x` (extrapolation linéaire par centroïde/aire) conserve $c_1 = +14,66$ sur `K1`, $+3,69$ sur `K2`, $+6,80$ sur `V1`.
     - `E3` (différences finies nodales sur $u_h$) conserve $c_1 = +25,89$ sur `K1`, $+6,36$ sur `K2`, $+13,24$ sur `V1` (la couche limite de Galerkin affecte aussi les gradients nodaux en $O(h)$).

4. **Candidat retenu (`E4` : `diag_cross + E0`) vs pistes exploratoires (`diag_alt + E0`, `diag_cross + E3`) :**
   - **`diag_cross + E0` (candidat préenregistré `E4`, 4 triangles par cellule avec nœud central) :** **seul candidat préenregistré** conforme sur `K1` ($p_{\text{exact}} = 2,00$, $p_{\text{self}} = 2,00$, $c_1 = +0,001$), `K2` ($p_{\text{exact}} = 1,97$, $p_{\text{self}} = 1,93$, $c_1 = -0,011$, soit ~340× moins de biais $c_1$ que `diag_NE` à `n = 64`) **et** en validation hors échantillon `V1` ($p_{\text{exact}} = 1,93 \in [1,8 ; 2,2]$, $p_{\text{self}} = 1,82 \in [1,5 ; 2,5]$, $c_1 = -0,070$). Sur `K3b` (évalué uniquement jusqu'à `n = 32`, écart déclaré §4.5), `diag_cross + E0` n'atteint pas encore les critères à `n = 32` ($p_{\text{exact}} = 1,74$, $p_{\text{self}} = 0,87$).
   - **`diag_cross + E3` (piste exploratoire) :** conforme sur `K1` (`2,00` / `2,00`), `K2` (`1,93` / `1,83`), `K3b` à `n = 32` (`1,97` / `1,84`) et `V1` (`1,95` / `1,89`), mais échoue sur `V2` / LE1 (`p_self = 6,17`, léger pic +0,02 % à `n = 48`).
   - **`diag_alt + E0` (piste exploratoire, non préenregistrée comme `E4`, coût nul en DDL) :** donne d'excellents résultats sur `K1` ($p_{\text{exact}} = 2,00$) et `K2` ($p_{\text{exact}} = 1,97$, ~370× moins de $c_1$ à `n = 64`), **mais échoue aux critères préenregistrés sur `V1`** ($p_{\text{exact}} = 1,72 < 1,8$ et $p_{\text{self}} = 1,10 < 1,5$), au même titre que `E1`. Elle reste donc une piste exploratoire à tester à `n ≥ 128`, et non un estimateur validé.
   - **Portée sur `V2` (NAFEMS LE1, `n ≤ 64` uniquement) :** aucun dépassement n'est observé pour `diag_alt + E0` (`92,241` MPa) ni `diag_cross + E0` (`92,281` MPa) à `n = 64` (alors que `diag_NE + E0` a déjà dépassé `92,664` MPa dès `n = 64` à `92,805` MPa). **Cependant, `n ≤ 64` ne suffit pas à démontrer la correction du défaut de LE1 :** `diag_NE` est lui aussi monotone jusqu'à `n = 64` avec un ordre apparent (`1,89`) plus proche de 2 que `diag_alt`/`diag_cross` (`1,56`), et son erreur absolue à `n = 64` face à `92,664` MPa (`+0,141` MPa) est ~3× plus petite que celle de `diag_alt` (`-0,423` MPa) ou `diag_cross` (`-0,383` MPa). La preuve définitive sur LE1 exige `n = 128, 256, 512` sur le binaire `plane`.

---

## 2. Porte de vérification du solveur indépendant (`solver.py`)

Avant les expériences, le solveur indépendant Python/NumPy (`solver.py`, Cholesky bande directe) a été vérifié (seuil bloquant dans `run_diagnostic.py` : patch test $\le 10^{-13}$, accord `replay.json` $\le 10^{-8}$) :
- Patch test de contrainte constante (seuil bloquant `1e-13`) : `5,22e-15` (`diag_NE`), `5,36e-15` (`diag_NW`), `1,09e-14` (`diag_alt`), `2,31e-14` (`diag_cross`). Les tests unitaires vérifient en plus le cisaillement pur et la traction hydrostatique sur le maillage elliptique (`< 1e-13`).
- Champs analytiques `K1`, `K2`, `K3`, `V1` : loi de Hooke et $\nabla\cdot\sigma = 0$ vérifiées par différences finies à $\le 3,2 \times 10^{-10}$.
- Reproduction de [`plane/validation/le1/replay.json`](../le1/replay.json) (`diag_NE`) :

| `n` | Résidu relatif (NumPy) | Écart relatif `E0` vs `replay.json` | Écart relatif `corner_cell` | Écart relatif énergie |
| ---: | ---: | ---: | ---: | ---: |
| 4 | `1,19e-14` | `3,49e-12` | `2,58e-12` | `2,67e-14` |
| 8 | `4,32e-14` | `5,58e-12` | `4,81e-12` | `3,15e-14` |
| 16 | `1,88e-13` | `2,80e-12` | `2,34e-12` | `1,13e-14` |
| 32 | `6,93e-13` | `5,42e-12` | `5,39e-12` | `4,10e-13` |
| 64 | `2,70e-12` | `2,53e-12` | `2,55e-12` | `6,88e-13` |

---

## 3. Résultats chiffrés (issus de `results_diagnostic.json`)

### 3.1 Discrimination H1 / H2 / H3 (`E0`, `n = 4, 8, 16, 32`)

Note sur les conditions aux limites : `K1` et `K2` ont un **bord interne libre** (comme LE1) ; `K3` (`σ_xx(D) = +30` MPa) et `V1` (`σ_xx(D) = 0` en $D$ seul, tractions non nulles ailleurs sur l'arc interne, pic `σ_yy = 195` MPa en `(0, 1)`) portent des **tractions consistantes non nulles sur l'arc interne**.

| Cas | Motif | Erreur `n=16` (MPa) | Erreur `n=32` (MPa) | $p_{\text{exact}}(16\to 32)$ | $p_{\text{self}}(32)$ | $c_1$ (MPa) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `K1` (rectangle droit, bord libre) | `diag_NE` | `+0,2268` | `+0,2747` | `-0,28` | `4,25` | `+13,95` |
| `K1` (rectangle droit, bord libre) | `diag_NW` | `-0,6843` | `-0,3062` | `1,16` | `1,62` | `-8,65` |
| `K1` (rectangle droit, bord libre) | `diag_alt` | `-0,3809` | `-0,0950` | `2,00` | `2,02` | `+0,01` |
| `K1` (rectangle droit, bord libre) | `diag_cross` | `-0,3676` | `-0,0918` | `2,00` | `2,00` | `+0,00` |
| `K2` (Lamé circulaire, bord libre) | `diag_NE` | `+0,0867` | `+0,0760` | `0,19` | `None` | `+3,47` |
| `K2` (Lamé circulaire, bord libre) | `diag_NW` | `-0,1454` | `-0,0723` | `1,01` | `1,29` | `-2,30` |
| `K2` (Lamé circulaire, bord libre) | `diag_alt` | `-0,0651` | `-0,0169` | `1,95` | `1,89` | `-0,04` |
| `K2` (Lamé circulaire, bord libre) | `diag_cross` | `-0,0640` | `-0,0166` | `1,94` | `1,88` | `-0,04` |
| `K3a` (ellipse, interpolant $I_h u$) | `diag_NE` | `+0,1079` | `+0,0281` | `1,94` | `1,85` | `+0,08` |
| `K3b` (ellipse, Galerkin $u_h$, arc chargé) | `diag_NE` | `-0,4297` | `-0,0113` | `5,25` | `1,63` | `+6,15` |
| `K3b` (ellipse, Galerkin $u_h$, arc chargé) | `diag_NW` | `-2,2232` | `-0,6702` | `1,73` | `1,57` | `-7,32` |
| `K3b` (ellipse, Galerkin $u_h$, arc chargé) | `diag_alt` | `-0,9781` | `-0,2656` | `1,88` | `1,63` | `-1,35` |
| `K3b` (ellipse, Galerkin $u_h$, arc chargé) | `diag_cross` | `-0,0752` | `-0,0226` | `1,74` | `0,87` | `-0,24` |

Profil spatial de couche limite $n \cdot (\bar\sigma_{yy}(i) - \sigma_{yy}^{\text{exact}}(c_i))$ (MPa) à `n = 32` sur `diag_NE` pour $i = 0, 1, 2, 3, 4$ :
- `K1` : `[+7,351, -1,737, -1,625, -1,283, -1,036]`
- `K2` : `[+1,876, -0,004, -0,366, -0,415, -0,397]`
- `K3a` (interpolant) : `[-1,162, -1,132, -1,105, -1,081, -1,059]` (divisé par 2 entre `n = 16` et `n = 32` : pur $O(h^2)$)

### 3.2 Calibration des estimateurs (`K1`, `K2` jusqu'à `n = 64` ; `K3b` jusqu'à `n = 32`)

| Cas | Motif | Estimateur | Erreur finale (MPa) | $p_{\text{exact}}$ | $p_{\text{self}}$ | $c_1$ (MPa) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `K1` (`n=64`) | `diag_NE` | `E0` | `+0,18319` | `0,58` | `None` | `+14,659` |
| `K1` (`n=64`) | `diag_NE` | `E0x` | `+0,18319` | `0,58` | `None` | `+14,659` |
| `K1` (`n=64`) | `diag_NE` | `E1` | `-0,13058` | `2,00` | `1,97` | `+0,014` |
| `K1` (`n=64`) | `diag_NE` | `E2a` | `+0,11453` | `0,74` | `0,15` | `+8,543` |
| `K1` (`n=64`) | `diag_NE` | `E2b` | `+0,06084` | `0,55` | `-3,67` | `+4,932` |
| `K1` (`n=64`) | `diag_NE` | `E3` | `+0,37627` | `0,89` | `0,69` | `+25,894` |
| `K1` (`n=64`) | `diag_alt` | `E0` | `-0,02374` | `2,00` | `2,00` | `+0,002` |
| `K1` (`n=64`) | `diag_cross` | `E0` | `-0,02295` | `2,00` | `2,00` | `+0,001` |
| `K1` (`n=64`) | `diag_cross` | `E3` | `-0,00193` | `2,00` | `2,00` | `-0,000` |
| `K2` (`n=64`) | `diag_NE` | `E0` | `+0,04789` | `0,67` | `-1,38` | `+3,699` |
| `K2` (`n=64`) | `diag_NE` | `E0x` | `+0,04571` | `0,56` | `None` | `+3,693` |
| `K2` (`n=64`) | `diag_NE` | `E1` | `-0,00448` | `3,55` | `2,03` | `+1,106` |
| `K2` (`n=64`) | `diag_NE` | `E2a` | `+0,01767` | `-0,62` | `4,06` | `+1,895` |
| `K2` (`n=64`) | `diag_NE` | `E2b` | `+0,01005` | `None` | `3,25` | `+1,680` |
| `K2` (`n=64`) | `diag_NE` | `E3` | `+0,09288` | `0,90` | `0,73` | `+6,358` |
| `K2` (`n=64`) | `diag_alt` | `E0` | `-0,00429` | `1,97` | `1,94` | `-0,010` |
| `K2` (`n=64`) | `diag_cross` | `E0` | `-0,00424` | `1,97` | `1,93` | `-0,011` |
| `K2` (`n=64`) | `diag_cross` | `E3` | `+0,00077` | `1,93` | `1,83` | `+0,005` |
| `K3b` (`n=32`) | `diag_NE` | `E0` / `E1` / `E2a` / `E2b` / `E3` | `-0,011` / `-0,191` / `-0,196` / `-0,198` / `+0,143` | `5,25` / `1,35` / `2,02` / `1,63` / `None` | `1,63` / `-1,38` / `0,48` / `-0,43` / `2,15` | `+6,15` / `-4,45` / `+0,16` / `-2,87` / `+13,69` |
| `K3b` (`n=32`) | `diag_cross` | `E0` / `E3` | `-0,0226` / `-0,0355` | `1,74` / `1,97` | `0,87` / `1,84` | `-0,24` / `-0,04` |

### 3.3 Validation hors échantillon (`V1`) et cible (`V2 / NAFEMS LE1`, `n ≤ 64`)

**`V1` (champ harmonique non polynomial sur l'ellipse LE1, arc interne chargé sauf `σ_xx(D) = 0`, $\sigma_{yy}^{\text{exact}}(D) = 70,0$ MPa) :**

| Motif | Estimateur | Erreur `n=16` (MPa) | Erreur `n=32` (MPa) | Erreur `n=64` (MPa) | $p_{\text{exact}}(32\to 64)$ | $p_{\text{self}}(64)$ | $c_1$ (MPa) | Critères préenregistrés |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `diag_NE` | `E0` | `+0,28936` | `+0,15365` | `+0,09204` | `0,74` | `1,14` | `+6,865` | Échec |
| `diag_NE` | `E0x` | `+0,12348` | `+0,10887` | `+0,08037` | `0,44` | `-0,96` | `+6,803` | Échec |
| `diag_NE` | `E1` | `-0,84149` | `-0,27921` | `-0,08347` | `1,74` | `1,52` | `-1,750` | Échec (`p_exact < 1,8`) |
| `diag_NE` | `E2a` | `+0,05275` | `+0,05241` | `+0,04056` | `0,37` | `-5,13` | `+3,514` | Échec |
| `diag_NE` | `E2b` | `-0,17888` | `+0,01141` | `+0,02081` | `-0,87` | `4,34` | `+2,299` | Échec |
| `diag_NE` | `E3` | `+0,77150` | `+0,37473` | `+0,19711` | `0,93` | `1,16` | `+13,239` | Échec |
| `diag_NW` | `E0` | `+0,07906` | `-0,02107` | `-0,03675` | `-0,80` | `2,68` | `-4,030` | Échec |
| `diag_alt` *(explor.)* | `E0` | `-0,02764` | `-0,01105` | `-0,00334` | `1,72` | `1,10` | `-0,074` | **Échec** (`p_exact < 1,8`, `p_self < 1,5`) |
| `diag_cross` (`E4`) | `E0` | `-0,15291` | `-0,04243` | `-0,01116` | `1,93` | `1,82` | `-0,070` | **Conforme** |
| `diag_cross` *(explor.)* | `E3` | `+0,10255` | `+0,02737` | `+0,00707` | `1,95` | `1,89` | `+0,029` | **Conforme** |

**`V2` (NAFEMS LE1, référence arrondie `92,7` MPa, limite asymptotique archivée `≈ 92,664` MPa — deux échelles séparées `(4,8,16,32,64)` et `(12,24,48)`) :**

| Motif | Estimateur | `n=16` | `n=32` | `n=48` | `n=64` | $p_{\text{self}}(16,32,64)$ | $p_{\text{self}}(12,24,48)$ | Écart à `92,664` (`n=64`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `diag_NE` | `E0` | `89,0119` | `92,0007` | `92,6148` | `92,8049` | `1,89` *(puis `-0,045` à 512)* | `1,66` | `+0,141` *(dépassement)* |
| `diag_alt` | `E0` | `88,2032` | `91,2181` | `91,9533` | `92,2411` | `1,56` | `1,46` | `-0,423` |
| `diag_cross` | `E0` | `88,6543` | `91,3603` | `92,0213` | `92,2807` | `1,56` | `1,46` | `-0,383` |
| `diag_cross` | `E3` | `92,4039` | `92,6753` | `92,6844` | `92,6791` | `6,17` *(pic +0,02 % à 48)* | `3,55` | `+0,015` *(non monotone)* |

Ajustements à 3 points sur `n = 32, 48, 64` (publiés tous les deux pour éviter tout choix de modèle) :
- Modèle libre $O(h) + O(h^2)$ : `diag_alt` donne $\sigma_0 = 92,786$ MPa, $c_1 = -19,54$ MPa ; `diag_cross` donne $\sigma_0 = 92,774$ MPa, $c_1 = -17,92$ MPa.
- Modèle contraint $O(h^2) + O(h^3)$ ($c_1 = 0$) : `diag_alt` et `diag_cross` donnent tous deux $\sigma_0 = 92,650$ MPa (`92,6500` et `92,6497`).
Ces deux ajustements montrent que `n ≤ 64` reste en régime pré-asymptotique sur LE1 et ne tranche pas seul l'existence d'un éventuel résidu $O(h)$ à `n = 128..512`.

---

## 4. Limites, résultats négatifs et écarts déclarés au protocole

1. **Résultat négatif sur maillage fixe `diag_NE` :** aucun post-traitement local testé (`E0`, `E0x`, `E1`, `E2a`, `E2b`, `E3`) n'élimine de manière fiable le terme $O(h)$ sur les cas courbes.
2. **Échec de `diag_alt + E0` sur `V1` et limites sur `K3b` :** malgré son coût nul en DDL et son ordre 2 sur `K1`/`K2`, `diag_alt + E0` échoue aux critères préenregistrés sur `V1` (`p_exact = 1,72`, `p_self = 1,10`). `diag_cross + E0` (`E4`) est le seul candidat préenregistré conforme sur `K1`, `K2` et `V1` (sur `K3b`, arrêté à `n = 32`, il donne `1,74` / `0,87` et n'est pas évalué à `n = 64`).
3. **Légère non-monotonicité de `diag_cross + E3` sur LE1 :** bien que conforme sur `K1`, `K2`, `K3b` (`n = 32`) et `V1`, et ~25× plus proche de `92,664` MPa que `E0` à `n = 64` (`92,679` MPa), `diag_cross + E3` présente un léger pic (+0,02 % à `n = 48`) qui fait diverger `p_self` (`6,17`).
4. **Preuve sur LE1 limitée à `n ≤ 64` :** démontrer que `diag_cross + E0` (ou la piste exploratoire `diag_alt + E0`) supprime le défaut d'ordre de LE1 en régime asymptotique exige une exécution à `n = 128, 256, 512` sur le binaire Catory `plane` en mode PCG (`cg jacobi` uniquement). `run_diagnostic.py` fournit `--write-le1-model` et `--eval-le1-model` (pour `diag_cross` et `diag_alt`), avec validation en flux de l'intégrité du fichier (6 en-têtes sans doublon, comptes du titre et de DDL, coordonnées nodales imprimées, von Mises fini et positif, sans modifier `bending.py`) et verdict explicite conservant toutes les mesures en échec numérique (réactions nodales imprimées et libres, résultante, déplacements imposés exacts, bilans `# equilibrium` et recalculés, résidu vrai, énergie, contrainte et von Mises `≤ 1e-8`). Codes de sortie CLI : `0` (conforme), `1` (échec numérique, JSON écrit sur stdout), `2` (erreur d'intégrité ou d'E/S, stdout vide). Critères d'acceptation fixés avant étape 2 : `p_self(128, 256, 512) ∈ [1,5 ; 2,5]`, convergence monotone, `|écart à 92,7 MPa| ≤ 1 %`, tous les bilans et résidus `≤ 1e-8`.
5. **Écarts déclarés par rapport à `PROTOCOL.md` :**
   - `PROTOCOL.md` a été rédigé avant les calculs mais n'avait pas été commité avant leur exécution ; LE1 ayant motivé les hypothèses (limite `~92,664` MPa déjà connue), `V2` est une validation cible et non un hors-échantillon aveugle (contrairement à `V1`).
   - Écarts d'implémentation : `K3b` arrêté à `n = 32` (non évalué à `n = 64`) ; `b2 = 0` dans `K3` ; variante tangente/normale de `E3` non implémentée ; `E0x`, `diag_alt + E0` et `diag_cross + E3` ajoutés comme comparaisons exploratoires ; seuil du patch test fixé à `1e-13` (vs `1e-14` dans `PROTOCOL.md`).

---

## 5. Commandes reproductibles

```sh
python3 -m unittest plane/validation/le1_diagnostic/test_evaluator.py -v   # tests synthétiques sans solveur (~0,2 s)
python3 -m unittest discover -s plane/validation/le1_diagnostic -v
python3 plane/validation/le1_diagnostic/run_diagnostic.py \
    --json plane/validation/le1_diagnostic/results_diagnostic.json
python3 plane/validation/le1_diagnostic/run_diagnostic.py --write-le1-model diag_cross 128 le1_cross_128.txt
python3 plane/validation/le1_diagnostic/run_diagnostic.py --eval-le1-model diag_cross 128 le1_cross_128.out
```
