# Référence analytique indépendante — tirant 2D béton armé (T3 + armature droite)

Le [calcul couplé](../tie2d_coupled/README.md) couvre le béton élastique et l’acier élastoplastique. La branche Mazars reste une référence analytique.

Ce dossier fournit l'oracle analytique indépendant en arithmétique `decimal.Decimal` (précision 50 chiffres, bibliothèque standard Python uniquement, sans import du solveur ni du pilote de production) et le jeu de référence [`reference.json`](reference.json) pour le cas de bout en bout de tirant rectangulaire 2D béton armé à adhérence parfaite sous traction homogène.

> **Portée et non-revendications.** Aucun calcul éléments finis n'est exécuté dans ce lot. Ce jeu ne constitue **aucune validation expérimentale ni structurale** : il fixe uniquement une solution de patch analytique exacte (déformation affine homogène, adhérence parfaite, $\nu = 0$, sans glissement acier-béton, sans fissure localisée ni régularisation non locale).

## 1. Géométrie, paramètres SI et conditions aux limites

Tous les paramètres sont des décimaux exacts en unités SI (m, Pa, N, J) avec $L \neq 1\text{ m}$ et $t \neq 1\text{ m}$ afin qu'une omission d'un facteur $L$ ou $t$ dans les forces, tangentes ou énergies ne puisse être masquée :

| Grandeur | Symbole | Valeur SI | Justification |
| --- | --- | --- | --- |
| Longueur | $L$ | $0{,}80\text{ m}$ | $L \neq 1$, $h_x = L/4 = 0{,}20\text{ m}$ exact |
| Hauteur | $H$ | $0{,}15\text{ m}$ | $N_y = 3 \Rightarrow h_y = 0{,}05\text{ m}$ exact |
| Épaisseur brute | $t$ | $0{,}10\text{ m}$ | $t \neq 1$, section brute $A_{\text{gross}} = 0{,}015\text{ m}^2$ |
| Maillage T3 structuré | $N_x \times N_y$ | $4 \times 3$ | 20 nœuds, 24 T3 (aire $A_e = 0{,}005\text{ m}^2$), 31 DDL libres (dont 6 nœuds strictement intérieurs) |
| Armature axiale droite | $y_b$ | $0{,}075\text{ m} = H/2$ | Centrée dans la bande médiane $[0{,}05;\,0{,}10]$, traverse 8 T3 ($L_e = 0{,}10\text{ m}$ par triangle), jamais sur une arête partagée |
| Section d'acier | $A_s$ | $3{,}0 \times 10^{-4}\text{ m}^2$ | Taux d'armature $\rho = A_s/A_{\text{gross}} = 2\,\%$ exact |
| Section nette béton | $A_{c,\text{net}}$ | $0{,}0147\text{ m}^2$ | $A_{\text{gross}} - A_s$, volume net $V_{c,\text{net}} = 0{,}01176\text{ m}^3$, $V_s = 2{,}4\times 10^{-4}\text{ m}^3$ |
| Béton (élastique) | $E_c, \nu$ | $30\text{ GPa},\; 0$ | $\nu = 0$ annule $\sigma_{yy}$ et $\sigma_{xy}$ sur le champ affine |
| Béton (option Mazars) | $K_0, A_T, B_T$ | $10^{-4},\; 0{,}8,\; 10\,000$ | Branche traction uniaxiale ($\beta = 1$, $\nu = 0$) |
| Acier élastoplastique | $E_s, f_y, H_s$ | $210\text{ GPa},\; 500\text{ MPa},\; 2\text{ GPa}$ | Écrouissage isotrope linéaire, $\varepsilon_y = f_y/E_s = 1/420 \approx 2{,}381\times 10^{-3}$ |

**Conditions aux limites** (pilotage en déplacement) :
- Bord gauche $x = 0$ : $u_x(0, y) = 0$ pour les 4 nœuds.
- Bord droit $x = L$ : $u_x(L, y) = \bar{u} = \varepsilon L$ pour les 4 nœuds.
- Blocage rigide transverse : $u_y(0, 0) = 0$ uniquement au nœud 0.
- Bords inférieur $y = 0$ et supérieur $y = H$ : libres de contrainte.

Ces conditions éliminent exactement les 3 modes rigides sans induire de réaction transversale, et admettent le champ de déplacement affine exact :
$$u_x(x, y) = \varepsilon x, \qquad u_y(x, y) = 0 \quad \Longrightarrow \quad \varepsilon_{xx} = \varepsilon,\; \varepsilon_{yy} = 0,\; \gamma_{xy} = 0.$$

## 2. Convention de volume béton net et difficulté d'une réduction locale non uniforme

Dans un triangle T3 $e$ d'aire $A_e$, de volume béton effectif $V_{c,e} = A_e t_{c,e}$ et de contrainte uniforme $\boldsymbol{\sigma}_c = (\sigma_c, 0, 0)^T$ (puisque $\nu = 0$), les forces nodales internes béton valent :
$$f_{c,e,ix} = V_{c,e}\,\frac{y_j - y_k}{2 A_e}\,\sigma_c = \frac{t_{c,e}}{2}\,(y_j - y_k)\,\sigma_c, \qquad f_{c,e,iy} = 0.$$
Les composantes nodales selon $y$ sont nulles **par hypothèse** sur la branche de patch : avec $\nu = 0$, $u_y = 0$, $\varepsilon_{yy} = \gamma_{xy} = 0$ et une armature purement axiale $\mathbf{e} = (1, 0)$, on a $\sigma_{yy} = \sigma_{xy} = 0$ et $f_{s,y} = 0$. Un contrôle indépendant complet $\mathbf{B}_e^T \mathbf{D}_c \mathbf{B}_e \mathbf{u}_e$ sur champ perturbé non trivial (avec $f_y \neq 0$) est inclus dans `test_oracle.py`.

Pour chaque segment d'armature $P_k Q_k$ de longueur $L_k$ orienté selon $\mathbf{e}_x$ dans le triangle $e_k$, sous effort axial uniforme $N_s = A_s \sigma_s$ :
$$f_{s,k,ix} = N_s L_k b_{k,ix} = N_s \bigl(\lambda_i^{(e_k)}(Q_k) - \lambda_i^{(e_k)}(P_k)\bigr), \qquad f_{s,k,iy} = 0.$$

Comme les fonctions de forme linéaires $\phi_v$ sont continues à travers les arêtes internes, la somme acier se télescope exactement sur tout maillage T3 conforme :
$$F_{s,vx} = N_s \bigl(\phi_v(P_{\text{fin}}) - \phi_v(P_{\text{début}})\bigr) = 0 \quad \text{en tout nœud libre } v.$$

### Analyse exacte de la réduction volumique locale $V_{c,e} = A_e t - A_s L_e$

1. **Identité de télescopage en traction uniaxiale pure ($\sigma_{yy} = \sigma_{xy} = 0$)** :
   Puisque $\lambda_i$ est affine sur $e$ et $Q_e - P_e = L_e \mathbf{e}_x$, on a $L_e \frac{y_j - y_k}{2 A_e} = L_e \frac{\partial N_i}{\partial x} = \lambda_i(Q_e) - \lambda_i(P_e)$. Ainsi :
   $$f_{c,e,ix}^{\text{local}} = \underbrace{\frac{t}{2}(y_j - y_k)\sigma_c}_{\text{béton brut uniforme}} - \underbrace{A_s \sigma_c \bigl(\lambda_i(Q_e) - \lambda_i(P_e)\bigr)}_{\text{se télescope exactement}}.$$
   En traction uniaxiale pure avec $\nu = 0$, l'équilibre discret aux nœuds libres reste donc exactement satisfait **même sur un maillage distordu** (vérifié dans `reference.json` en déplaçant le nœud intérieur 7 de $(0{,}40;\,0{,}05)$ à $(0{,}40;\,0{,}055)$ : résidu maximal libre $= 0\text{ N}$).

2. **Deux difficultés réelles de la réduction locale élément par élément** (quantifiées dans `local_reduction_limits_audit`) :
   - **Rupture dès que $\sigma_{yy} \neq 0$ ou $\sigma_{xy} \neq 0$** : le terme transverse $-A_s L_e \frac{\partial N_i}{\partial y}\sigma_{yy}$ (et le cisaillement $-A_s L_e \frac{\partial N_i}{\partial y}\sigma_{xy}$) ne se télescopent pas le long de $\mathbf{e}_x$. Sur le maillage de référence soumis à $\sigma_{yy} = 1\text{ MPa}$ ou $\sigma_{xy} = 1\text{ MPa}$ uniforme, la réduction locale crée un résidu parasite aux nœuds intérieurs de **$1\,200\text{ N}$** (selon $y$ pour $\sigma_{yy}$, selon $x$ pour $\sigma_{xy}$, contre **$0\text{ N}$** pour une épaisseur nette uniforme).
   - **Perte de positivité au raffinement du maillage ($h \to 0$)** : pour les triangles traversés, $A_e \sim h^2$ alors que $L_e \sim h$. Dès que $h_y \le A_s/t = 3\text{ mm}$ (par exemple $N_y = 51$, $h_y \approx 2{,}94\text{ mm}$), l'épaisseur locale $t_{c,\text{mid}} = t - A_s/h_y = -0{,}002\text{ m}$ devient **négative**.

### Deux formulations vérifiables sans double comptage

Sur la géométrie centrée $4 \times 3$ ($h_y = 50\text{ mm} \gg 3\text{ mm}$), les deux formulations satisfont **exactement** l'équilibre local (résidu libre nul sur les 31 DDL libres), l'équilibre global ($R_x(L) = -R_x(0) = A_{c,\text{net}}\sigma_c + A_s\sigma_s$, moment nul autour de $y = H/2$) et la conservation de volume ($V_{c,\text{net}} + V_s = V_{\text{gross}} = 0{,}012\text{ m}^3$) :

- **Formulation 1 — Volume béton net local aligné par bande** : $t_{c,\text{mid}} = t - A_s/h_y = 0{,}094\text{ m}$ dans les 8 T3 de la bande centrale, $t_{c,\text{out}} = 0{,}10\text{ m}$ dans les 16 T3 externes. Volume conservé élément par élément et globalement, strictement positif tant que $h_y > A_s/t$.
- **Formulation 2 — Épaisseur béton nette uniforme** : $t_{\text{net}} = t - A_s/H = 0{,}098\text{ m}$ sur les 24 T3. Volume conservé globalement, positif pour tout raffinement $h \to 0$ et équilibré même si $\sigma_{yy} \neq 0$, au prix d'un étalement transversal de la déduction de volume béton.

Les grandeurs globales (déplacement, réaction résultante, tangente, énergie, dissipation) sont **identiques** entre les deux formulations ; seule change la répartition nodale des réactions sur les 4 nœuds de $x = 0$ et $x = L$ (tabulée pour les deux formulations dans `reference.json`).

## 3. Lois constitutives, bilan énergétique et historiques de référence

- **Acier élastoplastique** (écrouissage isotrope linéaire) :
  $\sigma_{\text{tr}} = E_s(\varepsilon - \varepsilon_p)$, $f_{\text{tr}} = |\sigma_{\text{tr}}| - (f_y + H_s \alpha)$. Si $f_{\text{tr}} > 0$ : $\Delta\gamma = f_{\text{tr}}/(E_s + H_s)$, $\varepsilon_p \leftarrow \varepsilon_p + \operatorname{sgn}(\sigma_{\text{tr}})\Delta\gamma$, $\alpha \leftarrow \alpha + \Delta\gamma$, $E_{s,t} = E_s H_s/(E_s + H_s)$. Énergie stockée $\psi_s = \frac{\sigma_s^2}{2 E_s} + \frac{1}{2} H_s \alpha^2$, dissipation cumulée $\phi_s = f_y \alpha$.
- **Béton élastique (cas principal `elastic_concrete_ep_steel`)** :
  $\sigma_c = E_c \varepsilon$, $E_{c,t} = E_c$, $\psi_c = \frac{1}{2} E_c \varepsilon^2$, dissipation nulle. Toutes les valeurs sont des **rationnels exacts**.
- **Béton endommageable Mazars en traction (cas compagnon justifié `mazars_tension_concrete_ep_steel`)** :
  Avec $\nu = 0$ et $\varepsilon_{yy} = \gamma_{xy} = \varepsilon_{zz} = 0$, la déformation équivalente de Mazars vaut $\tilde{\varepsilon} = \max(\varepsilon, 0)$ et $\kappa = \max(\kappa_{\text{préc}}, \varepsilon, 0)$. Pour $\kappa > K_0$ :
  $$1 - D(\kappa) = (1 - A_T)\frac{K_0}{\kappa} + A_T e^{-B_T(\kappa - K_0)}, \qquad \sigma_c = (1 - D) E_c \varepsilon, \qquad \psi_c = \frac{1}{2}(1 - D) E_c \varepsilon^2.$$
  La dissipation continue exacte sur une branche monotone $[\kappa_a, \kappa_b]$ ($\kappa_b > K_0$) admet une primitive élémentaire :
  $$\Delta \phi_c = \int_{\max(\kappa_a, K_0)}^{\kappa_b} \frac{1}{2} E_c \kappa^2 D'(\kappa)\,d\kappa = \left[\frac{E_c}{2}\left((1 - A_T)K_0 \kappa - A_T\left(\kappa^2 + \frac{2\kappa}{B_T} + \frac{2}{B_T^2}\right)e^{-B_T(\kappa - K_0)}\right)\right]_{\max(\kappa_a, K_0)}^{\kappa_b}.$$
  **Avertissement instabilité et adoucissement (pas 2)** : au pas 2 ($\varepsilon = 2{,}5\times 10^{-4}$), l'adoucissement local du béton rend non seulement la tangente globale négative ($K_T \approx -68{,}85\text{ MN/m}$), mais la matrice tangente restreinte aux DDL libres $K_{ff}$ devient **indéfinie** (**3 valeurs propres négatives** observées par référence EF indépendante sur ce maillage $4\times 3$) et le **point fixe sécant local non relaxé est également instable** (rayon spectral $\approx 1{,}33$ ; une perturbation de $10^{-12}$ à $10^{-4}$ conduit vers un équilibre localisé non affine à $R \approx 41\,128\text{ N}$ au lieu de $44\,250\text{ N}$ malgré un résidu sous seuil). Par conséquent :
  - **PCG n'est pas garanti** sur $K_{ff}$ et le point fixe sécant non relaxé ne garantit pas le maintien sur la branche homogène ;
  - **exiger le contrôle du champ de déplacement affine** (et pas uniquement du résidu libre) ;
  - **recommander un solveur direct pivoté sur la tangente cohérente avec prédicteur tangent ou affine** (pas de simple mise à jour des déplacements de bord depuis l'état précédent) pour suivre la branche de patch ;
  - la branche affine reste une solution d'équilibre discrète exacte mais ne démontre aucune unicité ni localisation indépendante du maillage.
- **Grandeurs globales, définition de `secant_N_per_m` et bilan énergétique** :
  $$R_x(L) = A_{c,\text{net}}\sigma_c + A_s \sigma_s, \quad K_T = \frac{A_{c,\text{net}} E_{c,t} + A_s E_{s,t}}{L}, \quad K_S = \frac{A_{c,\text{net}}(1 - D) E_c + A_s E_s}{L},$$
  $$U = V_{c,\text{net}}\psi_c + V_s \psi_s, \quad \Phi = V_{c,\text{net}}\phi_c + V_s \phi_s.$$
  **Définition sans ambiguïté de `secant_N_per_m`** : $K_S$ désigne la raideur de l'opérateur **sécante béton $(1-D)E_c$ + raideur élastique acier $E_s A_s / L$**. Après plastification de l'acier ($\varepsilon_p \neq 0$), $K_S$ est **différente de la raideur corde $R_x(L)/\bar{u}$** (qui n'est d'ailleurs plus définie à $\bar{u} = 0$ alors que $K_S > 0$ reste bien définie).
  Sur chaque pas des deux historiques, le bilan exact $W_{\text{ext}} = U + \Phi$ est vérifié à $< 10^{-40}\text{ J}$ en `Decimal`, et recoupé indépendamment dans `test_oracle.py` par quadrature numérique de Simpson avec découpage aux seuils ($K_0$, $\varepsilon_y$).

### Synthèse numérique — cas principal (`elastic_concrete_ep_steel`)

| Pas | $\varepsilon$ | $\bar{u}$ (mm) | Régime acier | $R_x(L)$ (N) | $K_T$ (MN/m) | $U$ (J) | $\Phi_{\text{cum}}$ (J) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | elastic | 0 | 630,0000 | 0 | 0 |
| 1 | $1{,}0\times 10^{-3}$ | 0,8 | elastic | 504 000,00 | 630,0000 | 201,6000 | 0 |
| 2 | $2{,}0\times 10^{-3}$ | 1,6 | elastic | 1 008 000,00 | 630,0000 | 806,4000 | 0 |
| 3 | $3{,}0\times 10^{-3}$ | 2,4 | plastic | 1 473 367,92 | 551,9929 | 1 731,2491 | 73,5849 |
| 4 | $4{,}0\times 10^{-3}$ | 3,2 | plastic | 1 914 962,26 | 551,9929 | 2 967,7132 | 192,4528 |
| 5 | $2{,}0\times 10^{-3}$ | 1,6 | elastic | 906 962,26 | 630,0000 | 710,1736 | 192,4528 |
| 6 | 0 | 0 | elastic | −101 037,74 | 630,0000 | 65,4340 | 192,4528 |
| 7 | $3{,}0\times 10^{-3}$ | 2,4 | elastic | 1 410 962,26 | 630,0000 | 1 637,3434 | 192,4528 |

### Synthèse numérique — cas compagnon (`mazars_tension_concrete_ep_steel`)

| Pas | $\varepsilon$ | Régimes (béton / acier) | $D$ | $R_x(L)$ (N) | $K_T$ (MN/m) | $U$ (J) | $\Phi_{\text{cum}}$ (J) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | elastic / elastic | 0 | 0 | 630,0000 | 0 | 0 |
| 1 | $5{,}0\times 10^{-5}$ | elastic / elastic | 0 | 25 200,00 | 630,0000 | 0,5040 | 0 |
| 2 | $2{,}5\times 10^{-4}$ | damage / elastic | 0,741496 | 44 250,08 | −68,8506 | 4,4250 | 3,4130 |
| 3 | $1{,}0\times 10^{-3}$ | damage / elastic | 0,979901 | 71 863,54 | 78,2602 | 28,7454 | 10,2100 |
| 4 | $3{,}0\times 10^{-3}$ | damage / plastic | 0,993333 | 159 187,92 | 0,7429 | 154,2331 | 90,8721 |
| 5 | $4{,}0\times 10^{-3}$ | damage / plastic | 0,995000 | 159 782,26 | 0,7429 | 159,4252 | 213,2680 |
| 6 | $1{,}0\times 10^{-3}$ | secant / elastic | 0,995000 | −35 832,74 | 81,5062 | 10,6858 | 213,2680 |
| 7 | 0 | secant / elastic | 0,995000 | −101 037,74 | 81,5062 | 65,4340 | 213,2680 |

## 4. Tolérances justifiées pour le solveur Blood

Pour un solveur 2D T3 + armatures en IEEE 754 `f64` ($\epsilon_{\text{mach}} \approx 2{,}22\times 10^{-16}$) sur ce maillage $4\times 3$ de 40 DDL, le conditionnement observé de la matrice libre $K_{ff}$ est $\kappa(K_{ff}) \in [5{,}6\times 10^3;\; 1{,}2\times 10^4]$ :

- **Déplacement nodal** : `rel = 1e-12`, `abs = 1e-15 m` (tolérances de référence conservées sans relâchement).
- **Critère d'arrêt Newton vs déplacement** : en raison de $\kappa(K_{ff}) \sim 10^4$, arrêter Newton dès que `max |r_free| <= 1e-12 * max(|R_x(L)|, 1 N)` **ne suffit pas** à garantir `1e-12` sur les déplacements aux pas 4–7 (écarts observés jusqu'à $3{,}6\times 10^{-14}\text{ m}$). Le solveur doit donc exiger en plus soit un critère sur le pas (`||Δu_free||_∞ <= 1e-14 * max(u_bar, 1 m)`), soit **1 à 2 itérations de polissage Newton** après franchissement du seuil de résidu, sans relâcher les tolérances de référence.
- **Réaction globale et nodale** : `rel = 1e-12`, `abs = 1e-9 N` (cohérent avec des réactions jusqu'à $2\times 10^6\text{ N}$).
- **Tangente globale $K_T$** :
  - **Tangente analytique assemblée** (`tangent_analytical_rel = 1e-11`) ;
  - **Différence finie centrée en `f64`** (`tangent_fd_f64_rel = 1e-8`) : au pas 2 Mazars ($\varepsilon = 2{,}5\times 10^{-4}$), la meilleure erreur relative **observée** sur la grille de pas testée ($q = 10^{-5}$) atteint déjà $7{,}0\times 10^{-11}$, à laquelle s'ajoute la propagation du résidu solveur ; la borne distincte `1e-8` fournit une marge prudente pour un contrôle par DF `f64`.
- **Énergie stockée et dissipation** : `rel = 1e-12`, `abs = 1e-12 J`.
- **Résidu nodal libre** : `max |r_free| <= 1e-12 * max(|R_x(L)|, 1 N)` (nécessaire mais non suffisant seul pour le déplacement, voir ci-dessus).

Si le futur solveur Mazars utilise un opérateur **sécant béton + élastique acier** plutôt qu'une tangente cohérente, comparer sa raideur assemblée à `global.secant_N_per_m` ($K_S$, distincte de $R/\bar{u}$ après plastification) et la dérivée $dR/d\bar{u}$ à `global.tangent_N_per_m`.

## 5. Interface conseillée pour le couplage Blood

Pour coupler proprement le béton T3 et l'assemblage acier multi-T3 sans modifier les contrats existants :

1. **Déclaration explicite de la convention de volume net** dans le fichier modèle :
   - `net_volume local` (déduit $A_s L_e$ de $A_e t$ dans chaque T3 traversé et **refuse avec code 2** tout triangle tel que $A_e t - A_s L_e \le 0$), ou
   - `net_volume uniform` (utilise $t_{\text{net}} = t - (\sum A_s L_k)/(A_{\text{tot}})$ si la géométrie est un tirant prismatique).
   Un seul mode actif par modèle ; refus en cas d'ambiguïté ou d'omission.
2. **Découpage/affectation unique des segments d'armature** : chaque segment $P_k Q_k$ est rattaché à exactement un T3 hôte ; si un segment longe une arête partagée, l'affectation unique doit être explicite et contrôlée (sinon refus).
3. **Historique par pas de déplacement imposé** (`step u_bar_m` ou liste de fractions) : chaque pas valide localement l'état béton et l'état acier avant d'accepter l'incrément (essai immuable, aucune mutation d'historique en cas de non-convergence).
4. **Sortie structurée par pas** : `step`, `u_bar_m`, `reaction_left_N`, `reaction_right_N`, `reaction_y_N`, `max_free_residual_N`, `tangent_N_per_m` (ou `secant_N_per_m` clairement nommé), `concrete_energy_J`, `steel_energy_J`, `steel_dissipation_J`, `concrete_dissipation_J` (si calculée), plus les réactions nodales sur $x = L$ pour vérifier la formulation retenue.

## 6. Commandes de reproduction et vérification

Depuis la racine du dépôt :

```sh
python3 -I reinforced/validation/tie2d_reference/oracle.py --check reinforced/validation/tie2d_reference/reference.json
python3 -I -m unittest discover -s reinforced/validation/tie2d_reference -v
```

Pour régénérer `reference.json` :

```sh
python3 -I reinforced/validation/tie2d_reference/oracle.py --write reinforced/validation/tie2d_reference/reference.json
```
