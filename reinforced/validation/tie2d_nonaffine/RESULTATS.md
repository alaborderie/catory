# Notice de résultats — vérification spatiale hors ligne du tirant T3 non affine

Cette notice résume la **preuve compacte** [`PROOF.json`](PROOF.json), générée
en lecture seule depuis le rapport intégré de `main` `8442108` par
[`proof.py`](proof.py), et contrôlée par [`test_proof.py`](test_proof.py).
La source est le rapport complet de SHA-256
`9814effa4c181f0ed48567c4229bf06b679b59f23d9a333ba286dcb6f3b78356` ; ni le
rapport brut, ni la sortie brute du solveur, ni un chemin privé ne sont copiés
dans ce dossier. Aucun solveur n'a été relancé et aucun critère ni le pilote
`nonaffine.py` n'a été modifié. Les constantes et le budget du pilote intégré
sont réutilisés par [`proof.py`](proof.py) (`nonaffine.CRITERIA`,
`evaluate_case`, `evaluate_study`, `parse_raw_coupled_stdout`).

## Portée et non-revendications

- Vérification **spatiale** élastique hors ligne sur trois maillages emboîtés
  par domaine (trapèze non affine et rectangle de contrôle affine), deux
  chargements (`u_bar = 0` puis `40 µm`), six cas réels.
- **Aucune preuve d'ordre de convergence** et **aucune validation
  expérimentale ou structurelle** : le périmètre du rapport l'indique
  explicitement (`no convergence-order proof and no experimental validation`).
- La **non-affinité** mesure l'**hétérogénéité** du champ de déformation entre
  éléments (écart énergétique relatif à sa moyenne d'aire). Ce n'est pas une erreur de calcul : elle est non nulle sur le trapèze (pente des bords
  inclinés) et nulle à l'arrondi près sur le rectangle affine.
- Limites conservées : élasticité linéaire parfaite uniquement, concentrations
  de contraintes aux extrémités de la barre et aux bords inclinés non résolues,
  maillage fin non tensoriel.

## Provenance, critères et prévols

| Élément | Valeur vérifiée |
| --- | --- |
| Commit de base | `8442108274efd8bf3160a4639106c54d45b50eba` (`main`, propre) |
| `reinforced/pilot.py` | SHA-256 `b321806395bd0016527b7b45b33638b7798ec967245106c84adb46dba9e470d0` |
| `nonaffine.py` | SHA-256 `fdf93b410d644809654b5a683cbf9e6d67a76aebc6b68a1d885007912842bcdf` |
| Garde `preflight.py` | commit `af585a6`, SHA-256 `a0af5e69a4736e632adcfdc0073e8cb145adc7e6631c8257e7aba3e5251da38f` |
| Binaire mesuré | SHA-256 `8558b14852625d0d6ad9eb1c444d7d6cfac307f8ffbeb6c0a45cdbf949264b61`, 527 752 octets, identique avant verrou et sous verrou |
| Critères | les 45 entrées sont identiques à `nonaffine.CRITERIA` ; empreinte canonique `0650f99ea1176441500967464ef90751718363d0d0fa290dd58df8e89bb2cc39` |
| Budget mémoire | 404,28 MiB requis (431 DDL libres, 384 T3, 1 314 enregistrements), sous le plancher de 4 GiB |
| Six prévols | `margin_ok`, `swap_excluded`, `cgroup_v2_verified` et limite finie tous vrais ; disponibilité effective 13 966 221 312 à 14 065 332 224 octets, marge 9 671 254 016 à 9 770 364 928 octets |

Les six empreintes brutes `stdout`/`stderr`, les SHA d'entrée et le SHA du
binaire ont été revérifiés ; chaque sortie brute a été reparsée et réévaluée
par les contrôles hors ligne existants, sans écart avec les champs du rapport.

## Énergies par maillage, non-affinité, réactions et élasticité

Chaque cas est en `PASS`, sans échec, avec ratio maximal de critère `<= 1`
(le plus grand est la fraction de déformation acier sous le seuil plastique).

| Cas | Nœuds / T3 / seg. / DDL | Énergie stockée pas 1 (J) | Non-affinité | Réaction pilotée `x` (N) | Résidu max. pas 1 (N) | Déformation acier max. | Ratio critère max. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trapezoid\|L0` | 21 / 24 / 12 / 35 | 0,438034890832480 | 0,116915779663 | 21 901,744541624 | 1,637e-11 | 5,952e-5 | 0,0249998 |
| `trapezoid\|L1` | 65 / 96 / 24 / 119 | 0,437817030762972 | 0,119056382109 | 21 890,851538149 | 4,900e-11 | 5,994e-5 | 0,0251749 |
| `trapezoid\|L2` | 225 / 384 / 48 / 431 | 0,437751290210801 | 0,119722135736 | 21 887,564510540 | 3,911e-11 | 5,991e-5 | 0,0251619 |
| `rectangle\|L0` | 21 / 24 / 12 / 35 | 0,534000000000000 | 7,987e-16 | 26 700,000000000 | 3,456e-11 | 5,000e-5 | 0,0210000 |
| `rectangle\|L1` | 65 / 96 / 24 / 119 | 0,534000000000000 | 3,340e-15 | 26 700,000000000 | 2,137e-11 | 5,000e-5 | 0,0210000 |
| `rectangle\|L2` | 225 / 384 / 48 / 431 | 0,534000000000002 | 2,702e-15 | 26 700,000000000 | 4,775e-11 | 5,000e-5 | 0,0210000 |

- **Élasticité** : le béton suit la loi `elastic`, qui impose `damage = kappa = 0`
  par construction ; le maintien de l'acier sous le seuil est vérifié sur les
  six cas (tous les segments acier en régime `elastic`, `steel_plastic_strain`,
  `alpha` et toutes les dissipations — segments, densités et globales —
  exactement `0`) et la plasticité n'est pas exercée. La déformation nominale
  vaut `u_bar/L = 5e-5` ; le maximum rectangle est `5e-5` et le maximum trapèze
  côté acier `5,994e-5` (cas `L1`), soit environ `2,5 %` du seuil
  `f_y/E_s = 2,381e-3`.
- **Réactions et équilibre** : au pas 1, `réaction fixée x` = opposé de
  `réaction pilotée x` à l'arrondi près, `réaction fixée y` reste entre
  `-2,5e-14` et `3,8e-13 N`, et le résidu maximal brut reste `<= 4,9e-11 N`.
  Le ratio d'équilibre maximal par cas reste `<= 9,95e-4`.
- **Énergie du trapèze** : décroissance monotone
  `U(L0) > U(L1) > U(L2)`, baisse totale `2,83600621679425e-4 J`
  (`>= 1e-8 J`). Le rectangle donne `0,534 J` aux trois niveaux dans la
  tolérance affine `1e-8` rel / `1e-9 J`.
- **Absence de plasticité** : le critère vérifie le maintien de l'acier sous
  le seuil (`5,994e-5` maximal, très en dessous de `f_y/E_s = 2,381e-3`) et
  l'absence de plasticité exercée ; pour le béton, `damage = kappa = 0` découle
  de la loi `elastic` par construction, et non d'un endommagement mesuré. Le
  tableau corrigé de [`README.md`](README.md) distingue bien la valeur
  nominale/rectangle et le maximum trapèze.

## Identité de Galerkin et écarts

Pour chaque paire emboîtée, `Q = 2(E_coarse - E_fine)` est comparé à
l'intégrale indépendante `I = I_c + I_s` sur la partition commune. L'écart
signé `difference = Q - I` est comparé à la tolérance
`max(1e-9 J, 1e-6 * max(|Q|, |I|))`.

| Paire | `Q` (J) | `I` (J) | Écart `Q - I` (J) | Tolérance (J) | Écart absolu / tolérance |
| --- | ---: | ---: | ---: | ---: | ---: |
| `trapezoid\|L0-L1` | 4,357201390159e-4 | 4,357201390161e-4 | -1,549867005568e-16 | 1e-9 | 1,550e-7 |
| `trapezoid\|L1-L2` | 1,314811043429e-4 | 1,314811043428e-4 | 1,241682538039e-16 | 1e-9 | 1,242e-7 |
| `trapezoid\|L0-L2` | 5,672012433589e-4 | 5,672012433589e-4 | -3,068292148134e-17 | 1e-9 | 3,068e-8 |
| `rectangle\|L0-L1` | 0,0 | 7,389581305316e-31 | -7,389581305316e-31 | 1e-9 | 7,390e-22 |
| `rectangle\|L1-L2` | -3,108624468950e-15 | 4,426477379388e-30 | -3,108624468950e-15 | 1e-9 | 3,109e-6 |
| `rectangle\|L0-L2` | -3,108624468950e-15 | 4,383492102678e-30 | -3,108624468950e-15 | 1e-9 | 3,109e-6 |

Le ratio maximal de l'étude est `3,1086e-6` (rectangle `L1-L2` et `L0-L2`),
et le ratio maximal des cas est `0,0251749` (fraction de déformation acier
sous le seuil plastique). Ces constats vérifient la cohérence numérique
spatiale sur ces maillages ; ils **ne démontrent ni ordre de convergence ni
validation expérimentale**.

## Reproduction et liens

- Preuve compacte : [`PROOF.json`](PROOF.json)
- Générateur/validateur : [`proof.py`](proof.py)
- Tests positifs et mutations : [`test_proof.py`](test_proof.py)
- Notice historique du pilote : [`README.md`](README.md)

```sh
: "${RAPPORT_PRIVE_COMPLET:?chemin du rapport privé complet hors dépôt requis}"
python3 reinforced/validation/tie2d_nonaffine/proof.py \
  --report "$RAPPORT_PRIVE_COMPLET" \
  --out reinforced/validation/tie2d_nonaffine/PROOF.json \
  --report-sha256 9814effa4c181f0ed48567c4229bf06b679b59f23d9a333ba286dcb6f3b78356

python3 reinforced/validation/tie2d_nonaffine/proof.py \
  --report "$RAPPORT_PRIVE_COMPLET" \
  --verify-proof reinforced/validation/tie2d_nonaffine/PROOF.json \
  --report-sha256 9814effa4c181f0ed48567c4229bf06b679b59f23d9a333ba286dcb6f3b78356

TMPDIR=<répertoire-temporaire-privé-sous-worktree> \
python3 -m unittest discover -s reinforced/validation/tie2d_nonaffine -p test_proof.py -v
```

La commande `--verify-proof` exige le chemin générique du rapport privé complet
(`--report`) : sans ce rapport, les valeurs numériques de `PROOF.json` ne sont
pas revérifiées. Le contrôle par tests unitaires n'accède ni au rapport privé
ni au verrou partagé : il utilise un rapport synthétique construit par les
contrôles hors ligne existants et des mutations rejetées.
