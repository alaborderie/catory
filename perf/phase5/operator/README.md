# Phase 5 — opérateur Kx sans matrice sur le maillage structuré de flexion

Prototype **isolé** Blood (aucun fichier solveur, `fem/`, `plane/` ni racine
modifié) d'un opérateur `K x` sans stockage de matrice ni de maillage, sur le
même maillage structuré T3 et les mêmes conditions limites que le profil de
flexion `ny=128` (`70f71081`, résolution 96,59 % du temps).
Il inclut un opérateur CSR séquentiel de référence assemblé à partir des mêmes
éléments T3, pour profilage et comparaison. Aucun 10M n'est généré ni résolu.

## Fichiers

- `src/main.blood` : programme Blood autonome (référence CSR + prototype sans
  matrice), sans import des paquets solveur.
- `src/package.blood`, `workspace.blood`, `Makefile` : construction isolée.
- `bench_operator.py` : harnais de mesure `ny=128`, 3 tours, préflight mémoire
  strict et verrou `flock` partagés, sorties nettoyées et empreintes.
- `test_operator.py` : tests reproductibles contre un assemblage T3 indépendant
  en coordonnées physiques, rejets d'entrées, plafonds, sorties/checksums non
  finis, déterminisme et projection.
- `results/ny128.json` : rapport mesuré nettoyé sur le binaire corrigé.

## Cas, interface et sémantique

Maillage rectangle `[0,2] × [-0,5,0,5]` m, `nx=2 ny`, `ny` pair ≥ 2, chaque
cellule coupée en deux T3 le long de la diagonale SW-NE. `E=210e9 Pa`, `ν=0,3`,
`épaisseur=0,01 m`. Trois DDL imposés nuls : `ux, uy` au nœud gauche milieu
`(0,0)` et `ux` au nœud gauche haut `(0,0,5)`. DDL `2*node+axis` en ordre
ligne par ligne. L'opérateur applique le `K` T3 complet puis met à zéro les
lignes des DDL imposés (`y = P_free K x`) ; les lignes libres couplent encore
les colonnes imposées si `x` y est non nul.

```text
p5operator <reference|prototype> NY APPS VECTOR_FILE
```

- `VECTOR_FILE` : un flottant fini par ligne, exactement
  `2*(2*ny+1)*(ny+1)` valeurs. Lecture **bornée** d'un fichier régulier :
  au plus `64 * dofs + 64` octets (≈ 4,24 Mio au plafond `ny=128`), refus
  avant allocation si le fichier dépasse cette limite ou n'est pas un fichier
  régulier.
- Plafonds explicites du petit cas, vérifiés avant tout calcul d'indices,
  d'allocation ou boucle : `ny` pair dans `[2, 128]`, `dofs <= 70 000`,
  `APPS` dans `[1, 1 000 000]`. `ny=2147483648` ou `4294967296`, `APPS` géant
  ou `ny>128` sont donc refusés proprement (code `2`, stdout vide, sans
  dépassement d'entier ni backtrace).
- Sortie standard : une valeur par ligne, résultat d'**une** application
  `K x` (les `APPS` applications répètent le même `K x` et la sortie reste
  identique ; le contrôle interne imprime `checksum = APPS*(y[0]+y[-1])`).
- Refus des résultats non finis : avant toute écriture, le programme vérifie
  que **tous** les `y[i]` et le `checksum` sont finis. Un débordement de
  sortie ou de checksum (par exemple `ny=2` avec 30 valeurs `1e308`, ou un
  checksum qui déborde après `APPS` répétitions) renvoie code `2`, stdout
  vide, un diagnostic stderr court, sans backtrace.
- Erreur standard : une ligne `timing mode=... ny=... ... apply_ns=...`.
- Codes : `0` succès ; `2` entrée ou cas refusé (mode, `ny` hors plafond,
  `APPS` hors plafond, fichier illisible/trop grand, mauvaise longueur,
  NaN/inf, sortie ou checksum non fini) avec stdout vide ; `1` erreur
  d'écriture. Les rejets et sorties sont bornés côté harnais.

Référence `reference` : assemblage CSR séquentiel du `K` T3 complet (motif
structuré trié avec autocolonne, entrées de bord réduites), multiplication
séquentielle ligne par ligne, lignes imposées remises à zéro. Elle utilise la
même matrice élémentaire T3 normalisée que `plane/src/element.blood`, multipliée
par `E * épaisseur`, mais tout le code est recopié localement.

Prototype `prototype` : boucle sur les cellules et deux triangles, indices de
nœuds calculés à la volée, deux matrices locales 6×6 constantes, accumulation
dans `out` sans jamais stocker maillage, connectivité, voisinage ni matrice
globale. Mémoire de travail stricte `O(dofs)` : vecteurs `x` et `out`
(16 octets/DDL), matrices locales `O(1)`. Les lignes imposées sont remises à
zéro après accumulation, comme pour la référence. Les triangles sont
indépendants par cellule : base possible de parallélisme CPU/GPU/distribué,
non implémenté ici.

### `P K x` et directions nulles aux appuis pour un futur PCG

Les deux modes calculent `y = P K x`, où `K` est la matrice T3 complète et
`P` projette sur les lignes libres : `(P v)[d] = 0` si `d` est un DDL imposé,
sinon `(P v)[d] = v[d]`. Les colonnes imposées de `K` ne sont **pas**
éliminées. Pour un vecteur `x` quelconque, les lignes libres de `y` valent
donc `K_ff x_f + K_fs x_s` : un `x` non nul aux appuis pollue les lignes
libres via `K_fs x_s`.

Pour un futur PCG sur le système réduit aux DDL libres, il faut travailler
avec des **directions nulles aux appuis** (`x_s = 0`) : le résidu initial, les
directions de recherche et les itérés doivent rester à zéro sur les trois DDL
imposés. Sur ce sous-espace seulement, `P K x` coïncide avec `K_ff x_f` et
l'opérateur restreint est symétrique défini positif. `P` est bien la projection
orthogonale sur les vecteurs nuls aux DDL imposés (masque diagonal 0/1,
symétrique et idempotent), mais `P K` n'est pas symétrique en général sur
l'espace complet : son adjoint est `K P`, et les blocs libre/appui diffèrent
dès que `K_fs` est non nul, indépendamment de `x` (même pour `x_s = 0`, la
matrice de `P K` reste non symétrique sur l'espace complet ; seule sa
restriction au sous-espace `x_s = 0` coïncide avec `K_ff`, symétrique). Le
calcul des produits scalaires et des mises à jour PCG se fait donc sur les
seuls DDL libres (ou avec des vecteurs explicitement remis à zéro aux appuis),
sans jamais réinjecter de composante d'appui dans une direction. Le prototype
calcule `K x` (accumulation puis annulation des lignes d'appuis) et expose
uniquement le produit projeté `P K x`. Il ne fournit ni PCG ni résolution.

## Commandes de reproduction

Depuis une copie isolée des sources AT2 `93e6d91d` (sans dépendance
`solid`, sources SHA-256 `6a928591…`), construire et vérifier proprement sous un seul `flock /tmp/catory-heavy.lock` avec le préflight
mémoire strict sous ce même verrou. Les tests ne sont pas enveloppés dans un
`flock` externe : l'intégration lourde de `test_operator.py` lance
`bench_operator.py`, qui prend lui-même le verrou et refait le préflight sous
ce verrou (évite un double verrou).

```sh
flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path.insert(0, \"perf/phase5\"); import bench; bench.preflight_memory(128)"
make -C perf/phase5/operator clean
make -C perf/phase5/operator operator
make -C perf/phase5/operator check'
python3 -m unittest discover -s perf/phase5/operator -v
python3 -I perf/phase5/operator/bench_operator.py --ny 128 --apps 1000 --repeat 3 \
  --out perf/phase5/operator/results/ny128-replay.json
```

`--out` refuse d'écraser un rapport existant : le rapport historique
`results/ny128.json` n'est pas réécrit, choisir un nouveau nom pour rejouer.
Le harnais refait le préflight mémoire strict (`perf/phase5/bench.py` : hôte
`MemAvailable` + **tous** les ancêtres cgroup v2 `memory.high`/`memory.max`
moins `memory.current`, swap jamais crédité) sous le verrou exclusif avant
chacune des 6 exécutions. Il plafonne ce jalon à `ny ≤ 128` et
`≤ 70 000 DDL` ; aucun 10M n'est lancé.

## Provenance des sources et JSON historique

- Le harnais interroge la provenance des sources solveur via les fonctions
  partagées de `perf/phase5/bench.py` (`inspect_solver_provenance` et
  `validate_solver_provenance`) : quatre campagnes mesurées et les identités de
  build non mesurées `d1ddcd1`, `a49697d` et `e4a4f23` sont admises, avec
  identité explicite par version et SHA-256 exact des sources — `70f71081` :
  `7192d8b46245eaf1472a5477cfcc1f22353d6d2a8c4e37845175048fea7e2c13`,
  `ba421d34` :
  `12a6dd34fcb960c752f5c2b56359730d6dda3d1d5d653b7c2080aca1715cda37`,
  `e3d01d94` (J2) :
  `4be46a69a5c1fa5d48a83738dfd3055f5ffa4d20c1dbdbc45fe71037d031438b`,
  `93e6d91d` (AT2) :
  `6a928591e4fa469209f0ded2e06b384cb69c433f66aa6664c26ffc893360219d`,
  `d1ddcd1` :
  `ab2ec60244302c06353e25184ae516d755e11adc49db9253b09a182367fcdb03` et
  `a49697d` (commit de référence `a49697deb637258165f5a8c2554601e8947e67a3`,
  sources identiques à l'archive `6f2f987`, binaire partagé `505ba9a6…`
  construit depuis `6f2f987`, sans reconstruction de `a49697d`) :
  `c4380be4a5dc42bba34312e5e03b50e3b4e65d96869681d05cb44966a7962777`, et
  `e4a4f23` (commit candidat J2 `e4a4f238d60eb2b389f7d87d48e3ba923880d3e6`,
  sources identiques à `dbc909f`, binaire `f0968d1c…` reconstruit sur
  `dbc909f`, identité de build non mesurée sans campagne phase5 ni résultat
  attribué ; la campagne J2 historique `e3d01d94` reste inchangée) :
  `55fed97d6ec05722ccea1dca3efb6b1a609ff8ce3568ab1cdf427db5b2fca1c1`.
  Le contrôle Git n'est fait que quand le dépôt propre est disponible. Une copie
  sans `.git`, un dépôt Git sans l'objet privé de la campagne ou une copie non
  suivie dans un dépôt parent sont acceptés par empreinte
  (`hash_only_no_git` ou `hash_only_commit_unavailable`), sur les sept versions ;
  toute source mutée, divergence ou campagne incohérente est refusée avant toute
  exécution. Le prototype opérateur reste autonome : il ne reconstruit ni
  n'utilise le binaire `plane`, et n'a aucune dépendance aux sources `solid`.
- Le JSON historique `results/ny128.json` est **inchangé** (SHA-256
  `0e367a1c20350aa4f709a2f2bc609941270ab7140d8b89cd12d2b6427cf56b33`) et garde
  l'empreinte de l'ancien harnais `34be56ad66a2ca3f217f46855357739e6debcf04a413b08cc3dc811fe499a1bb`,
  du binaire `6432f9fe...` et de la source Blood `6512d87c...` ; il ne contient
  pas les champs de provenance ajoutés depuis. Sa vérification d'intégrité
  (`bench_operator.verify_archived_report`) porte sur le fichier archivé et son
  schéma, sans lire les sources ni le harnais courants ; le garde de
  compatibilité des sources courantes reste séparé et s'applique seulement à
  une nouvelle mesure.

## Vérification indépendante sur petits maillages

`test_operator.py` construit `K` en coordonnées physiques par `Bᵀ D B` en
Python (dictionnaires, formules et ordre indépendants du Blood), applique les
mêmes appuis et compare `reference` et `prototype` pour `ny = 2, 4, 8, 16`,
sur 4 vecteurs non triviaux par maillage (LCG déterministe, valeurs sur tous
les bords et appuis, unité sur un appui, coins). **16 cas**, seuil `1e-12` :

- lignes imposées : exactement `0.0` pour les deux opérateurs ;
- pire erreur relative L2 au T3 indépendant : **3,655e-16** ;
- pire écart max / max|y| : **5,966e-16** ;
- référence vs prototype : pire L2 relative 2,586e-16, pire max 4,730e-16 ;
- 3 applications donnent les mêmes octets de sortie que 1 application ;
- rejets testés dans les **deux modes** : mode, `ny=3`, `ny=0`, `ny=130`,
  `ny=2147483648`, `ny=4294967296`, `APPS=0`, `APPS=1000001`,
  `APPS=18446744073709551615`, fichier absent, fichier régulier au-delà de la
  borne de lecture, vecteur court, NaN, `ny=2` avec 30 × `1e308` (sortie non
  finie) et vecteur fini à sortie finie dont le checksum déborde après
  répétitions → code 2, stdout vide, diagnostic stderr court sans
  `blood trap` ni backtrace ;
- sortie et checksum finis vérifiés avant écriture ; 13 tests Python OK
  (dont provenance sept versions hors Git et rejets de mutations).

La commande unittest imprime le détail des 16 cas (erreurs L2 et max de chaque
opérateur).

## Mesure `ny=128`, 1 fil, 3 tours

- Maillage : 33 153 nœuds, 65 536 T3, 66 306 DDL (66 303 libres), 3 appuis,
  référence CSR **922 116 nnz**.
- 1 000 applications `Kx` documentées par exécution et par mode. À chaque tour,
  ordre **référence puis prototype**. Processus séparés
  `/usr/bin/time -f "%e %U %S %M"`, environnement nettoyé de `CATORY_*`/
  `BLOOD_*` puis `BLOOD_THREADS=1`, `CATORY_THREADS=1`. Sorties brutes dans un
  dossier temporaire supprimé ; lectures stderr/time bornées (64 Kio / 4 Kio).
  Aucune extrapolation à un autre maillage, une autre charge ou un autre
  processus d'optimisation n'est faite ici.
- Vecteur d'entrée commun : LCG 64 bits, graine `0x6A09E667F3BCC909`,
  SHA-256 `597ee404e93ffa494b2b2eb97ee0430e6a01d78ae3e5652b485c885878fc64b8`.
- Base Git `HEAD` à la mesure `c44f2fb` ; SHA des sources opérateur corrigées
  réellement compilées : `6512d87c7ce578c080c5d188fdcae258192077d9ba04c6624203214d1b36f3d9`.
  Sources solveur inchangées :
  SHA-256 `7192d8b46245eaf1472a5477cfcc1f22353d6d2a8c4e37845175048fea7e2c13`
  (`solver_sources_match_pinned_base=true`). Blood
  `0.0.22 (#22a8a91f, store vintage #97d9c993)`, clang 23.1.7, Python 3.15.3,
  Linux 7.0.0-48 x86_64, Ryzen 7 3700X (8 cœurs, 16 fils), machine partagée
  très chargée (charge 1 min 15,8 avant, 21,3 après). Binaire opérateur SHA-256
  `6432f9fedc902c20affa2f5d6ba2e1e096256314cee48463d504fe2c8a85c4de`,
  harnais `34be56ad66a2ca3f217f46855357739e6debcf04a413b08cc3dc811fe499a1bb`,
  rapport JSON `0e367a1c20350aa4f709a2f2bc609941270ab7140d8b89cd12d2b6427cf56b33`.
- Préflight : exigence 2 452 627 456 octets ; disponible effectif minimal
  17 047 191 552 octets (limite `memory.high` d'ancêtre niveau 2), 6
  re-vérifications sous verrou, swap exclu.

Médianes (min–max sur 3 tours) :

| opérateur | assemblage s | applications 1000 s | µs/application | mural s | CPU s | RSS pic Mio |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| référence CSR | 0,0176 | 1,1780 | 1 178,0 | 1,200 [1,060, 1,230] | 1,19 | 19,7 (19,7–19,8) |
| prototype sans matrice | ~0 | 1,6756 | 1 675,6 | 1,690 [1,310, 1,700] | 1,63 | 6,9 (6,8–7,0) |

Empreintes de sortie (identiques sur les 3 tours de chaque mode et identiques
aux empreintes du binaire précédent) :
référence `cd045f21dabbc944d6db489c1ac1adff7f3b3c0e1c8535c0286e79165afdbd4c`,
prototype `76bd857f41cf031a09d3748ed3174370d54ddcff5e4b5f8a548f0edd64050c27`.
Écart prototype/référence à `ny=128` : L2 relatif **1,769e-16**, max absolu
5,722e-6 N (max / max|y| **4,286e-16**).

Lecture : sur ce binaire corrigé et cette campagne chargée, le prototype est
**1,42× plus lent par application** que le CSR en rapport de médianes, avec un
RSS mesuré **2,86× plus faible** (différence ~12,8 Mio, cohérente avec les
tableaux CSR `start/col/val` ≈ 14,6 Mio). Les temps absolus de cette campagne
ne se comparent pas directement à ceux d'une campagne antérieure sur machine
partagée à charge différente ; la justesse (écart et empreintes de sortie) est
identique. Le prototype ne stocke ni maillage ni matrice.

## Budget mémoire projeté (sans exécution 10M)

Pour `ny=128`, les tableaux seuls valent : CSR `start/col/val` ≈ 14,58 Mio ;
deux vecteurs du prototype ≈ 1,01 Mio. Projection de tableaux pour le premier
`ny` pair atteignant 10M DDL (`ny=1582`) :

| grandeur | valeur |
| --- | ---: |
| nœuds / T3 / DDL / libres | 5 010 195 / 10 010 896 / 10 020 390 / 10 020 387 |
| nnz CSR structuré | 140 209 500 |
| tableaux CSR (`start` u64, `col` u64, `val` f64) | 2 323 515 128 o ≈ 2 215,9 Mio |
| prototype, 2 vecteurs `x`, `out` | 160 326 240 o ≈ 152,9 Mio |
| PCG à 5 vecteurs sans diagonale stockée | 400 815 600 o ≈ 382,2 Mio |

Soit ≈ 14,5× moins de tableaux pour l'opérateur sans matrice que pour le CSR
sur ce maillage. Projection arithmétique seulement ; le plafond actuel du
parseur `plane` (1 000 000 nœuds) refuserait ce maillage (`5 010 195` nœuds)
et aucun 10M n'est généré, stocké ni résolu. Les temporaires texte d'entrée et
de sortie du binaire de démonstration sont exclus de ce budget de tableaux.

## Limites

- Un seul maillage mesuré (`ny=128`), 3 tours, machine partagée, sans
  randomisation ni liaison CPU : pas de conclusion de vitesse générale.
- Opérateurs séquentiels à 1 fil Blood ; aucun GPU, aucun distribué, aucune
  parallélisation CPU implémentée dans ce lot.
- Matériau homogène, maillage structuré `nx=2 ny`, appuis et constantes
  matérielles fixés au cas de flexion ; aucune interface pour d'autres
  géométries ou conditions.
- Prototype = application `Kx` seule (lignes imposées mises à zéro), pas de
  PCG, pas de second membre, pas de résolution, pas de contrôle de résidu ni de
  conditionnement. La référence ne fait pas de factorisation.
- Le CLI lit tout le vecteur texte en mémoire et tamponne toute la sortie :
  toujours `O(dofs)` mais avec un fort facteur constant, inadapté tel quel à
  10M ; un futur pilote PCG devra générer et échanger les vecteurs sans texte.
- Aucun 10M, aucune grande taille, aucun changement des solveurs, du parseur,
  de la racine ni de l'article.
