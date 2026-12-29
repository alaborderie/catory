# Phase 5 — prototype PCG Blood sans matrice sur la flexion plane T3

Lot **isolé** dans `perf/phase5/pcg/` uniquement. Aucun fichier de `operator/`,
du harnais partagé, des solveurs, de la racine ni de l'article n'est modifié.
Le prototype résout le cas de flexion pure T3 de
`plane/validation/bending.py` (mêmes charges, appuis, matériau et géométrie)
avec un PCG/Jacobi Blood sans matrice ni maillage stocké, un témoin séquentiel
T3 (`witness`) et un opérateur par stencil catégorisé (`stencil`).

## Fichiers

- `src/main.blood` : programme Blood autonome, opérateur T3 témoin et stencil,
  PCG/Jacobi, recalcul strict du résidu vrai, reprise et refus sur budget
  d'itérations épuisé, sortie nodale compacte.
- `src/package.blood`, `workspace.blood`, `Makefile` : construction isolée.
- `bench_pcg.py` : mesure `ny<=128`, 3 tours, ordre alterné `plane`/prototype,
  une résolution par processus, préflight mémoire strict et verrou partagé,
  SHA exact des sources et du binaire `plane` pour chacune des sept versions
  validées (quatre campagnes mesurées et les identités de build non mesurées
  `d1ddcd1`, `a49697d` et `e4a4f23`), comparaisons nodales, oracle physique et
  projection 10M.
- `test_pcg.py` : comparaison à `plane` 1 fil et au T3 indépendant, oracle
  `bending.evaluate`, régression de déterminisme, rejets, non-convergence
  (`ny=16`, 350 itérations), empreintes exactes sept versions, mutations et
  rapports archivés.
- `results/` : deux rapports historiques inchangés, les rapports
  `ny128-newton.json` et `ny128-e3d01d94.json` conservés et le nouveau rapport
  `ny128-93e6d91d.json`.

## Interface et méthode

```text
p5pcg <witness|stencil> NY MAX_ITERATIONS
```

- `NY` pair dans `[2, 128]`, `dofs <= 70 000`, `MAX_ITERATIONS` dans
  `[1, 1 000 000]` ; toute entrée invalide ou géante est refusée code `2`,
  stdout vide, diagnostic court sans piège Blood.
- Grille rectangulaire `[0,2] × [-0,5,0,5]`, `nx=2*ny`, deux T3 par cellule
  le long de la diagonale SW-NE ; `E=210e9 Pa`, `ν=0,3`, épaisseur `0,01 m`.
  Trois DDL imposés nuls : `ux, uy` au nœud gauche milieu `(0,0)` et `ux` au
  nœud gauche haut `(0,0,5)`. Charges nodales cohérentes identiques à
  `bending.loads` sur les bords `x=0` et `x=2`.
- Vecteurs PCG de longueur `dofs` : `x`, `r`, `p`, `Kp` et diagonale inverse
  de Jacobi (`5 × 8` octets/DDL). Aucun maillage, aucune connectivité, aucune
  CSR, aucun facteur n'est stocké. Les directions, le résidu et la solution
  restent exactement nuls aux trois appuis ; `Kx` est masqué aux lignes
  imposées dans le PCG.
- `witness` : deux matrices locales T3 6×6 constantes, boucle par cellule et
  accumulation élément par élément (témoin séquentiel).
- `stencil` : nœuds intérieurs par 7 blocs nodaux 2×2 uniformes ; nœuds de
  frontière (bords et coins) par leurs triangles adjacents ; chaque ligne est
  écrite une seule fois. Même matrice T3 que le témoin.
- PCG/Jacobi aligné sur le PCG de `plane` : cible récursive `5e-11` relative
  à `||f_libre||` ; après chaque passe, le résidu vrai `||f - K u||_libre /
  ||f_libre||` est recalculé strictement depuis `K u`, sans faire confiance au
  résidu récursif. Si ce résidu vrai dépasse `1e-10`, une reprise repart du
  résidu vrai recalculé et de l'itéré courant, jusqu'au budget d'itérations.
  Un résidu vrai `<= 1e-10` est accepté ; si le budget d'itérations est épuisé
  sans convergence, le solveur refuse code `1` (`NotConverged`), même si le
  résidu vrai serait inférieur à l'ancien seuil `1e-8`. Rupture ou courbure
  non positive : refus code `1`.
  `plane` peut accepter un résidu vrai jusqu'à `1e-8` après quatre passes
  (la première comprise, donc trois reprises) ; le prototype est plus strict
  (cible `5e-11`, acceptation `<= 1e-10`, reprise au-delà). La cible et les
  résidus vrais observés restent comparables
  (`5e-11`, puis `5,777e-11` pour `plane` contre `5,763e-11` pour le prototype
  dans la campagne `ny128-newton.json`).
- Chronométrage : `solve_ns` contient la boucle PCG **et** le recalcul strict
  du résidu vrai avec ses reprises éventuelles ; `residual_ns` couvre
  uniquement la formation des réactions `K u - f` et les contrôles finaux des
  sorties ; `write_ns` couvre la mise en texte et l'écriture. Les phases sont
  en ns sur stderr.
- Sortie standard compacte : un en-tête `# p5pcg ...` avec itérations, résidu
  récursif rapporté et résidu vrai, puis une ligne par nœud
  `node id ux_m uy_m rx_N ry_N` (réactions `K u - f`). Le détail complet reste
  borné et supprimé par le harnais.

## Commandes de reproduction

Depuis une copie neuve des sources AT2 `93e6d91d` (sans `.git` ni `.blood`,
sources SHA-256 `6a928591…`), construire proprement `plane` et `pcg` sous un seul
`flock /tmp/catory-heavy.lock` avec le préflight mémoire strict sous ce même
verrou. `make clean` ne supprime que `build/` et laisse `plane/src/.blood` (et
`perf/phase5/pcg/src/.blood`) : utiliser une copie neuve sans `.blood` ou une
base vide dédiée par `--db` sans effacer les bases utilisateur ;
`BLOOD_OBJ_CACHE=0` ne désactive que le cache d'objets. Les tests ne sont pas
enveloppés dans un `flock` externe : `test_pcg.py` prend lui-même le verrou
autour de chaque acquisition lourde et y refait le préflight strict, ce qui
évite un double verrou. De même, `bench_pcg.py` prend le verrou et refait le
préflight sous ce verrou pour chaque résolution ; ne pas l'envelopper non plus
dans un `flock`.

```sh
flock /tmp/catory-heavy.lock bash -c 'set -e
python3 -I -c "import sys; sys.path.insert(0, \"perf/phase5\"); import bench; bench.preflight_memory(128)"
make -C plane plane
make -C perf/phase5/pcg pcg
make -C perf/phase5/pcg check'
sha256sum plane/build/plane perf/phase5/pcg/build/pcg
python3 -m unittest discover -s perf/phase5/pcg -v
python3 -I perf/phase5/pcg/bench_pcg.py --ny 128 --repeat 3 \
  --plane-commit 93e6d91d1861d458784fe59c2d0f0094d343326d \
  --plane-source-dir . --plane-binary plane/build/plane \
  --out perf/phase5/pcg/results/replay-93e6d91d.json
```

`--out` refuse d'écraser un rapport existant. Les sorties brutes et le modèle
texte temporaire sont supprimés ; seul le JSON nettoyé est conservé.

## Limites

- `ny<=128` et `<=70 000` DDL seulement dans ce jalon ; aucun 10M n'est généré,
  stocké ni résolu. Le plafond du parseur `plane` et le préflight conservateur
  restent inchangés.
- Une seule résolution séquentielle à 1 fil Blood ; pas de parallélisme CPU,
  GPU ni distribué dans ce lot, pas d'interface pour un autre maillage ou
  d'autres conditions.
- La sortie texte reste `O(dofs)` mais avec un facteur constant inadapté tel
  quel à 10M ; un futur pilote devra échanger des vecteurs sans texte.
- Les mesures sont indicatives sur machine partagée, 3 tours, sans liaison CPU.

## Provenance et campagne

Le harnais réutilise le contrôle multi-campagnes validé de `perf/phase5/bench.py`
(`SOLVER_VERSIONS`, `inspect_solver_provenance`, `validate_solver_provenance`)
et exige, pour chaque version, l'empreinte **exacte** du binaire `plane` en
plus du commit exact et du SHA-256 exact des 38 sources solveur. Quatre
campagnes sont mesurées et `d1ddcd1`, `a49697d` et `e4a4f23` sont des
identités de build non mesurées :

| version | commit `plane` | sources solveur SHA-256 | binaire `plane` SHA-256 exact |
| --- | --- | --- | --- |
| `70f71081` | `70f71081ead7d1f41baf301ea0a03adeca582290` | `7192d8b46245eaf1472a5477cfcc1f22353d6d2a8c4e37845175048fea7e2c13` | `4384e3fd6d284709acc95258c0b073b1a10bc3528ffac291b27b2269ddbb8fb0` |
| `ba421d34` | `ba421d3436cfcd2541d3f28d42e6e649d7deff66` | `12a6dd34fcb960c752f5c2b56359730d6dda3d1d5d653b7c2080aca1715cda37` | `fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b` |
| `e3d01d94` (J2) | `e3d01d94ca76d236807e5902ee0047744b5d65b2` | `4be46a69a5c1fa5d48a83738dfd3055f5ffa4d20c1dbdbc45fe71037d031438b` | `8335398af79ecc7a434833748e65ac0550a0319722804a185e140aee935ee9f1` |
| `93e6d91d` (AT2) | `93e6d91d1861d458784fe59c2d0f0094d343326d` | `6a928591e4fa469209f0ded2e06b384cb69c433f66aa6664c26ffc893360219d` | `084ca858945cbfdeb05de4210d0d0d96253a562ad03d18bf8d6b390a5a98491b` |
| `d1ddcd1` (build non mesuré) | `d1ddcd19d431455f8caa1526ac52d460100a4cf1` | `ab2ec60244302c06353e25184ae516d755e11adc49db9253b09a182367fcdb03` | `3adcf1221ebda0c89158cede1a4fadbd8f7d624cc4492b18645e98e151bbb6ab` |
| `a49697d` (build non mesuré) | `a49697deb637258165f5a8c2554601e8947e67a3` | `c4380be4a5dc42bba34312e5e03b50e3b4e65d96869681d05cb44966a7962777` | `505ba9a60bdb5f93c0364e49aeea02daaa0716454e07e3d4bd43d19d5ce54d38` |
| `e4a4f23` (build non mesuré) | `e4a4f238d60eb2b389f7d87d48e3ba923880d3e6` | `55fed97d6ec05722ccea1dca3efb6b1a609ff8ce3568ab1cdf427db5b2fca1c1` | `f0968d1c8798feaa856fb689312872bebf1bebb52574814e7d31b1ca32ce3549` |

`a49697d` épingle le commit de référence ; ses 38 sources sont identiques à
celles de l'archive `6f2f987534bc6888f2ee455d15fd4aa42b9c42b7`. Le binaire
partagé `505ba9a6…` provient de la validation isolée de l'archive `6f2f987`
(archive SHA-256 `8a623f9f…`, arbre `71a1bf7c…`, Blood `0.0.22 --opt 2`,
preuves vérifiées, 88 tests Blood et 176 tests Python, `plane/validation` non
exécutée), pas d'une reconstruction de `a49697d` ; aucune reconstruction propre
de `a49697d` n'est affirmée.
`e4a4f23` épingle le commit candidat J2 ; ses 38 sources solveur sont
identiques à celles de `dbc909f718a11e655a678d98a697124d9ef4499f`, où le
binaire `plane` `f0968d1c…` a été reconstruit proprement. L'identité de build
`e4a4f23` n'a aucune campagne phase5 ni rapport phase5 associé, et la campagne
J2 historique `e3d01d94` (`4be46a69…` / `8335398a…`) n'est ni réattribuée ni
modifiée.

Toute inversion de version, tout préfixe tronqué, toute mutation du binaire ou
d'une source, et tout mélange campagne/sources/binaire sont refusés avant
lancement. Les tests couvrent les sept versions, les mutations d'un caractère
hexadécimal, le préfixe seul, l'inversion croisée des binaires, un binaire
muté et un arbre source muté. Le prototype `pcg` est autonome (source Blood
`5054d809…`, binaire reconstruit `4ee967a4…`) ; il ne dépend d'aucune source
`solid`.

### Rejeu sans Git ni `git archive`

Le rejeu ne dépend pas de l'historique Git privé et n'appelle pas `git archive` :
le harnais calcule les SHA-256 des fichiers et accepte `hash_only_no_git` (ou
`hash_only_commit_unavailable`) dès que les 38 sources et le binaire `plane`
correspondent exactement à la campagne. La copie isolée AT2 `93e6d91d`, même
sans `.git`, porte les sources `6a928591…` ; la commande ci-dessus pointe
`--plane-source-dir .` et `--plane-binary plane/build/plane`, et
`sha256sum plane/build/plane` doit donner
`084ca858945cbfdeb05de4210d0d0d96253a562ad03d18bf8d6b390a5a98491b`.
L'archive publique antérieure `ba421d34` portait `12a6dd34…` et
`fcf858a4…` ; la copie J2 `e3d01d94` portait `4be46a69…` et `8335398a…` ;
elles ne doivent pas être confondues avec l'arbre AT2.

Les campagnes historiques `70f71081` (`7192d8b4…` / `4384e3fd…`),
`ba421d34` (`12a6dd34…` / `fcf858a4…`) et `e3d01d94` (`4be46a69…` /
`8335398a…`) exigent leurs arbres anciens ; elles ne
sont pas rejouables depuis la copie AT2 (`6a928591…` / `084ca858…`). L'identité
de build non mesurée `d1ddcd1` (`ab2ec602…` / `3adcf122…`) admet exactement
l'archive de ce commit, sans rapport de campagne. L'identité `a49697d`
(`c4380be4…` / `505ba9a6…`) admet les sources du commit de référence,
identiques à l'archive `6f2f987` d'où provient le binaire partagé vérifié, sans
affirmer de reconstruction propre de `a49697d`. L'identité de build non mesurée
`e4a4f23` (`55fed97d…` / `f0968d1c…`) admet les sources du candidat J2,
identiques à `dbc909f`, avec le binaire reconstruit sur `dbc909f`, sans
campagne phase5 exécutée ni résultat attribué ; `e3d01d94` reste la campagne J2
historique. Sur un
autre arbre extrait sans `.git`, adapter `--plane-source-dir` et
`--plane-binary` vers cet arbre et son binaire reconstruit proprement ; pour
`70f71081`, `ba421d34` ou `e3d01d94`, utiliser leur `--plane-commit` exact et un nouveau nom
de sortie. Le harnais refuse tout `--out` déjà présent, donc aucun des rapports
conservés (`ny128.json`, `ny128-ba421d3.json`, `ny128-newton.json`,
`ny128-e3d01d94.json`, `ny128-93e6d91d.json`) n'est écrasé ; le nom
`replay-93e6d91d.json` n'existe pas dans `results/`.

### Traçabilité des deux anciens JSON conservés

Les deux rapports historiques sont conservés octet pour octet et vérifiables
par `bench_pcg.verify_archived_report` (testé sur les deux fichiers et sur une
copie altérée refusée) :

- `results/ny128.json` (campagne `70f71081`) : SHA-256
  `d727056a270824e42f5ee0dba4ec6785c42975a996f3558892a99910b010bd7b`,
  harnais enregistré `77ed7efe1af923f9b173f775095c4f03b7baa2423c384b1fc08bc0425d3ad1a5`,
  binaire prototype `cd019ca8175c42dd37415aa5da701850659097a5390af78d2499936e692a3707`,
  source Blood `573233bef29e86dd823b0577bf5bf44d0df467b52f3eb1b8d785e90bc1fa9f81`.
- `results/ny128-ba421d3.json` (campagne `ba421d34`) : SHA-256
  `7987fbcc56c775bb5e69189047da1ae6fced98b09d0133afd7b95c81ce1c7f5d`,
  harnais SHA-256 `981823c75ee08c2f62422db7cc1fa09dc43325134c70d9681954e7cd516c6b7a`.
  Ces deux JSON portent l'ancien schéma `catory-phase5-pcg-v1`, l'ancienne
  cible `PCG_TARGET=1e-10` et l'ancien accept `PCG_ACCEPT=1e-8` ; ils ne sont
  pas réécrits.

## Résultat historique conservé — `plane` 70f71081 (`results/ny128.json`)

Campagne 3 tours, 1 fil, ordre `plane` puis prototype `stencil`, `ny=128`
(33 153 nœuds, 65 536 T3, 66 306 DDL, 66 303 libres, 3 appuis).
Préflight : exigence 2 452 627 456 octets, disponible minimal
15 510 274 048 octets sur 6 re-vérifications, swap exclu. Médianes (min–max sur
3 tours) :

| solveur | itérations | résolution s | total s | mural s [min, max] | RSS pic Mio | résidu vrai |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| plane 1 fil | 3 107 | 4,187 | 4,324 | 4,320 [4,160, 4,610] | 43,3 | 5,777e-11 |
| prototype | 3 078 | 2,165 | 2,176 | 2,170 [2,170, 2,210] | 4,4 | 1,042e-10 |

Écarts prototype/plane : déplacement L2 relatif 9,367e-10, max/échelle
7,505e-10 ; réaction max/traction 2,057e-10, RMS/traction 1,140e-12. Sorties
identiques sur les 3 tours (SHA `plane`
`7dc4d68993ba054f5c7af14da439a7e52b44b83a993e9b13579306865a6b82b8`, prototype
`224f389839d03b1f5af9f4c67f2bcee9fb49f637a32991b2298c3fe0363a8f07`). Oracle
physique : réactions aux appuis naturels nulles à l'échelle des résidus,
équilibre, contrainte/déplacement, énergie conforme (`0,9997895`) et erreurs
L² relatives déplacement `3,523e-4`, contrainte `1,490e-2` ; tous les contrôles
passent. Ce rapport historique reste inchangé.

## Campagne antérieure `ba421d3` (`results/ny128-ba421d3.json`)

Campagne 3 tours, 1 fil, ordre `plane` puis prototype `stencil`, même cas
`ny=128`. Binaire `plane` reconstruit proprement dans une copie isolée aux
sources `ba421d3` (SHA-256 `fcf858a4fd4cbca6009320152615a66fe08ce73663339a526253cdaf3ab81a4b`,
sources SHA-256 `12a6dd34fcb960c752f5c2b56359730d6dda3d1d5d653b7c2080aca1715cda37`),
prototype inchangé (`cd019ca8…`). Rapport `results/ny128-ba421d3.json`
(SHA-256 `7987fbcc56c775bb5e69189047da1ae6fced98b09d0133afd7b95c81ce1c7f5d`,
harnais SHA-256 `981823c75ee08c2f62422db7cc1fa09dc43325134c70d9681954e7cd516c6b7a`).
Préflight : exigence 2 452 627 456 octets, disponible minimal
16 711 237 632 octets sur 6 re-vérifications, swap exclu. Médianes
(min–max sur 3 tours) :

| solveur | itérations | résolution s | total s | mural s [min, max] | RSS pic Mio | résidu vrai |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| plane 1 fil (ba421d3) | 3 107 | 3,854 | 3,994 | 3,990 [3,900, 4,080] | 44,9 | 5,777e-11 |
| prototype | 3 078 | 2,157 | 2,168 | 2,160 [2,160, 2,170] | 4,4 | 1,042e-10 |

Phases médianes `plane` : parse 37,3 ms, assemblage 47,1 ms, appuis 7,4 ms,
résolution 3 853,6 ms, post-écriture 49,0 ms, total 3 994,0 ms. Phases médianes
prototype : préparation 0,0019 ms, assemblage 2,1 ms, résolution 2 156,7 ms
(qui inclut déjà le recalcul strict du résidu vrai), `residual_ns` 0,20 ms pour
les réactions et contrôles finaux, écriture 9,0 ms, total 2 168,0 ms. Écarts
prototype/`plane` ba421d3 : déplacement L2 relatif 9,367e-10, max/échelle
7,505e-10 ; réaction max/traction 2,057e-10, RMS/traction 1,140e-12. Sorties
identiques sur les 3 tours et identiques à celles de 70f71081 (`plane` SHA
`7dc4d689…`, prototype SHA `224f3898…`), oracle physique et contrôles passés.
Ces campagnes restent séparées.

## Campagne Newton conservée (`results/ny128-newton.json`)

Campagne distincte après alignement du prototype sur la cible récursive
`5e-11`, reprise si résidu vrai `> 1e-10` et refus si budget épuisé. Trois
tours, 1 fil, **ordre alterné** `plane`→prototype, prototype→`plane`,
`plane`→prototype, une résolution complète par processus, `ny=128`, campagne
`plane` `ba421d34` (binaire exact `fcf858a4…`, sources `12a6dd34…`, provenance
`hash_only_no_git` sans `.git`). Prototype corrigé :
binaire `4ee967a481a909629bb9b80734d735347e1256b1d56a3bbbf409e5c4668a73dd`,
source Blood `5054d80986b5169db1f624be91a33ad6db335c0515271885f336982dc29ec025`,
harnais `f940c54345a65a3da323f07c68fae1abd3ba98f9c72c4889be9bd347f65a0582`.
Rapport `results/ny128-newton.json` SHA-256
`28eb812a6f0f97eef953ad8027f58fec469722109638edc34d41326a1d8a427c`.
Préflight : exigence 2 452 627 456 octets, disponible minimal
17 610 407 936 octets sur 6 re-vérifications, swap exclu ; charge avant/après
`[1,8, 3,6, 3,8]` / `[2,3, 3,6, 3,7]`. Médianes (min–max sur 3 tours) :

| solveur | itérations | résolution `solve_ns` s | total s | mural s [min, max] | RSS pic Mio | résidu vrai |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| plane 1 fil (ba421d34) | 3 107 | 4,3158 | 4,4629 | 4,460 [4,040, 4,570] | 44,8 | 5,777e-11 |
| prototype corrigé | 3 107 | 2,2235 | 2,2347 | 2,230 [2,200, 2,230] | 4,3 | 5,763e-11 |

Comparaison principale `solve_ns` : médiane `plane` 4,3158 s contre prototype
2,2235 s, soit `plane/prototype = 1,941×` dans cette campagne alternée ; le
mural médian est 4,460 s contre 2,230 s (`2,000×`). Phases médianes `plane` :
parse 37,2 ms, assemblage 47,6 ms, appuis 7,3 ms, résolution 4 315,8 ms,
post-écriture 49,2 ms. Phases médianes prototype : `solve_ns` 2 223,5 ms
(inclut le recalcul strict du résidu vrai et les reprises), `residual_ns`
0,197 ms pour les réactions et contrôles finaux, écriture 8,84 ms, total
2 234,7 ms. Sorties identiques sur les 3 tours (`plane` SHA
`7dc4d68993ba054f5c7af14da439a7e52b44b83a993e9b13579306865a6b82b8`,
prototype SHA `71563c1ea390d435767be734401598bdd8be848e669beec2e63c1ff6e4685d03`).
Écarts prototype/`plane` : déplacement L2 relatif 9,367e-10, max/échelle
7,501e-10 ; réaction max/traction 2,053e-10, RMS/traction 1,147e-12 ; toutes
les évaluations physiques passent, résidu vrai prototype `5,763e-11` contre
`5,777e-11` pour `plane`. Les trois anciens JSON et leur traçabilité restent
intacts.

## Campagne J2 (`results/ny128-e3d01d94.json`)

Campagne distincte sur les sources J2 `e3d01d94` (sources `4be46a69…`, binaire
`plane` reconstruit proprement sans cache `8335398a…`, provenance
`hash_only_no_git`), trois tours, 1 fil, **ordre alterné**
`plane`→prototype, prototype→`plane`, `plane`→prototype, une résolution complète
par processus, `ny=128`. Prototype inchangé : source Blood `5054d809…`, binaire
reconstruit isolé `4ee967a4…`, harnais
`ea53cc5e91cc9fae8b34116fa9cfe9eeb7e7c9fcc845853168e5d858c318879a`.
Rapport `results/ny128-e3d01d94.json` SHA-256
`74e458ddb46ae1bd7c68891fc870fe2f42c6e7922469f5ef58432f46286d74b7`.
Préflight : exigence 2 452 627 456 octets, disponible minimal
14 346 858 496 octets sur 6 re-vérifications sous verrou, swap exclu, limite
`memory.high` de niveau 2 ; charge avant/après `[4,8, 3,9, 3,2]` /
`[4,6, 3,9, 3,3]`. Médianes (min–max sur 3 tours) :

| solveur | itérations | résolution `solve_ns` s | total s | mural s [min, max] | RSS pic Mio | résidu vrai |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| plane 1 fil (e3d01d94) | 3 107 | 4,1142 | 4,2555 | 4,260 [4,030, 4,390] | 44,7 | 5,777e-11 |
| prototype stencil | 3 107 | 2,3283 | 2,3395 | 2,340 [2,310, 2,370] | 4,4 | 5,763e-11 |

Comparaison principale `solve_ns` : médiane `plane` 4,1142 s contre prototype
2,3283 s, soit `plane/prototype = 1,767×` ; le mural médian est 4,260 s contre
2,340 s (`1,821×`). Sorties identiques sur les 3 tours (`plane` SHA
`7dc4d68993ba054f5c7af14da439a7e52b44b83a993e9b13579306865a6b82b8`,
prototype SHA
`71563c1ea390d435767be734401598bdd8be848e669beec2e63c1ff6e4685d03`).
Écarts prototype/`plane` : déplacement L2 relatif 9,367e-10, max/échelle
7,501e-10 ; réaction max/traction 2,053e-10, RMS/traction 1,147e-12 ; toutes
les évaluations physiques passent. Les quatre rapports antérieurs et leur
traçabilité restent intacts.

## Campagne AT2 (`results/ny128-93e6d91d.json`)

Campagne distincte sur les sources AT2 `93e6d91d` (sources `6a928591…`, binaire
`plane` vérifié sans recompilation `084ca858…`, provenance
`hash_only_no_git`), trois tours, 1 fil, **ordre alterné**
`plane`→prototype, prototype→`plane`, `plane`→prototype, une résolution complète
par processus, `ny=128`. Prototype inchangé : source Blood `5054d809…`, binaire
reconstruit isolé `4ee967a4…`, harnais
`c345bee9d00ee635055e8db2c4fc8aea53183e90b3b42928888e842356f16fa0`.
Rapport `results/ny128-93e6d91d.json` SHA-256
`67afc78e8976ab715170631983c1e491b47981aaa66c9326a72fcb59af86bb82`.
Préflight : exigence 2 452 627 456 octets, disponible minimal
12 448 858 112 octets sur 6 re-vérifications sous verrou, swap exclu, limite
`memory.high` de niveau 2 ; charge avant/après
`[3,1, 3,0, 3,1]` / `[2,5, 2,9, 3,1]`. Médianes (min–max sur 3 tours) :

| solveur | itérations | résolution `solve_ns` s | total s | mural s [min, max] | RSS pic Mio | résidu vrai |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| plane 1 fil (93e6d91d) | 3 107 | 3,8786 | 4,0186 | 4,020 [4,000, 4,030] | 44,7 | 5,777e-11 |
| prototype stencil | 3 107 | 2,1795 | 2,1908 | 2,190 [2,180, 2,210] | 4,3 | 5,763e-11 |

Comparaison principale `solve_ns` : médiane `plane` contre prototype, soit
`plane/prototype = 1,780×` ; le mural médian est
`1,836×`. Sorties identiques sur les 3 tours (`plane` SHA
`7dc4d68993ba054f5c7af14da439a7e52b44b83a993e9b13579306865a6b82b8`,
prototype SHA
`71563c1ea390d435767be734401598bdd8be848e669beec2e63c1ff6e4685d03`).
Écarts prototype/`plane` : déplacement L2 relatif `9,367e-10`,
max/échelle `7,501e-10` ; réaction max/traction
`2,053e-10`, RMS/traction `1,147e-12` ; toutes
les évaluations physiques passent. Les 38 sources AT2 diffèrent de `e3d01d94`
par `plane/src/at2_spectral.blood` et `plane/src/at2_spectral_tests.blood`,
hors du chemin linéaire élastique mesuré. Les quatre rapports antérieurs et
leur traçabilité restent intacts.

## Budget et faisabilité 10M (projection seule, aucun 10M lancé)

Premier `ny` pair atteignant 10M DDL : `ny=1582` (5 010 195 nœuds,
10 010 896 T3, 10 020 390 DDL, 10 020 387 libres, 140 209 500 nnz structurels).
Tableaux du prototype sans matrice ni CSR : 5 vecteurs (`x`, `r`, `p`, `Kp`,
diagonale inverse) à 8 octets/DDL = 400 815 600 o ≈ 382,25 Mio. Tableaux CSR
équivalents : `(dofs+1)*8 + nnz*16` = 2 323 515 128 o ≈ 2 215,88 Mio
(≈ 5,80× les vecteurs du prototype). En isolation, ces 382 Mio tiennent sur
l'hôte, mais le préflight strict actuel (`2 Kio/DDL × 2 + 2 Gio`, estimation
20 538 535 936 o, exigence 43 224 555 520 o ≈ 40,25 Gio, soit 43,2 Go) est
l'estimation conservatrice du solveur `plane`, pas le besoin des 5 vecteurs du
prototype. Cette exigence de 43,2 Go représente environ 1,33× la RAM totale
mesurée de l'hôte (`32 480 301 056 o`), autrement dit la RAM totale ne vaut
que 0,75× l'exigence, tandis que la mémoire **disponible** mesurée dans les
deux anciens JSON (`15 510 274 048` et `16 711 237 632 o`) ne représente que
0,36–0,39× cette exigence ; elle refuserait donc le cas 10M avec le préflight
actuel. Le plafond du parseur `plane` (1 000 000 nœuds) le
refuserait aussi (5 010 195 nœuds). Aucun 10M n'est généré, stocké ni résolu ;
sa faisabilité temporelle et le modèle mémoire devront être mesurés à taille
intermédiaire avant toute montée.

## Tests

`python3 -m unittest discover -s perf/phase5/pcg -v` : **9/9 tests OK**, aucun
saut. Le test principal compare les deux modes (`witness`, `stencil`) à `plane`
1 fil et au T3 indépendant sur `ny=2, 4, 8, 16` : pire écart de résidu vrai
1,346e-15, déplacement L2 relatif 8,011e-12, réaction max/traction 3,250e-12,
`witness` vs `stencil` 4,951e-13, appuis exactement nuls, réactions d'appui
vérifiées, régression SHA `ny=4` (`witness`
`a907d88f…`, `stencil` `b8724e3d…`), rejets d'entrées (13 cas) et
non-convergence (`max_iterations=1`, code 1, stdout vide) dans les deux modes,
plus le cas `ny=16`, 350 itérations refusé code 1 avec diagnostic de
non-convergence et stdout vide. Les contrôles d'empreintes exactes des sept
binaires `plane`, les mutations/inversions, la provenance mutée (binaire et
sources), l'altération d'un JSON archivé et l'identité des rapports J2 et AT2
sont ajoutés. Les acquisitions de tests petits sont regroupées sous un verrou avec
préflight par charge. Après reconstruction isolée de `pcg` (source `5054d809…`,
binaire `4ee967a4…`), les 9 tests passent sans erreur.
