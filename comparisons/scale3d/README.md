# Catory et Cast3M sur le cube T4 à un million de DDL

Ce kit mesure, sur une machine native, Catory et Cast3M sur le même problème : le cube en
traction de [`solid/validation/scale3d`](../../solid/validation/scale3d/README.md), `n = 69`,
343 000 noeuds, 1 971 054 T4, **1 014 300 DDL libres**, modèle SHA-256
`9864f10887b8a3179af4263bcd3fa784e935461654131dbe299f3f8f74302c7b`.

**Aucun temps n'est publié ici : le kit n'a jamais tourné en natif avec Cast3M.** Ni sur macOS,
ni à `n = 69` avec Cast3M. Voir [les limites](#ce-qui-a-été-vérifié-et-ce-qui-ne-la-pas-été).

## Prérequis (Mac Studio Apple Silicon)

- macOS 15 ou plus récent (minimum annoncé par Blood).
- Outils en ligne de commande Xcode (`xcode-select --install`). Ils fournissent `python3`
  (3.9 ou plus, bibliothèque standard seule) et `clang`.
- [Blood](https://github.com/anomalyco/blood), version 0.0.22 ici, trouvé dans `$BLOOD`,
  `~/.local/bin/blood`, `~/.blood/bin/blood` ou le `PATH`.
- Cast3M **natif arm64** déjà installé, et le chemin de son lanceur : un exécutable qui, appelé
  `LANCEUR case.dgibi`, calcule **dans le dossier courant**. La validation a été faite avec
  Cast3M 2026.
- 12 Gio de disque libre exigés. Mémoire : voir les points de vigilance.

Linux natif convient aussi (`--confirm-native x86_64` ou `arm64`).

## Commande

Télécharger l'archive du dépôt (bouton *Code*, *Download ZIP*, sans Git), la décompresser,
ouvrir un terminal dans le dossier obtenu. Le dossier entier est nécessaire ; son chemin peut
contenir des espaces.

```sh
python3 -I comparisons/scale3d/kit.py --cast3m "/chemin/vers/le/lanceur/castem" --confirm-native arm64
```

`--confirm-native arm64` est une **déclaration** : Blood, Python et Cast3M s'exécutent tous en
natif, sans Rosetta 2, sur une machine non virtualisée. Le kit refuse si l'architecture
annoncée n'est pas celle de la machine, si Python est traduit, si une machine virtuelle est
détectée ou si le binaire Catory n'est pas natif. Il ne peut pas lire l'architecture de Cast3M
à travers son lanceur : c'est à vous de la confirmer.

La commande, dans l'ordre :

1. contrôle les dépendances et liste tout ce qui manque (code 3, rien n'est construit) ;
2. construit Catory avec `--opt 2` ;
3. vérifie la physique sur `n = 2` et `n = 6`, Catory et Cast3M ; un échec arrête tout ;
4. génère `n = 69`, contrôle son SHA-256, puis fait 3 tours, ordre inversé un tour sur deux :
   Catory 1 fil, Catory 8 fils, Cast3M.

Pour ne vérifier que les petits maillages, sans aucun temps (quelques minutes au plus) :

```sh
python3 -I comparisons/scale3d/kit.py --cast3m "/chemin/vers/castem" --validate --out essai
```

**Conseillé avant `n = 69`** : un tour intermédiaire, pour voir si Cast3M passe à l'échelle.

```sh
python3 -I comparisons/scale3d/kit.py --cast3m "/chemin/vers/castem" --confirm-native arm64 \
  --cells 32 --repeats 1 --out essai-32
```

| Option | Sens |
| --- | --- |
| `--out DOSSIER` | résultats, `resultats-catory-cast3m` par défaut ; doit être vide ou absent |
| `--cast3m-solver iterative\|direct` | `OPTI RESO ITERATIVE` (défaut) ou `DIRECTE` ; répétable |
| `--repeats N` | tours de mesure, 3 par défaut |
| `--cells N` | taille du maillage mesuré, 69 par défaut |
| `--timeout S` | limite par résolution, 4 h par défaut |
| `--work DOSSIER` | fichiers temporaires, si le dossier temporaire du système est trop petit |

Codes de sortie : 0 tout vérifié, 1 un calcul ou un contrôle a échoué, 2 mauvaise commande,
3 dépendance ou condition manquante.

## À renvoyer

Seulement ces deux fichiers du dossier de sortie, même en cas d'échec de calcul (le code 3 ne produit aucun rapport) :

- `rapport.md`, lisible ;
- `rapport.json`, les données complètes.

Les chemins locaux et le nom de la machine en sont retirés. Les relire avant envoi. Ne pas
envoyer les fichiers temporaires ni quoi que ce soit de Cast3M.

## Points de vigilance à l'échelle

- **Solveur Cast3M.** Le défaut de Cast3M est direct (`RESO` de Crout). En 3D à un million de
  DDL, sa factorisation peut demander des dizaines de Gio, voire ne pas passer. Le kit utilise
  donc par défaut `ITERATIVE` (gradient conjugué préconditionné ILU0, selon la notice de
  `RESO`), à précision par défaut. Pour mesurer les deux, utiliser
  `--cast3m-solver iterative --cast3m-solver direct`.
  Comparer un gradient conjugué Jacobi (Catory) à l'un ou l'autre n'est pas comparer le même
  algorithme : le rapport dit lequel.
- **Précision itérative.** Le résidu libre recalculé doit rester sous 1e-8. Il vaut 5e-11 à
  `n = 2`, 1,2e-10 à `n = 6` et 9,9e-11 à `n = 16` ; rien ne garantit la suite. Un dépassement est un échec
  explicite, sans temps retenu pour cette configuration.
- **Mémoire de Cast3M, le risque principal.** Cast3M a sa propre limite de mémoire (ESOPE),
  réglée par son installation et non par ce kit ; la console et `rapport.json` la donnent
  (`esope_MB_reported`). Sur l'installation émulée elle suit la mémoire de l'invité (772 Mo
  pour 1 Gio, 3 570 Mo pour 4 Gio) ; son comportement en natif n'a pas été vu. Dans un invité émulé de 1 Gio,
  Cast3M a été tué pendant la résolution dès `n = 16` ; avec 4 Gio il passe. Le besoin à
  `n = 69`, 70 fois plus gros, est inconnu : prévoir une limite très supérieure au défaut. Si `n = 69` échoue faute de mémoire, augmenter cette limite
  selon la documentation de votre lanceur, au besoin par un petit script
  `exec castem <options> "$@"` donné à `--cast3m`.
- **Lecture et écriture.** Cast3M lit un maillage AVS d'environ 100 Mo et écrit un VTK de
  plusieurs centaines de Mo. De `n = 8` à `n = 16`, leur durée émulée a crû à peu près comme
  le nombre d'éléments ; la tenue à 2 millions d'éléments n'a pas été essayée.
- **Catory** a demandé environ 1,4 Gio à `n = 69` sur Linux. La vérification d'une sortie prend
  quelques minutes, hors temps mesurés.

## Ce que le kit mesure

- **Total** : durée du processus entier, lancement, lecture de l'entrée, calcul et écriture des
  résultats. C'est la seule grandeur comparable. Génération, conversion des fichiers et
  vérification sont exclues. Cast3M écrit 15 chiffres en VTK, Catory son texte complet.
- **Phases** : Catory (`CATORY_TIMING`) : lecture, assemblage, appuis, résolution, écriture.
  Cast3M (`TEMP`) : lecture, rigidité, résolution, post-traitement, écriture. Les découpages
  diffèrent.
- **Temps CPU** donné par `wait4`. Pour la **mémoire de pointe**, le kit retient le plus grand de `wait4` (octets sur macOS, Kio sur
  Linux, convertis) et de la somme des RSS du groupe de processus lue par `ps` toutes les
  0,5 s. Une pointe plus brève peut échapper à la seconde ; un programme qui quitte le groupe
  de processus échappe aux deux. La compression et l'échange font baisser le RSS : le rapport
  note le fichier d'échange utilisé avant et après chaque essai.
- **Dispersion** : médiane, minimum, maximum de tous les essais, et charge avant chacun. Pas de
  tour de chauffe écarté.
- **Fils** : Catory 1 et 8 (`CATORY_THREADS`). Le parallélisme de Cast3M n'est pas réglé ; le
  rapport reprend le nombre de CPU que sa console annonce.

## Équivalence des calculs

`tension.py` génère le modèle. `cast3m.py` en copie tel quel les coordonnées, les
connectivités, les blocages et les forces nodales dans un fichier AVS, avec `E = 210 GPa` et
`nu = 0,3` dans le programme Gibiane. Cast3M n'est utilisé que par sa ligne de commande.

Chaque résultat Cast3M est refusé si les coordonnées, les connectivités (dans l'ordre) ou les
forces qu'il rend diffèrent du modèle, puis passe par le **même vérificateur** `tension.py`, avec
les mêmes seuils que Catory : résidu libre `||Ku - f|| / ||f||` recalculé, déplacement et
contraintes exacts, contraintes et réactions recalculées, équilibre des forces et des moments.
Seules sautent les comparaisons avec ce que Catory déclare sur lui-même (résidu et compteurs
d'en-tête), que Cast3M ne déclare pas. Enfin les champs de Cast3M sont comparés à ceux de
Catory : déplacements (1e-6), contraintes (1e-5), réactions (1e-5), en relatif.

La génération, la conversion et la vérification sont lues ligne à ligne, avec en mémoire des
valeurs par noeud et aucune par élément. Les résultats passent par des fichiers, pas par la
console.

## Ce qui a été vérifié et ce qui ne l'a pas été

Vérifié le 27 décembre 2026, sur Linux x86-64 :

- le kit complet en validation avec **Cast3M 2026 ARM64 émulé**, solveurs itératif et direct,
  `n = 2` et `n = 6` : tous les contrôles passent, écart de déplacement à Catory au plus 4e-11.
  Aucun temps émulé n'est retenu ni publié ;
- les mêmes contrôles à `n = 16` (13 872 DDL libres), hors commande `--validate`, avec les deux
  solveurs et un invité de 4 Gio ;
- le modèle `n = 69` généré a le SHA-256 publié ;
- les tests, avec un faux Cast3M qui écrit la solution exacte au même format :

```sh
make -C solid solid
python3 -m unittest discover -s comparisons/scale3d -v
```

Pas vérifié : macOS, Apple Silicon natif, Cast3M natif, Cast3M à `n = 69`, la détection d'un
processus traduit par Rosetta 2 (indicateur lu par `ps`, jamais essayé), la lecture du fichier
d'échange sur macOS.
