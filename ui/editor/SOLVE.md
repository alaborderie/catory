# Calcul Blood `plane` de l'éditeur : `ui/editor/solve.py`

Le pont `ui/editor/run.py` expose la commande de calcul Blood `plane` de l'éditeur :

```sh
python3 ui/editor/run.py solve MODEL.json FACTOR RESULT.txt
```

Elle charge strictement un modèle JSON `catory-editor-model` version 1, 2, 3 ou 4 en
unités SI, le traduit vers l'API Python existante `catory.PlaneModel`, prend le
verrou partagé `/tmp/catory-heavy.lock` une seule fois, exécute le préflight
mémoire hôte + tous les ancêtres cgroup v2 sous ce verrou, lance le vrai
solveur Blood `plane` en élasticité linéaire selon l'hypothèse 2D, valide le
résultat puis écrit `RESULT.txt` atomiquement. Aucune mécanique T3 n'est
réimplémentée en Python.

Un modèle Q4 (version 7) suit la même commande avec un autre moteur, décrit dans
[Maillages Q4](#maillages-q4--catory-editor-result-4). Sauf mention du Q4, ce
document décrit le calcul T3.

## Hypothèse du calcul

`import --hypothesis plane_strain` sélectionne les déformations planes.
L'opération `{"op":"set_hypothesis","hypothesis":"plane_strain"}` fait
le même choix après import. L'export ajoute `plane_strain` immédiatement
après `material E_Pa nu`. En contraintes planes (`plane_stress`, défaut),
l'export ne contient aucune ligne d'hypothèse.

`--hypothesis axisymmetric` (ou l'opération `set_hypothesis` correspondante)
sélectionne l'élasticité axisymétrique `(r, z) = (x, y)` de `plane`. Le texte
omet `thickness` et ajoute `axisymmetric` après `material`; les chargements
non intégrés en `2*pi*r` (pressions, forces volumiques, gravité, thermique)
sont refusés avant le calcul. Le résultat est au format
`CATORY-EDITOR-RESULT 3` avec `HYPOTHESIS axisymmetric` et des contraintes
`srr szz stt srz von_mises` ; la provenance associée est en version 3
(`result_v3`). `--check-mechanics` est refusé explicitement en axisymétrique.

## Provenance et comparaison A/B

Depuis la racine, avec les modèles attendus conservés séparément, produire
les paquets au moment du calcul puis contrôler les fichiers avant affichage.

```sh
python3 ui/editor/run.py solve A.json 1 A.txt --bundle A.prov.json --role A
python3 ui/editor/run.py solve B.json 0.5 B.txt --bundle B.prov.json --role B
python3 ui/editor/run.py verify-bundle --model A.json --factor 1 \
  --bundle A.prov.json --role A --result A.txt --extract verifie.txt
python3 ui/editor/run.py verify-ab \
  --model-a A.json --factor-a 1 --bundle-a A.prov.json --result-a A.txt \
  --model-b B.json --factor-b 0.5 --bundle-b B.prov.json --result-b B.txt \
  --check-mechanics --extract-a verifie-a.txt --extract-b verifie-b.txt --comparison ecarts.csv
```

Pour un calcul isolé, fournir ensemble `--bundle` et `--role single`.
Dans `verify-bundle`, le rôle attendu est facultatif. Dans `verify-ab`,
les rôles A et B sont imposés et les paquets doivent être deux fichiers
distincts. Le modèle et le facteur attendus sont obligatoires pour chaque
cas. Les options de résultat et d'extraction sont indépendantes et facultatives.
La vérification ne lance aucun calcul. Elle revalide le modèle attendu et le
modèle embarqué via `validate_ready_for_solve()` (un ancien paquet dont le
maillage présenterait une superposition d'aire positive ou un triangle
exactement dégénéré est donc refusé), compare les octets du résultat
externe si fourni et extrait le résultat embarqué après tous les contrôles.
Les cibles doivent être distinctes des entrées, du verrou et l'une de l'autre.
Les extractions et le CSV sont préparés ensemble avant toute écriture.
Chaque remplacement est atomique. Si l'un échoue, l'écriture groupée tente
de restaurer les cibles déjà remplacées.
Succès silencieux (0), erreur de vérification (1) ou d'usage (2)
sur stderr.

L'option facultative `--comparison ecarts.csv` de `verify-ab` exige les mêmes
coordonnées, la même numérotation des nœuds et des cellules et la même
connectivité ordonnée des triangles. Sans cette option, les deux maillages
peuvent différer. Le CSV ASCII (virgules, point décimal, fins de ligne LF)
commence par cet en-tête exact :

```csv
entity,id,field,unit,factor_a,factor_b,a,b,delta_b_minus_a
```

Les identifiants commencent à 1. Chaque nœud (`node`) donne dans l'ordre
`ux` (m), `rx` (N), `uy` (m), `ry` (N), puis chaque triangle (`cell`) donne
les champs en Pa dans l'ordre `sxx, syy, sxy, von_mises` en contraintes planes
ou `sxx, syy, szz, sxy, von_mises` en déformations planes. `verify-ab`
refuse deux hypothèses différentes (avec ou sans `--comparison` ou
`--match-exact`) avant toute extraction ou écriture.
Les valeurs SI `a` et `b` intègrent
déjà les facteurs de charge `factor_a` et `factor_b`. La dernière colonne
donne l'écart signé B − A, y compris pour les deux scalaires de von Mises.
Un écart non représentable ou un CSV dépassant 64 Mio (`solve.MAX_RESULT_BYTES`)
annule toutes les sorties avant écriture. Le CSV est un document dérivé.
Conserver les deux paquets sources pour vérifier la provenance.

Pour comparer deux maillages T3 géométriquement identiques mais renumérotés
(ou d'orientation locale inversée), ajouter l'option explicite `--match-exact`
(réservée à `--comparison`, refusée seule avec code d'usage 2 ; `match_exact=True`
en bibliothèque). Sans `--match-exact`, le refus strict par identifiants et le
CSV à 9 colonnes ci-dessus restent inchangés octet pour octet. En mode
`--match-exact`, l'éditeur établit une bijection exacte des nœuds en coordonnées
SI binary64 uniques (sans tolérance, sans arrondi, sans interpolation), puis une
bijection des triangles par triplets de sommets non ordonnés : toute coordonnée
coïncidente, tout écart d'un pas flottant ou tout changement de diagonale est
refusé avant toute écriture. Les champs globaux de B (y compris `sxy`, jamais
inversé par l'orientation locale) sont réordonnés selon l'ordre des identifiants
de A dans un CSV à 10 colonnes :

```csv
entity,id_a,id_b,field,unit,factor_a,factor_b,a,b,delta_b_minus_a
```

La provenance SHA-256 non authentifiée et ses limites restent inchangées.

Le paquet `catory-editor-provenance` version 1 est un objet JSON UTF-8
indenté de deux espaces avec LF final, limité à 128 Mio. Il contient
`format`, `version`, `integrity` (`unauthenticated-sha256`), `role`,
`factor` (texte `input`, nombre `value`, représentation binary64 `hex`),
`model`, `model_sha256`, `result_format` (`CATORY-EDITOR-RESULT 1`),
`result_v1`, `result_sha256` et `binding_sha256`. Les empreintes portent
sur le modèle SI canonique UTF-8 de `to_json()` et le V1 ASCII exact
(64 Mio chacun au maximum). La liaison hache en UTF-8, dans l'ordre, le
format, la version, le rôle, le facteur hexadécimal, l'empreinte du modèle,
l'en-tête V1 et l'empreinte du résultat, chaque champ suivi d'un LF.
Les écritures équivalentes du facteur comme `1` et `1.0` sont admises.

En déformations planes, la provenance passe en version 2. Le champ
`result_format` vaut `CATORY-EDITOR-RESULT 2` et `result_v2` remplace
`result_v1`. La liaison utilise la version 2 et l'en-tête V2 aux mêmes
positions. En axisymétrique, la provenance passe en version 3 avec
`CATORY-EDITOR-RESULT 3` et `result_v3`. Toute discordance entre hypothèse,
version, clé et en-tête est refusée. La relecture exige une resérialisation
identique octet par octet. La version 4 est celle des maillages Q4, voir
[leur section](#maillages-q4--catory-editor-result-4).

**SHA-256 non authentifié.** Une réécriture volontaire peut recalculer les
empreintes. Ce contrôle détecte des erreurs de manipulation et ne prouve
ni l'identité du producteur ni l'exécution de Blood. Le V1 nu, sans paquet de
provenance, reste utilisable seul. Aucun paquet ne peut être certifié rétroactivement
à partir de ce seul texte.

### Contrôle mécanique optionnel (`--check-mechanics`)

`verify-bundle` et `verify-ab` acceptent le drapeau facultatif `--check-mechanics`
(`check_mechanics=True` en bibliothèque). Sans lancer le solveur Blood, il
reconstruit un `catory.PlaneModel` depuis le modèle SI vérifié (charges résolues
v1/v2/v3/v4 et déplacements imposés mis à l'échelle par le facteur exact) et délègue le
contrôle discret au vérificateur du noyau `catory._linear_balance.verify_plane_linear`
(sans dupliquer la mécanique). Pour `verify-ab`, les deux paquets A et B doivent
réussir avant toute extraction ou écriture CSV. Si le vérificateur du noyau est
indisponible ou détecte un écart, la commande échoue (code 1) sans modifier aucune
sortie existante.

En déformations planes, `--check-mechanics` contrôle également la contrainte
hors plan `szz`, le von Mises 3D et l'énergie élastique, en plus de l'équilibre
et des réactions.

Tolérances et limites de `catory._linear_balance` pour les deux formats
- **Appuis (y compris déplacements imposés non nuls)** : écart relatif `<= 1e-12`.
- **Loi de comportement T3 (déplacements -> contraintes et von Mises)** :
  écart relatif `<= 1e-9` de l'échelle de formation (plus sensibilité `1e-12` sur `|u|`).
- **Réactions nodales et équilibre des DDL libres** : réactions nodales à `<= 1e-8`
  (plus marge d'arrondi), et DDL libres à `min(2 * residual, 1e-8) * ||ref||` plus
  les planchers d'arrondi (`1e-12` de l'échelle de bruit et borne de contraintes).
- **Fermeture globale (`sum_fx_N`, `sum_fy_N`, `sum_mz_Nm`)**. Aucun des deux
  formats n'embarque ni l'historique des fractions (`fraction_history` vide) ni
  de section d'équilibre séparée. Le bilan rapporté est passé à
  `0.0`, ce qui rend la fermeture globale effective `<= 1e-7 * size + marge`
  (`marge = 1e-11 * somme(|bruit|)`), plus stricte que la borne `1e-6 * size + marge`
  du noyau seul (risque uniquement de refus conservateur, jamais d'acceptation à tort).
- **Distinction stricte** : la **provenance** (SHA-256 non authentifié) relie des
  fichiers contre les mélanges involontaires ; la **vérification mécanique**
  (`--check-mechanics`) contrôle la cohérence discrète T3 linéaire élastique du
  résultat face au modèle et au facteur (sans rejouer le gradient conjugué ni
  détecter une perturbation sous l'enveloppe d'arrondi) ; ni l'une ni l'autre ne
  constitue une **validation expérimentale** des hypothèses physiques ou du modèle.

## Matériaux par groupe

Après [l'import et l'édition](README.md#du-maillage-au-calcul), enregistrer
chaque variante avec ses affectations et ses pressions persistantes avant
`solve`. Le calcul et `--check-mechanics` utilisent `build_plane_model`.
Il initialise le matériau global puis appelle `PlaneModel.assign_material`
pour chaque groupe de cellules T3, avant les appuis et les forces.
L'export texte correspondant utilise `material_element` entre les éléments
et les appuis. Les cellules non affectées gardent le matériau global.

Chaque matériau est isotrope, avec `E_Pa > 0` et
`-1 < nu < 0.5`. L'épaisseur reste commune. Un groupe absent, de nœuds ou
d'arêtes, une affectation en double ou des matériaux différents sur une même
cellule entraînent un refus. La provenance inclut les affectations par groupe,
même si plusieurs descriptions donnent les mêmes propriétés par cellule.
Le résultat V1 et le paquet de provenance v1 conservent leurs formats.

## Entrées et facteurs

- `MODEL.json` : contrat strict `catory-editor-model` (la v7 est le format
  Q4, voir le [README](README.md#format-du-modèle-versionné-si)). La v1 contient nœuds,
  triangles T3, matériau `E_Pa`/`nu`, épaisseur `thickness_m`, contraintes,
  charges et groupes. La v2 ajoute `pressures`. La v3 exige les deux listes
  `pressures` et `material_assignments`. La v4 ajoute obligatoirement `hypothesis`
  (`plane_stress`, `plane_strain` ou `axisymmetric`). Les v1 à v3 imposent
  implicitement `plane_stress`. Les clés supplémentaires sont refusées. Unités
  SI strictes (`m`, `N`, `Pa`). Les identifiants du modèle
  `1..n` sont convertis en indices Python `0..n-1` dans l'ordre du modèle ;
  l'orientation des triangles est conservée.
- `FACTOR` : décimal ASCII fini, normal binary64 et supérieur ou égal à 0. Les
  nombres Unicode (chiffres arabes, pleine largeur, signe Unicode), `nan`,
  `inf`, les soulignés, virgules, hexadécimaux, le sous-flux non nul
  (`1e-400`, `1e-320`, `1e-308`) et le débordement sont refusés. Un zéro exact
  (`0`, `-0`, `0e-400`) est accepté et normalisé à `0.0`.
- Effet du facteur : il multiplie toutes les valeurs de déplacement imposé non
  nulles et toutes les charges nodales résolues (efforts ponctuels et pressions
  persistantes évaluées à l'épaisseur active) ; les appuis à zéro restent à
  zéro. Les matériaux et l'épaisseur ne changent pas. Un produit non nul qui déborde ou
  sous-flue vers zéro/le sous-normal est refusé avant tout verrou ou appel au
  solveur. Les charges répétées sur un DDL sont toutes mises à l'échelle et leur
  somme finie est contrôlée.
- Refus avant solveur : au moins un déplacement imposé est requis et
  `validate_ready_for_solve()` est exécuté avant la prise du verrou partagé
  pour écarter les translations `x`/`y` et rotations rigides libres sur chaque
  composante connexe. Quand des sous-assemblages T3 partagent un seul nœud,
  le contrôle propage les contraintes des appuis des feuilles vers la racine
  de l'arbre des blocs et des articulations. Ce calcul rationnel exact détecte
  les mécanismes certains, y compris dans les chaînes et les ramifications,
  sans matrice dense globale. Traiter les blocs biconnexes comme rigides évite
  les faux refus. Les mécanismes internes aux blocs cycliques (par exemple un
  quadrilatère articulé autour d'un trou) et le conditionnement numérique
  restent du ressort de `plane`.
  Après ces vérifications, `solve` refuse toute superposition d'aire positive
  entre triangles T3 et signale les deux identifiants par ordre croissant.
  Ce diagnostic complète les contrôles de `validate()` sur les replis le long
  d'une arête commune et les arêtes partagées par plus de deux triangles.
  Un balayage des boîtes englobantes limite les paires à examiner. Pour chaque
  paire candidate, le test des six arêtes utilise les coordonnées SI stockées
  en arithmétique rationnelle exacte. Il détecte les croisements sans sommet
  intérieur, les inclusions, les arêtes colinéaires avec les triangles du même
  côté et les doublons géométriques d'identifiants distincts. Les contacts
  d'aire nulle, même non conformes (nœuds pendants), les interfaces conformes,
  les sommets communs et les contours de trous passent ce contrôle.
  Le modèle doit être un fichier régulier UTF-8
  lisible, de taille au plus 64 Mio, avec au plus 20 000 nœuds et
  4 000 triangles (borne prudente du calcul interactif, alignée sur
  l'application native). Les collisions de chemins entre `MODEL.json`,
  `RESULT.txt` et `/tmp/catory-heavy.lock` (même chemin, alias relatif, lien
  symbolique ou physique) sont refusées ; une cible répertoire ou un chemin de
  sortie invalide aussi.

## Verrou et préflight

- Verrou unique `/tmp/catory-heavy.lock` en `flock(LOCK_EX | LOCK_NB)`, même
  convention non bloquante que `ui/solver` : s'il est occupé, échec français
  immédiat, sans file d'attente, sans suppression du verrou et sans seconde
  prise. Le descripteur verrouillé est transmis au solveur enfant (`pass_fds`)
  et n'est jamais déverrouillé explicitement : le verrou reste tenu pendant
  toute la vie du solveur, y compris si le pont meurt brutalement (SIGTERM,
  SIGKILL) ; il n'est libéré qu'à la sortie du solveur et à la fermeture du
  descripteur du pont, en succès comme en échec. Si le pont lui-même est tué
  (SIGTERM, SIGKILL), son watchdog de 180 s disparaît avec lui, mais le
  solveur enfant hérite du descripteur verrouillé : le verrou reste tenu
  jusqu'à la sortie réelle du solveur.
- Sous ce verrou, le préflight bloque si la mémoire disponible est inférieure
  au besoin : au moins 4 Gio, ou davantage si l'estimation prudente du modèle
  l'exige (`16 Mio + 2048 octets × 2 × nœuds`, facteur de sécurité 2, réserve
  2 Gio). Sont pris en compte le minimum entre `MemAvailable` de l'hôte
  (`/proc/meminfo`) et la marge `memory.high`/`memory.max` moins
  `memory.current` de **tous** les ancêtres cgroup v2 jusqu'à la racine montée
  (y compris la racine lorsqu'elle expose l'interface mémoire). Le swap n'est
  jamais compté. Un cgroup v1/non unifié, un montage non vérifié
  (`cgroup.controllers` absent), une interface partielle, illisible ou mal
  formée est refusé.
- Aucune option ni variable d'environnement de production ne contourne le
  verrou, le préflight, la validation du résultat ou le solveur. Le choix de
  l'exécutable suit l'API Python : `CATORY_PLANE` (chemin explicite) puis
  `CATORY_HOME/plane/build/plane`, sinon l'arbre source ; un exécutable choisi
  ainsi doit rester exécutable et le verrou et le préflight s'appliquent
  toujours avant son lancement. Les tests légers simulent le verrou, le
  préflight et `catory.PlaneModel` par substitutions Python, ou utilisent un
  faux binaire et un verrou temporaire privé, sans lancer de calcul réel.

## Résultat `CATORY-EDITOR-RESULT 1`

Sur succès : code 0, stdout vide, `RESULT.txt` ASCII, lignes LF, une espace
entre jetons, fin `END\n`, écriture atomique (fichier temporaire dans le
répertoire cible, `fsync`, `os.replace`). En cas d'échec : code non nul,
diagnostic français sur stderr, stdout vide, aucune cible partielle et une
cible antérieure reste intacte.

```text
CATORY-EDITOR-RESULT 1
NODES n
x_m y_m                         (n lignes, coordonnées exactes du modèle)
CELLS m
a b c                           (m lignes, triangles exacts du modèle, 0-based)
SOLVE iterations residual
DISPLACEMENTS n
ux_m uy_m                       (n lignes, mètres)
REACTIONS n
rx_N ry_N                       (n lignes, réactions nodales K u - f, newtons)
STRESSES m
sxx_Pa syy_Pa sxy_Pa von_mises_Pa  (m lignes, contraintes planes par triangle)
END
```

`iterations` est un entier positif ou nul et `residual` un réel fini positif
ou nul. Tous les nombres sont finis ; les zéros sont normalisés en `0.0`. Avant
toute écriture, le résultat est validé strictement (types, tailles exactes des
nœuds et triangles, valeurs finies, résidu et itérations valides) ; le von
Mises doit être positif ou nul et cohérent avec les contraintes planes
`sqrt(sxx² - sxx·syy + syy² + 3·sxy²)`, calculé sous forme normalisée pour
éviter tout débordement intermédiaire, avec une tolérance relative de `1e-10`
justifiée par les 12 chiffres significatifs minimaux de la sortie Blood
(arrondi d'au plus `5e-12` par composante, amplifié d'au plus ~2,5 par la
forme quadratique, plus l'arrondi du jeton von Mises). Un résultat invalide,
incomplet ou incohérent n'écrit rien. La comparaison A/B de l'éditeur appelle
simplement `solve` deux fois avec les facteurs A et B.

## Résultat `CATORY-EDITOR-RESULT 2`

Seules les déformations planes utilisent la V2. Les règles ASCII, les fins de
ligne LF et les sections de maillage, déplacements et réactions restent celles
de la V1. La première ligne devient `CATORY-EDITOR-RESULT 2`, immédiatement
suivie de `HYPOTHESIS plane_strain` puis de `NODES n`. Entre `SOLVE` et
`DISPLACEMENTS`, la ligne obligatoire `ENERGY elastic_energy` donne l'énergie
élastique totale en joules, finie et positive ou nulle.

Après `STRESSES m`, chaque triangle fournit cinq nombres finis en Pa dans
l'ordre `sxx syy szz sxy von_mises`. Le fichier se termine par `END` et un LF.
Le contrôle du von Mises 3D utilise la même tolérance relative de `1e-10`.
Il normalise les quatre contraintes par leur maximum absolu avant de calculer
`sqrt(((sxx-syy)² + (syy-szz)² + (szz-sxx)²)/2 + 3·sxy²)`, puis rétablit
l'échelle en Pa. Si toutes les composantes sont nulles, le résultat attendu
est nul.

## Maillages Q4 : `CATORY-EDITOR-RESULT 4`

`plane` ne lit que des `element id n1 n2 n3`. `solve` confie un maillage Q4 à
`catory.solve_q4` (`ui/editor/q4_solve.py`), en Python dans le processus du
pont, sous le même verrou et le même préflight mémoire. `CATORY_PLANE` n'est pas
lu. La taille est refusée au-delà de 300 DDL libres avant la prise du verrou.
Les refus de la section
[Maillages Q4 du README](README.md#maillages-q4) s'appliquent avant tout calcul.

```text
CATORY-EDITOR-RESULT 4
ENGINE catory.q4
HYPOTHESIS plane_stress|plane_strain
NODES n
x_m y_m                         (n lignes, coordonnées exactes du modèle)
CELLS m
a b c d                         (m lignes, quadrangles exacts, 0-based)
SOLVE 0 residual                (factorisation directe, aucune itération)
DISPLACEMENTS n
ux_m uy_m
REACTIONS n
rx_N ry_N                       (K u - f, newtons)
STRESSES m
sxx_Pa syy_Pa sxy_Pa von_mises_Pa           (plane_stress)
sxx_Pa syy_Pa szz_Pa sxy_Pa von_mises_Pa    (plane_strain)
END
```

Les contraintes sont prises au centre de chaque quadrangle.
`szz = nu (sxx + syy)` en déformations planes. Il n'y a pas de ligne `ENERGY`.
Les règles ASCII, d'écriture atomique et de validation sont celles des autres
formats. La ligne `ENGINE` est obligatoire : un résultat Q4 n'est jamais relu
comme un résultat `plane`, ni l'inverse.

Avant toute écriture, `solve` contrôle lui-même le résultat contre les charges
du modèle : appuis (`<= 1e-12` relatif), réactions aux DDL libres et équilibre
global en forces et en moment (`<= 1e-8` relatif, plus un plancher d'arrondi
`1e-12 · E · épaisseur · max|u|`). `catory.q4` refuse de son côté un résidu
relatif au-delà de `1e-10`.

La provenance d'un résultat Q4 est en version 4, avec `result_format`
`CATORY-EDITOR-RESULT 4` et la clé `result_v4`. `--check-mechanics` ne relance
aucune résolution : il refait le contrôle ci-dessus, puis recalcule `K u - f` et
les contraintes au centre avec les raideurs élémentaires de `catory.q4`
(contraintes à `<= 1e-9` relatif, réactions à `<= 1e-8`, plus l'arrondi). Il
partage donc ces routines avec le moteur : il détecte un résultat mélangé ou
retouché, pas une erreur de formulation. La formulation est vérifiée à part par
`ui/editor/tests/test_q4_editor.py` (patch tests à déformation constante sur
quadrangles distordus, flexion pure contre la solution exacte sur deux
maillages).

## Contrôle facultatif des interfaces T3 avant calcul

```sh
python3 ui/editor/run.py validate MODEL.json [--check-conformity] [--svg OUT.svg]
```

Avec `--check-conformity`, ce contrôle hors solveur termine en silence avec le code 0 en cas de succès.
Le code 1 accompagne le détail des écarts sur stderr et le code 2 indique
une erreur d'usage. La conformité seule ne garantit pas l'aptitude au calcul.

`--svg OUT.svg` seul produit un diagnostic même si des interfaces sont
non conformes (code 0 si la validation et l’écriture réussissent). Avec les
deux options, dans un ordre quelconque, l’écriture précède le contrôle strict.
Choisir un fichier distinct du modèle. Sans option, la validation habituelle
reste inchangée.

Dans `ui.editor`, `render_conformity_svg(model, title=None)` renvoie le SVG
autonome en mémoire. `write_conformity_svg(model, path, title=None)` ou
`model.write_conformity_svg(path, title=None)` écrit atomiquement le fichier
(16 Mio maximum) et renvoie tous les écarts. Aucun script, aucune ressource
externe, aucune soudure automatique. Les axes SI en mètres conservent les
proportions 1:1. Même sans couleur, le losange distingue les nœuds coïncidents,
la cible en croix indique un nœud pendant sur une arête pointillée et le
segment tiret-point délimite le recouvrement des arêtes colinéaires.

Depuis `ui.editor`, `check_interface_conformity(model)` (ou la méthode
`model.check_interface_conformity()`) valide le modèle puis renvoie un tuple
de `InterfaceIssue` avec les nœuds, triangles incidents et coordonnées SI.
Les trois familles sont les nœuds distincts au même point
(`coincident_nodes`), les nœuds strictement intérieurs à une arête
(`hanging_node`) et les arêtes colinéaires distinctes qui se recouvrent
sur une longueur positive (`collinear_edges`).

Le partage d'une arête par les mêmes identifiants est conforme. Un trou
sans contact ou un contact ponctuel par un sommet commun ne déclenche
aucun écart. Des identifiants distincts au même point peuvent signaler un
défaut de liaison, un contact ponctuel voulu ou une fissure volontaire.
Pour exiger la conformité, `require_interface_conformity(model)` renvoie
le modèle inchangé ou lève `ConformityError` avec les écarts dans `.issues`.
Il n'y a aucune soudure automatique. Par défaut, `validate()`,
`validate_ready_for_solve()` et `solve` continuent d'accepter les contacts
d'aire nulle sous réserve des autres contrôles habituels.

## Tests

Tests légers simulés, sans solveur, build, rendu ni mesure réelle
(`CATORY_EDITOR_REAL_TESTS=0` désactive explicitement les classes réelles) :

```sh
CATORY_EDITOR_REAL_TESTS=0 python3 -m unittest -v \
  ui.editor.tests.test_solve ui.editor.tests.test_provenance \
  ui.editor.tests.test_edit ui.editor.tests.test_plane_strain \
  ui.editor.tests.test_overlap ui.editor.tests.test_conformity \
  ui.editor.tests.test_conformity_svg
```

`test_conformity.py` couvre le diagnostic facultatif hors solveur.
`test_conformity_svg.py` couvre l’export SVG. Les contrôles XML seuls
ne permettent pas de juger la lisibilité du rendu. Inspecter visuellement
le fichier ouvert dans un lecteur SVG, notamment les repères rapprochés.

Ils couvrent le format texte exact, les unités/indexation 0-based, le facteur
et ses sous-flux/débordements, les nombres Unicode, les collisions et liens,
les bornes interactives, le verrou unique et occupé, sa transmission au
solveur enfant et sa tenue après mort brutale du pont, le préflight hôte et
tous ancêtres cgroup avec swap exclu, les entrées malformées, les échecs
solveur, les résultats invalides, la provenance/comparaison A/B, la commande
`edit`, les déformations planes, les superpositions de triangles T3 et
l'écriture atomique. Par défaut, les cinq classes d'essais réels ci-dessous
sont ignorées et aucun calcul Blood n'est lancé.

Essais réels (`RealSolveTests`, `RealProvenanceTests`, `RealEditWorkflowTests`,
`RealPlaneStrainTests` et `RealOverlapTests`),
à exécuter séparément **sous réservation du verrou partagé**. Chaque appel
lance le pont une seule fois : un refus de verrou occupé échoue immédiatement,
sans boucle, attente ni relance ; les épreuves en contraintes planes produisent
le format `CATORY-EDITOR-RESULT 1` ci-dessus inchangé, et `RealPlaneStrainTests`
produit le format `CATORY-EDITOR-RESULT 2`. Sans découverte de tests, cibler une épreuve ou une
classe réelle avec `-f` (failfast) :

```sh
CATORY_EDITOR_REAL_TESTS=1 python3 -m unittest -v -f \
  ui.editor.tests.test_solve.RealSolveTests

CATORY_EDITOR_REAL_TESTS=1 python3 -m unittest -v -f \
  ui.editor.tests.test_provenance.RealProvenanceTests

CATORY_EDITOR_REAL_TESTS=1 python3 -m unittest -v -f \
  ui.editor.tests.test_edit.RealEditWorkflowTests

CATORY_EDITOR_REAL_TESTS=1 python3 -m unittest -v -f \
  ui.editor.tests.test_plane_strain.RealPlaneStrainTests

CATORY_EDITOR_REAL_TESTS=1 python3 -m unittest -v -f \
  ui.editor.tests.test_overlap.RealOverlapTests
```

Le préflight réel de 4 Gio, le verrou partagé et le solveur Blood `plane`
compilé restent obligatoires pour ces essais réels ; ils ne contournent rien.
