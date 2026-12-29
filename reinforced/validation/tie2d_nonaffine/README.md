# Pilote de vérification spatiale — tirant T3 armé élastique non affine

Ce dossier contient la préparation **hors ligne** et les contrôles du tirant
2D couplé T3 de `reinforced/pilot.py` (champs couplés bruts, sans adaptateur
`tie2d_adapter.py` et sans modification Blood), ainsi que la preuve compacte et
la notice des six résultats réels déjà mesurés sur `main` `8442108`
([`RESULTATS.md`](RESULTATS.md), [`PROOF.json`](PROOF.json)). Les scripts et
tests de ce dossier ne compilent ni ne lancent Blood et ne prennent aucun
verrou partagé ; les six résultats ne sont pas rejoués ici et proviennent du
rapport intégré existant.

> **Portée et non-revendications.** Le calcul est élastique linéaire
> (béton en loi `elastic` en contraintes planes, acier élastique). Pour le
> béton, `damage = kappa = 0` est imposé par construction par la loi
> `elastic` ; pour l'acier, le maintien sous le seuil `f_y/E_s` est vérifié
> sur les sorties brutes et la plasticité n'est pas exercée. Le critère
> d'absence de plasticité ne constitue donc pas un essai plastique. Le contrôle
> porte sur l'équilibre, le travail et les énergies, la décroissance de
> l'énergie sous déplacement imposé et une identité de norme énergétique entre
> deux maillages emboîtés. Il ne démontre **aucun ordre de convergence
> spatiale** et ne constitue **aucune validation expérimentale ni
> structurale**. Les concentrations de contraintes aux deux extrémités de la
> barre et aux bords inclinés du trapèze sont une limite explicite du modèle.

## 1. Géométrie, matériaux et maillages gelés

Trapèze convexe symétrique par rapport à `y = 0` : `x` de `0` à `0,80 m`,
largeur totale linéaire de `0,16 m` à `0,10 m` (`w(x) = 0,16 - 0,075 x`),
épaisseur brute `t = 0,10 m`. Barre continue horizontale à `y = 0,00317 m`,
de `x = 0` à `x = 0,80 m`, de section `A_s = 3,0e-4 m²`, donc hors de tout
sommet du maillage (distance minimale aux nœuds `3,17e-3 m`).

Matériaux gelés (unités SI) : béton élastique `E_c = 30 GPa`, `nu = 0,2` ;
acier élastoplastique `E_s = 210 GPa`, `f_y = 500 MPa`, `H = 2 GPa`. La
formulation est `uniform_smeared_net` : l'épaisseur béton nette est identique
sur tous les T3, `t_net = t - A_s L / A`, positive et conservant le volume
brut (`V_c,net + V_s = t A`). Conditions aux limites : `u_x = 0` au bord
gauche, `u_x = 40 µm` au bord droit pour tous les nœuds de bord, `u_y = 0` au
seul nœud inférieur gauche, tout le reste libre. Deux chargements sont
évalués : `u_bar = 0` puis `u_bar = 40 µm`.

Maillages T3 construits à partir de `6 × 2` cellules, diagonale fixe
`n00--n11` dans chaque cellule, puis deux subdivisions par milieux des
arêtes :

| Niveau | Nœuds | T3 | Segments acier | DDL libres | `T <= 2N` |
| --- | ---: | ---: | ---: | ---: | --- |
| L0 | 21 | 24 | 12 | 35 | 24 <= 42 |
| L1 | 65 | 96 | 24 | 119 | 96 <= 130 |
| L2 | 225 | 384 | 48 | 431 | 384 <= 450 |

Le contrôle affine rectangulaire utilise le même maillage, la même barre et
les mêmes appuis/chargements sur un rectangle de largeur constante
`0,16 m` (même largeur qu'à gauche du trapèze). Sur ce rectangle la solution
exacte est le champ affine `u_x = epsilon x`,
`u_y = -nu epsilon (y - y_bas)`, `epsilon = u_bar / L`, avec contraintes
`sigma_xx = E_c epsilon`, `sigma_yy = sigma_xy = 0` dans le béton et
`sigma_s = E_s epsilon` dans l'acier. Sur le trapèze, les bords inclinés
libres de contrainte interdisent une solution affine : le pilote mesure une
non-affinité non nulle.

## 2. Critères préfixés avant toute mesure

Tous les critères sont des constantes de `nonaffine.py` (`CRITERIA`), figées
avant exécution et recopiées dans le plan `--dry-run`. La règle combinée est
`|got - want| <= max(abs_tol, rel_tol * |want|)`. Les critères stricts
s'appliquent aux **champs bruts de stdout Blood** lus par
`parse_raw_coupled_stdout` avant toute réécriture de `pilot.py` : aucune
valeur recalculée par `_parse_coupled_output` n'est substituée aux sorties
Blood pour ces contrôles. `_parse_coupled_output` ne se limite pas au format :
il valide et **filtre aussi les valeurs** (il remplace notamment des
contraintes et énergies béton, les énergies globales, réactions et résidus
par ses recalculs) ; son résultat est donc ignoré pour les critères stricts.
Tout rejet de `_parse_coupled_output` ou du parseur brut est enveloppé en
`RunError` et classé en catégorie `solver` dans le rapport d'exécution.

Deux planchers absolus, et eux seuls, ont été resserrés avant tout essai :
`stress_abs_Pa` passe de `1e-3` à `1e-6 Pa` et `energy_abs_J` passe de
`1e-9` à `1e-12 J` ; tous les autres critères actuels sont conservés. La
justification a été fixée avant mesure : `_parse_coupled_output` accepte les
mutations relatives jusqu'à `1e-8` sur les contraintes et les énergies
(et `1e-7` sur certains résidus). Avec les anciens planchers, une mutation
brute de petites quantités restant sous `1e-8` relatif pouvait passer à la
fois chez `pilot.py` et dans notre contrôle absolu, par exemple une contrainte
transverse quasi nulle (échelle pilote `E_c |epsilon|` d'environ `3e5 Pa`,
soit une tolérance relative `1e-8` d'environ `3e-3 Pa`) ou une
énergie élémentaire/globale de `0,016` à `0,063 J` (tolérance pilote
`1,6e-10` à `6,3e-10 J`). Les nouveaux planchers `1e-6 Pa` et `1e-12 J`
rendent les contrôles bruts stricts pour ces petites quantités tout en
gardant la tolérance relative `1e-9` ; aucun seuil n'est relâché.

| Catégorie | Critère | Valeur | Justification |
| --- | --- | --- | --- |
| géométrie | convexité, aire, comptes, orientation | `1e-12` rel / `1e-12 m²` | aire analytique du trapèze `0,104 m²` et du rectangle `0,128 m²` ; maillage conforme et emboîté vérifié élément par élément |
| géométrie | nœud hors barre | `> 1e-9 m` | évite toute confusion sommet/barre ; minimum observé `3,17e-3 m` |
| partition | longueur totale, continuité | `1e-12` rel | la somme des segments doit égaler `L = 0,80 m` sans trou ni recouvrement |
| formulation | épaisseur nette uniforme | `1e-12` rel | une seule épaisseur pour tous les T3 ; volume brut conservé |
| déplacement affine | `u_x`, `u_y`, déformations | `1e-12` rel / `1e-14 m` | pas de Newton Blood `COUPLED_STEP_REL = 1e-14 * max(|u_bar|,1 m)` avec deux polissages |
| non-affinité trapèze | écart énergétique relatif des déformations | `>= 1e-4` | un champ affine donne zéro à l'arrondi près ; la pente des bords impose un écart d'ordre `1e-2` |
| non-affinité rectangle | même écart | `<= 1e-7` | le champ affine exact est reproduit par T3 à l'arrondi près |
| équilibre | résidu libre recalculé, brut et indépendant | `<= max(1e-8 N, 1e-10 * max(|R|,1 N))` | Blood s'arrête à `COUPLED_RESIDUAL_REL = 1e-12` ; marge de 100 pour l'arrondi de sortie |
| équilibre | réactions et bilan global bruts | `1e-9` rel / `1e-8 N` | somme des forces et moment nuls par auto-équilibre des éléments |
| cohérence | déformations/efforts bruts vs recalcul indépendant | `1e-9` rel / `1e-12` déformation, `1e-6 Pa` contrainte, `1e-8 N` force | recalcul depuis les déplacements nodaux bruts ; planchers dimensionnels |
| travail | `W_ext = U` (pas de dissipation) | `1e-8` rel / `1e-9 J` | élasticité linéaire ; travail trapézoïdal aux DDL pilotés, forces et énergie brutes |
| énergies | énergies stockées, densités et globales brutes | `1e-9` rel / `1e-12 J` (densité `1e-9 J/m³`) | somme des énergies élémentaires et des segments ; valeurs brutes comparées au recalcul |
| absence de plasticité | `damage`, `kappa`, `alpha`, `eps_p`, dissipations | `1e-12` (état), `1e-12 J` (énergies globales), `1e-9 J/m³` (densités) | loi béton `elastic` impose `damage = kappa = 0` par construction ; maintien de l'acier sous `f_y/E_s` vérifié (déformation nominale `u_bar/L = 5e-5` ; maximum rectangle `5e-5`, trapèze acier `5,994e-5` soit ~2,5 % de `f_y/E_s = 2,381e-3`), plasticité non exercée ; voir [notice](RESULTATS.md) et [preuve](PROOF.json) |
| décroissance | `U(L1) <= U(L0)`, `U(L2) <= U(L1)` | tolérance `1e-9` rel / `1e-9 J` | espaces emboîtés sous déplacement imposé identique |
| décroissance | baisse totale `U(L0) - U(L2)` | `>= 1e-8 J` | exclut une égalité numérique accidentelle |
| identité d'énergie | `|2(E_coarse - E_fine) - I|` | `<= max(1e-9 J, 1e-6 * max(|Q|,|I|))` | identité de Galerkin sur espaces emboîtés ; marge sur les arrondis et la résolution |
| contrôle rectangle | énergie identique aux trois niveaux | `1e-8` rel / `1e-9 J` | champ affine exact indépendant du maillage |

L'identité comparée est, pour une paire emboîtée `(H, h)` et un déplacement
imposé commun :

`2 (E_H - E_h) = I_c + I_s`

où `I_c = integral_Omega delta_eps^T D_c delta_eps t_net dA` sur les
triangles fins (chaque triangle fin est contenu dans son ancêtre grossier) et
`I_s = integral_0^L E_s A_s (delta_eps_xx)^2 dx` sur la partition commune des
segments de barre, avec `delta_eps = eps_fin - eps_grossier`. `I_c` et `I_s`
sont recalculés indépendamment depuis les déplacements nodaux bruts et les
constantes matérielles, sans lire les énergies Blood. `E_H` et `E_h` sont les
énergies stockées globales **brutes** Blood ; l'égalité n'est donc pas une
preuve autonome de l'exactitude des énergies Blood ni une preuve de
convergence : elle vérifie la cohérence entre l'énergie Blood et une intégrale
indépendante sur le maillage emboîté. Les paires `(L0,L1)`, `(L1,L2)` et
`(L0,L2)` sont contrôlées.

## 3. Ce qui est vérifié et comment

- **Géométrie** : convexité, orientation, aires, nœuds intérieurs au domaine,
  unicité, absence de nœud sur la barre, emboîtement par quatre enfants par
  triangle, comptes `21/65/225` et `T <= 2N`, degrés de liberté libres.
- **Partition acier** : `pilot.partition_bar` sur chaque niveau ; segments
  positifs, ordonnés, sans trou ni recouvrement, de `x = 0` à `x = L`, sur
  `y = 0,00317 m`, chacun contenu dans son triangle propriétaire, longueur
  totale égale à `L`.
- **Champs couplés bruts** : `nonaffine.py` formate le modèle avec
  `pilot.format_coupled_model`, lit la sortie brute du binaire, appelle
  `pilot._parse_coupled_output` pour valider le format et ses filtres de
  valeurs mais **jette son résultat**, puis construit le payload de tous les
  critères numériques avec `parse_raw_coupled_stdout` (lignes `concrete`,
  `steel`, `node`, `global` avant réécriture). Un rejet de
  `_parse_coupled_output` ou du parseur brut est une erreur `RunError` de
  catégorie `solver` (les erreurs d'évaluation après parseur sont
  `validation`, les refus de préflight `preflight`, les signaux `signal`,
  timeouts `timeout`, survivants de groupe `cleanup`). Le recalcul élastique
  indépendant compare déformations, contraintes planes, efforts nodaux
  béton/acier, résidus, réactions, volumes, énergies et travail à ces valeurs
  brutes. `tie2d_adapter.py` n'est pas utilisé.
- **Contrôle affine rectangulaire** : déplacements, déformations,
  contraintes, réactions et énergie comparés aux expressions analytiques
  ci-dessus aux trois niveaux.
- **Non-affinité** : écart relatif en norme énergétique des déformations T3
  par rapport à leur moyenne d'aire ; nul pour le rectangle affine, supérieur
  au seuil sur le trapèze.
- **Équilibre, résidu, travail, énergies, absence de plasticité** : recalcul
  libre des forces nodales, bilan global forces/moment sur valeurs brutes,
  résidu libre brut et indépendant, travail trapézoïdal aux DDL pilotés avec
  forces brutes, égalité au stockage brut, tous les segments en régime
  élastique avec déformations plastiques et dissipations nulles. Pour le béton,
  la loi `elastic` impose `damage = kappa = 0` par construction ; le maintien de
  l'acier sous le seuil est vérifié et la plasticité n'est pas exercée (aucun
  essai plastique).
- **Décroissance et identité d'énergie** : contrôle global des trois énergies
  brutes stockées et comparaison des trois paires à l'intégrale indépendante.
- **Limites** : maillage non structuré après subdivision par milieux (les
  nœuds créés ne coïncident pas avec une grille tensorielle) ; concentrations
  aux extrémités de barre et aux coins/bords inclinés non résolues ; aucun
  ordre de convergence ni extrapolation ; validité limitée à l'élasticité
  linéaire à adhérence parfaite, sans glissement ni endommagement.

## 4. Gardes d'exécution futures — dépendance explicite et SHA

Le module de garde `reinforced/validation/tie2d_refinement/preflight.py` est
désormais intégré sur `main` (restauré par `af585a6`) et n'est pas recopié
dans ce lot. Le SHA-256 attendu du fichier adjacent est
`a0af5e69a4736e632adcfdc0073e8cb145adc7e6631c8257e7aba3e5251da38f`
(constante `GUARD_PREFLIGHT_SHA256`) ; `_load_guards` lit le fichier adjacent,
refuse tout fichier absent, modifié ou incomplet, et ne dépend d'aucun objet
Git particulier. Le plan `--dry-run` ne charge pas ce module et n'ouvre aucun
verrou ; le budget mémoire du plan reprend la formule documentée
`base + 2 matrices denses f64 + marge éléments + enregistrements du parseur`,
doublée plus réserve, avec plancher de `4 GiB`. Pour `L2` : 431 DDL libres,
384 T3, 1 314 enregistrements de sortie, budget estimé `404,28 MiB`, sous le
plancher de `4 GiB`.

Une exécution réelle future (`--execute`) **exige explicitement** le module
adjacent `reinforced/validation/tie2d_refinement/preflight.py` (version de
`main` `af585a6`, SHA ci-dessus). Elle appelle réellement
`estimate_required_bytes` du module chargé et utilise son `required_bytes`
pour `preflight_memory` (hôte et tous les ancêtres cgroup v2, seuil `4 GiB`,
swap exclu), avec ses `HeavyLock`
(flock exclusif non bloquant sur son chemin de verrou) et sa constante
`MIN_AVAILABLE_BYTES`. Le fichier de sortie est réservé en exclusif
(`O_CREAT | O_EXCL`) sous verrou avant le premier cas ; le rapport est réécrit
atomiquement après chaque cas. Le SHA-256 et la taille du binaire sont
enregistrés avant verrou, revérifiés sous verrou, avant chaque cas, et le SHA
est encore contrôlé immédiatement avant le lancement ; toute variation refuse
la campagne.

Pour chaque cas, la préparation (construction du modèle, formatage du texte
d'entrée, écriture du fichier d'entrée, SHA-256 des octets d'entrée) est
terminée **avant** l'appel au contrôle bloquant `preflight_memory`, qui est
lui-même appelé immédiatement avant `Popen`. Le rapport contient la provenance
SHA-256 de `pilot.py`, de `nonaffine.py`, de l'entrée du cas, l'état Git
(commit, branche, propreté, empreinte du statut porcelain), le SHA du module
de garde chargé, les SHA-256 des octets bruts de `stdout`/`stderr` calculés
avant décodage, et la sortie brute complète même en cas de succès.

**Processus, signaux et verrou.** Chaque binaire est lancé avec
`subprocess.Popen(..., start_new_session=True)` dans un groupe de processus
privé. Les handlers `SIGINT`/`SIGTERM`/`SIGHUP` sont installés pour toute la
campagne (`SignalState`) et **mémorisent sans lever** ; aucun masquage de
signaux n'est appliqué autour de `Popen` (le masque bloquant hérité rendrait
`SIGTERM` inopérant chez le solveur). Si le masque hérité du pilote bloque
déjà `SIGTERM`, `SIGINT` ou `SIGHUP`, le lancement est refusé avant `Popen`
avec une `RunError` ; sinon l'enfant hérite d'un masque débloqué et reçoit
réellement `SIGTERM` avant toute escalade. Le drapeau des signaux est examiné
par intervalles bornés (`selectors`, pas de `communicate` bloquant) pendant la
lecture des tubes. En cas de délai dépassé ou de signal, le groupe privé
reçoit `SIGTERM`, attend une grâce courte, puis `SIGKILL` seulement si le
groupe est encore observé vivant, les tubes sont vidés de façon bornée et la
récolte du chef est bornée (`proc.wait(timeout=...)`, y compris après
`SIGKILL`) ; si le chef n'est toujours pas récoltable, l'attente est bornée et
`ProcessGroupSurvivalError` est levée avec les preuves brutes et leurs SHA.
Un `killpg` n'est pas émis sur un groupe déjà disparu après récolte du chef.
Un deuxième signal pendant le nettoyage est seulement
mémorisé et n'interrompt pas le nettoyage. Le
verrou exclusif n'est libéré qu'après confirmation de la disparition du
groupe privé (`killpg(..., 0)`). Si le groupe survit simulément ou réellement,
`ProcessGroupSurvivalError` est propagée sans être avalée, le rapport partiel
est écrit, et le verrou reste volontairement tenu (`release_lock = False`,
référence conservée dans `_STRANDED_LOCKS`) : aucune exception de nettoyage
n'est ignorée pour libérer le verrou.

**Durée du flock et transmission du descripteur.** Le descripteur du fichier
de verrou déjà détenu est transmis au solveur par
`subprocess.Popen(..., pass_fds=(lock_fd,))` ; le solveur hérite ainsi de la
même description de fichier verrouillée. La libération côté pilote privilégie
la fermeture du descripteur parent (`_close_lock_parent_fd`) **sans**
`flock(LOCK_UN)` sur la description partagée : tant qu'un processus héritier
vit, le verrou reste tenu, y compris après la mort forcée du seul pilote. Le
verrou n'est libéré qu'après disparition confirmée du groupe privé (ou par la
fermeture du dernier descripteur hérité). Limites documentées : si
l'enveloppe externe ferme volontairement les descripteurs hérités, tue le
groupe/session entier ou si le solveur ferme lui-même le descripteur hérité,
le verrou peut être libéré avant la fin du calcul ; après la mort du pilote,
aucun mécanisme ne garantit un timeout ou l'arrêt du solveur héritier, qui
poursuit sa durée autonome jusqu'à sa propre sortie.

**Arrêt et rapport partiel.** La campagne s'arrête au premier critère échoué,
refus de préflight, erreur solveur, erreur de validation/évaluation, timeout
ou signal (y compris hors solveur) ; le cas courant et `complete = false` sont
écrits atomiquement puis la campagne sort, sans continuer les cas suivants.
Le rapport partiel conserve le préflight (rapport ou erreur), la sortie brute
du cas courant, son SHA-256 sur octets avant décodage, le SHA-256 de l'entrée
et le motif d'arrêt.

## 5. Commandes et tests hors ligne

Créer d'abord un répertoire temporaire privé neuf sous le worktree et passer
son chemin à `TMPDIR` (ne pas utiliser de répertoire partagé). Les tests
n'utilisent que ce `TMPDIR`, des payloads synthétiques produits par un petit
solveur élastique Python indépendant dans le fichier de test, un faux binaire
exécutable, et un faux verrou `flock` sur un chemin temporaire privé. Aucun
signal réel n'est envoyé au processus parent ou à un groupe partagé ; les
tests de signaux appellent directement le handler mémorisant ou le faux enfant
isolé créé par le test.

```sh
TMPDIR=<tmp-privé-sous-worktree> \
python3 -m unittest discover -s reinforced/validation/tie2d_nonaffine -v

python3 -I reinforced/validation/tie2d_nonaffine/nonaffine.py --dry-run
# Exécution future seulement après intégration de preflight.py (main af585a6) :
# python3 -I reinforced/validation/tie2d_nonaffine/nonaffine.py \
#   --execute --binary reinforced/build/reinforced --out <rapport-hors-dépôt>
```

`test_nonaffine.py` (35 tests, environ 24 s, sans Blood ni compilation) couvre
les comptes et l'emboîtement, la géométrie convexe et la diagonale fixe, la
partition acier, l'épaisseur uniforme, les appuis, les six payloads positifs
et les métriques de non-affinité, la décroissance et l'identité d'énergie,
puis des mutations rejetées : schéma/NaN/infini/booléen, géométrie, partition,
champ affine perturbé ou non affine, non-affinité annulée, résidu/réactions/
forces/contraintes faussés, énergies/travail, endommagement et plasticité
acier, énergie croissante ou identité faussée, cas manquant ou en échec. Les
mutations de texte brut restent entre les tolérances plus larges de
`pilot._parse_coupled_output` (`1e-8`/`1e-7`) et les critères stricts des
champs bruts (`concrete`, `steel`, `node`, `global`) ; la sortie brute et son
SHA sont conservés même en succès et en échec d'évaluation. Les tests
d'exécution avec faux binaire couvrent la préparation avant préflight, le
contrôle bloquant juste avant `Popen`, `estimate_required_bytes` appelé, le
faux verrou, la sortie exclusive, le blocage du deuxième cas avec conservation
du premier, l'arrêt au premier critère échoué, timeout avec descendants tués,
masque hérité débloqué chez l'enfant factice et réception réelle de `SIGTERM`
avant escalade, refus de lancement si le masque hérité bloque déjà un signal,
absence de `killpg(SIGKILL)` après récolte du chef sur groupe disparu, chef
factice non récoltable (attente bornée, `ProcessGroupSurvivalError` avec
preuves brutes/SHA, rapport partiel et verrou tenu), signal avant retour
`Popen`, double signal pendant nettoyage, signal hors solveur, survie simulée
gardant le verrou, et le chargement du `preflight.py` adjacent vérifié par
SHA dans une copie privée sans `.git` (fichier issu de `af585a6`, sans le
committer ; SHA vérifié, estimation conforme, altération refusée). Un test en
sous-processus factices jetables envoie de vrais
`SIGTERM`/`SIGINT`/`SIGHUP` au seul pilote factice isolé (handle direct), tue
seulement le pilote factice par `SIGKILL` avec un solveur factice à durée
autonome courte, et vérifie par un processus indépendant que le flock privé
reste refusé jusqu'à la fin du dernier détenteur (descripteur hérité) puis
devient acquérable ; aucun signal n'est envoyé au processus de test, à un PID
découvert, à un groupe partagé ou à un tiers, et le verrou factice reste dans
un `TMPDIR` privé sous le worktree.
