# Validation de la barre EF élastoplastique en série

Étude reproductible de la barre 1D en série résolue par le vrai exécutable
Blood `plastic chain`. Les références sont fermées et indépendantes :
retour élastoplastique uniaxial et équilibre de série calculés en arithmétique
rationnelle exacte (`fractions.Fraction`), travail intégré par segments
linéaires aux seuils exacts. Aucun second moteur n'est utilisé ; Python reste
limité à la bibliothèque standard et le calcul EF est fait par le binaire.

## Modèle et références fermées

Deux éléments en série relient le nœud gauche fixe au nœud droit dont le
déplacement `D` est imposé. Pour chaque élément de longueur `L`, section `A`,
module `E`, limite initiale `Y` et écrouissage `H > 0`, l'état validé porte la
déformation plastique signée `p`, la déformation plastique cumulée `alpha` et
la limite courante `Y + H alpha`. À un pas donné, le retour élastoplastique
fournit la contrainte `sigma` et la déformation `epsilon = p + sigma / E`.
L'équilibre de série impose le même effort `N = A sigma` dans les deux
éléments ; la référence parcourt les neuf combinaisons de régimes élastique,
plastique positif et plastique négatif, résout `N` exactement par
`D = L_1 epsilon_1 + L_2 epsilon_2`, puis ne retient que la combinaison
cohérente avec les seuils. L'énergie stockée vaut
`L A (sigma^2 / (2 E) + H alpha^2 / 2)`, la dissipation incrémentale
`L A Y dgamma` et la dissipation cumulée `L A Y alpha`.

Le travail est intégré séparément par la règle du trapèze entre les points où
un effort critique `± A_i (Y_i + H_i alpha_i)` est franchi ; ces points sont
ramenés au déplacement correspondant par la relation de série. L'identité
rationnelle exacte `travail segmenté = énergie stockée + dissipation cumulée`
et l'identité incrémentale sont vérifiées à chaque pas. Le trapèze direct entre
les deux extrémités d'un pas est calculé en parallèle : il coïncide avec le
travail segmenté quand aucun seuil n'est franchi à l'intérieur du pas, et s'en
écarte sinon. C'est la distinction demandée pour le trajet grossier.

## Cas étudiés

| Cas | Barre et chargement | Objet |
| --- | --- | --- |
| `cycle_reference` | Deux éléments `L=1 m`, `A=1e-4 m²`, `E=200 GPa`, `H=20 GPa` ; gauche `Y=200 MPa`, droite `Y=400 MPa` ; `D` en mm `[0, 2, 4.4, 2, -0.4, -2.8, 0]` | Cycle à sept pas, seuils de pente aux sommets |
| `cycle_reference_grossier` | Même barre, `D` en mm `[0, 4.4, -2.8, 0]` | Extrema seuls ; trapèze direct faux aux traversées de seuil |
| `cycle_deux_sections` | Gauche `L=0.5 m`, `A=1e-4 m²`, `E=200 GPa`, `Y=200 MPa`, `H=20 GPa` ; droite `L=1.5 m`, `A=2e-4 m²`, `E=100 GPa`, `Y=150 MPa`, `H=10 GPa` ; `D` en µm `[0, 2000, 5500, 7700, 4500, 1300, -3100, 500]` | Cycle à huit pas, deux sections et deux seuils |
| `cycle_deux_sections_permute` | Même barre avec les deux éléments permutés | Effort et travail inchangés, déplacement intérieur complémentaire |
| `cycle_reference_subdivise` | Chaque branche de `cycle_reference` coupée en deux | Les sommets pairs retrouvent le cycle |
| `cycle_deux_sections_subdivise` | Chaque branche de `cycle_deux_sections` coupée en deux | Les sommets pairs retrouvent le cycle à deux sections |
| `extrema_subdivise` | Chaque branche du trajet grossier coupée en quatre | Les sommets retrouvent le cycle ; certains sous-pas traversent encore un seuil |

Chaque cas détaillé enregistre aux sommets les réactions, les déplacements des
nœuds, l'équilibre nodal, les régimes, les déformations et contraintes des
éléments, la raideur tangente série, les énergies, la dissipation et les deux
formes de travail, pour le moteur et pour la référence exacte.

Le raffinement spatial divise chaque segment de `cycle_reference` et de
`cycle_deux_sections` en `2, 3, 4, 8, 16, 32, 64` et `128` éléments uniformes,
soit de 4 à 256 éléments au total. Les grandeurs attendues sont déduites de la
référence exacte à deux éléments : déplacements linéaires par segment, mêmes
déformation, contrainte, `eps_p`, `alpha`, limite, tangente et effort dans
chaque sous-élément, énergies et dissipations divisées par le nombre de
sous-éléments. Les résultats par pas sont conservés sous forme de résumés
d'erreurs normalisées, d'équilibre et de convergence Newton.

## Mise en œuvre et données

`measure.py` construit le modèle texte, appelle `plastic/build/plastic chain`
par `subprocess`, lit strictement les enregistrements `step`, `node` et
`element`, puis compare chaque pas aux fractions exactes. Les échelles de
normalisation sont propres à chaque cas : effort maximal en N, déplacement et
position maximaux en m, déformation maximale, contrainte maximale en Pa,
tangente d'élément et raideur série maximales, énergie maximale en J. Les
seuils sont `1e-12` pour les écarts normalisés, `1e-9` pour le résidu Newton
normalisé par l'échelle d'effort, `60` itérations maximales et zéro discordance
de régime hors seuil exact de plasticité.

`results.json` est le rapport complet, sans horodatage : sept cas détaillés
(68 pas), seize cas de raffinement (de 4 à 256 éléments), les résumés, les
seuils, les issues, les empreintes et le verdict. La rubrique `provenance`
donne les sources Blood relatives (workspace et sources du paquet), leur
empreinte SHA-256, le chemin relatif et l'empreinte SHA-256 du binaire exécuté,
la version Blood, la version Python et les commandes de reproduction.

Pour chaque pas raffiné, le rapport conserve les indices des éléments
plastiques (à partir de zéro), les modules tangents et la raideur série.
Une discordance de régime ne peut donner une simple alerte que sur un
élément élastique exactement à sa limite dans la référence. Chaque module
doit correspondre au régime déclaré. Le contrôle recalcule la raideur
série par somme des souplesses, les deux écarts de tangente, le numéro du
pas et le déplacement de référence à l’interface. Une incohérence sur ces
valeurs fait échouer la validation, même si un autre élément atteint son seuil.

## Commandes

Pour une relecture sans calcul, consulter le verdict et les écarts dans
[le rapport archivé](results.json). Les commandes de la rubrique
`provenance` décrivent la mesure d’origine.

Pour un rejeu depuis la racine du dépôt, écrire le nouveau rapport dans
un répertoire temporaire. Les tests relancent aussi le binaire et comparent
les mesures au rapport archivé.

```sh
make -C plastic plastic
out=$(mktemp -d) || exit 1
python3 -I plastic/chain_validation/measure.py --json "$out/results.json"
python3 -m unittest discover -s plastic/chain_validation -v
```

Le rapport Linux du 27 décembre 2026 indique `verdict = "PASS"`,
`passed = true`, sans alerte ni échec. Les 18 tests passent. Le code de sortie
de `measure.py` est 1 si une vérification de cohérence échoue. Contrôler aussi
le verdict, car une alerte de régime peut être enregistrée sans échec structurel.

## Résultats mesurés

Les deux cycles et leurs variantes retrouvent les références fermées à
`7.276e-16` près au maximum en résidu Newton normalisé et `4.819e-16` au
maximum pour les écarts normalisés détaillés (effort, réaction, déplacement,
équilibre, énergie, travail, états d'élément). Itérations Newton : 1 à 4 pour
les cas détaillés, 1 à 7 pour l'ensemble avec raffinement ; tous les résidus
normalisés restent sous `1.851e-13`, très loin du seuil `1e-9`.

Cycle de référence à sept pas : `u_mid` en mm
`[0, 1, 3.2, 2, 0.8, -1.4, 0]`, effort en kN `[0, 20, 24, 0, -24, -28, 0]`,
énergie stockée en J `[0, 20, 32.8, 4, 32.8, 55.2, 16]`, dissipation cumulée
en J `[0, 0, 40, 40, 40, 80, 80]`. La raideur tangente vaut exactement
`10 000 000 N/m` en élasticité et `5 000 000/3 N/m` en charge plastique. Le
travail trapézoïdal direct égale stockée plus dissipation à chaque sommet ;
au retour final, `16 + 80 = 96 J`.

Trajet grossier : les sommets retrouvent les mêmes états que le cycle de
référence, mais le trapèze direct entre extrémités sous-estime le travail aux
deux traversées de seuil. Premier pas `0 -> 4.4 mm` : `52.8 J` en trapèze
direct contre `72.8 J` en segments exacts, écart `-20 J`. Deuxième pas
`4.4 -> -2.8 mm` : `14.4 J` contre `62.4 J`, écart `-48 J`. Au retour final,
le trapèze direct cumulé vaut `28 J` contre `96 J` pour le travail segmenté
et pour `énergie stockée + dissipation`. Le trajet `extrema_subdivise` réduit
l'écart incrémental maximal à `3 J` sans l'annuler, car certains sous-pas
franchissent encore un seuil ; ses sommets restent exacts.

Cycle à deux sections : effort en kN `[0, 20, 30, 32, 0, -32, -36, 0]`,
déplacement intérieur en µm `[0, 500, 3250, 3800, 3000, 2200, 1100, 2000]`.
La gauche plastifie au pas 3, la droite au pas 4, puis les deux atteignent
ensemble le seuil inverse à `-32 kN` au pas 6 et plastifient en compression au
pas 7. Au sommet final : `45.5 J` stockés, `215 J` dissipés, `260.5 J` de
travail, identiques en trapèze direct et en segments exacts. Après permutation
des éléments, effort et travail sont inchangés et le déplacement intérieur en
µm devient `[0, 1500, 2250, 3900, 1500, -900, -4200, -1500]`, différence des
deux listes. Le cycle à deux sections subdivisé conserve aussi ses sommets
avec un écart de travail trapézoïdal maximal de `5.7e-14 J`.

Subdivision du chemin : les invariants d'état, d'effort, de déplacement,
d'énergie et de tangente aux sommets sont conservés à `3.3e-16` près
normalisé, sans discordance de régime. Le travail trapézoïdal dépend en
revanche du découpage du trajet : il reste exact pour les cycles subdivisés
dont les sommets incluent les seuils, et garde un écart de `3.75 J` sur
`extrema_subdivise`.

Le raffinement jusqu’à 256 éléments vérifie l’invariance d’une solution
affine par section. Il ne donne pas un ordre de convergence spatiale.
Sur les seize raffinements, les écarts normalisés maximaux sont de
`4.450e-15` pour le déplacement nodal, `1.785e-13` pour l’effort,
`4.282e-15` pour l’énergie stockée et `3.574e-15` pour la dissipation.
Le résidu Newton normalisé atteint `1.851e-13` pour une limite de `1e-9`.
L’écart d’effort reste sous la limite de `1e-12`.

## Régime au seuil et limites

Une première exécution a révélé 23 pas de raffinement où la déformation
calculée franchissait de très peu le seuil. La référence exacte retient la
branche élastique à la limite. Le choix de la branche plastique modifiait
la raideur série jusqu’à un écart normalisé de 0,849. Le moteur réévalue
désormais l’état au seuil dans la bande d’arrondi décrite dans
[le modèle de barre](../CHAIN.md). Son plafond dépend de la déformation
élastique limite et du nombre d’éléments. Les dépassements à l’intérieur
de cette bande restent indiscernables de l’arrondi. Après correction, les
régimes concordent à tous les pas mesurés et l’écart normalisé maximal de
raideur série est de `2.422e-15`.

Autres limites : barre 1D en petite déformation, écrouissage isotrope linéaire
avec `H > 0` dans la référence fermée, chargement par déplacement imposé au
seul nœud droit, sans effort intérieur ni charge répartie ; le travail
trapézoïdal direct n'est exact que si chaque pas reste sur une branche affine,
ce que l'étude distingue explicitement ; les essais s'arrêtent à 256 éléments
et n'extrapolent pas au-delà. Aucun calcul Cast3M, aucun second moteur, aucune
machine virtuelle ni lancement différé n'ont été utilisés.

## Tests et falsifications

`test_validation.py` contient 18 tests : références rationnelles exactes des
deux cycles, des extrêmes, des permutations et des subdivisions ; preuves du
travail trapézoïdal faux sur le trajet grossier ; exécution réelle,
déterminisme, valeurs finales, intégrité de `results.json` et de sa provenance ;
tests de falsification des métadonnées, des pas détaillés du moteur ou de
la référence, des métriques détaillées, des résumés, des raffinements, des
issues, des seuils et des empreintes ; contrôle d'absence de chemin privé ou
de référence au document de travail dans les quatre livrables.
