# Référence analytique de rupture en mode I

La barre de longueur 1 m et section 100 mm² a un module de 100 GPa.
Une interface centrale de même section oppose à l'ouverture une raideur
surfacique de 10¹² Pa/m jusqu'à 10 MPa. Sa traction décroît ensuite
linéairement jusqu'à zéro. L'énergie de rupture est de 5 000 J/m².

On exprime ici les longueurs en µm, les efforts en N et les énergies en µJ.
La barre seule a une raideur de 10 N/µm et l'interface intacte de 100 N/µm.
Sous l'effort maximal de 1 000 N, l'interface s'ouvre de 10 µm et les deux
tronçons s'allongent au total de 100 µm. L'aire du triangle de rupture
est de 500 000 µJ, ce qui fixe l'ouverture ultime à 1 000 µm.

La référence impose des points sur la courbe effort-déplacement de bout.
Le pic est donc (110, 1 000) et la rupture (1 000, 0). Les décharges et
recharges suivent la droite entre l'origine et le dernier maximum atteint.
À chaque état, on soustrait l'allongement des tronçons à la translation
de bout pour retrouver l'ouverture. La perte de raideur sécante fournit
le dommage. L'intégrale du travail par segments moins l'énergie récupérable
fournit la dissipation. Un second calcul vérifie celle-ci directement à
partir de l'ouverture maximale. Tous ces calculs utilisent des fractions.

Les dix trajets comprennent 2 065 états. Sept subdivisions de la même
histoire conservent les changements de pente. Deux trajets grossiers
omettent délibérément des transitions. Sur ces deux trajets, les trapèzes
entre les seuls états demandés donnent respectivement 0 et 0,07 J au lieu
de 0,5 J. Le cas médian vérifie notamment le dommage 100/101 pour une
ouverture de 505 µm. La référence décrit une interface fixe en traction.

Depuis la racine, exécuter `python3 -I -m unittest discover -s benchmarks/cohesive -p test_reference.py`
pour vérifier les identités analytiques indépendamment du solveur.

## Confrontation au moteur Blood

```sh
make -C damage check test
python3 -I benchmarks/cohesive/measure.py --json /tmp/cohesive.json
python3 -I -m unittest discover -s benchmarks/cohesive
```

Le calcul répète les dix trajets sur 2, 8 et 32 sections élastiques.
La commande vérifie 6 195 états et enregistre les maxima de chaque trajet,
les historiques courts et les empreintes des fichiers utilisés. Les limites
absolues sont 10⁻⁷ N, 10⁻¹³ m, 10⁻¹⁰ J et 10⁻¹⁰ sur le dommage. Le contrôle
porte sur les réactions, les efforts, les déplacements des deux faces,
l'ouverture, la perte de raideur, le travail et le bilan énergétique.
Les sections restent élastiques et l'interface reste au centre. Cette étude
ne mesure ni propagation spatiale ni ordre de convergence du maillage.
Pour tester les seules identités sans binaire, ajouter `-p test_reference.py`
à la commande de découverte des tests.

## Interface à l'intérieur d'une section

Le test complémentaire `test_heterogeneous.py` tire 32 barres de cinq
sections avec la graine 20261227. Chaque barre est calculée deux fois.
L'interface coupe d'abord une section en son milieu, puis le même modèle
est saisi avec deux demi-sections explicites. Les vingt états par calcul
incluent des compressions avant et après rupture. Le test part d'ouvertures
connues et de la souplesse de la barre pour construire les déplacements à
imposer. Il intègre le travail à chaque changement de pente et contrôle
aussi l'allongement propre de chaque section. Ces 1 280 états complémentaires
sont vérifiés par la suite de tests et ne figurent pas dans results.json.
