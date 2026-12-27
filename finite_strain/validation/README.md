# Travail et énergie à grandes déformations

Depuis la racine du dépôt, exécuter

```sh
make -C finite_strain finite_strain
python3 -I finite_strain/validation/work.py --json /tmp/finite-work.json
python3 -I -m unittest discover -s finite_strain/validation
```

Trois éléments en série reprennent la géométrie de l'exemple hétérogène.
Deux rampes indépendantes vont de zéro à −10 MN et de zéro à +20 MN.
Pour chaque effort de référence N, on calcule le déplacement à imposer
au solveur Blood. Avec R = EA par élément, la loi inversée donne
F = exp(asinh(N/R)). Chaque élément contribue au déplacement de bout
par L(F − 1), à la souplesse par LF/√(N² + R²) et à l'énergie par
L[NF − R asinh(N/R)]/2. La raideur globale est l'inverse de la somme des
souplesses. Le solveur reçoit uniquement les déplacements et les données
des sections. On contrôle les forces, la réaction, le résidu, les positions
relatives, les allongements, la tangente globale et l'énergie.

Le diagnostic de travail cumule les trapèzes dans le plan déplacement-effort.
On le recalcule à partir des forces de sortie et on compare le travail final
à l'énergie exacte. On double le nombre d'intervalles uniformes en effort de
4 à 256. L'ordre observé est le logarithme en base deux du rapport des erreurs
relatives successives. Le seuil admis est de 1,95 à 2,05. Ce test porte sur
la quadrature du travail. Le maillage reste fixe et la loi est réversible.
Les états extrêmes sont des essais numériques de la loi 1D, sans prétention
de représenter le domaine élastique réel d'un métal.

Les écarts absolus admis sont de 10⁻¹⁰ m en déplacement et de 10⁻¹⁰ en
étirement, de 10⁻³ N sur les efforts et résidus, de 10⁻³ N/m sur la tangente
et de 10⁻³ J sur l'énergie et la reproduction de la somme des trapèzes.
Le rapport inclut les empreintes des sources et du binaire local.
