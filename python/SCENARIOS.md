# Du maillage au champ de résultats

Un ingénieur habitué à Gibiane peut garder la même organisation du calcul.
Le script Python nomme les objets et enchaîne les opérations. Les exécutables
Blood assemblent et résolvent les systèmes. Le tableau indique des usages
équivalents, sans traduction automatique des fichiers de commandes.

| Usage dans un scénario Gibiane | Opération dans Catory |
| --- | --- |
| Définir un maillage et ses contours | Créer un objet `Mesh` et nommer ses groupes de bord |
| Associer un modèle et des propriétés au domaine | Instancier `ThermalModel` ou `PlaneModel` sur ce maillage |
| Imposer une température, un déplacement ou un effort | Utiliser `temperature`, `fix`, `force` ou `traction` sur le support voulu |
| Assembler et résoudre | Appeler `solve()` ou `solve(direct=True)` pour changer de solveur |
| Exploiter les champs par support | Lire les températures et déplacements aux nœuds, les flux et contraintes par cellule |
| Examiner les bilans | Lire `energy` en thermique et `equilibrium` en mécanique |
| Évaluer un point matériel plastique uniaxial | Créer un `PlasticMaterial` et appeler `history(strains)` |

## Importer un maillage Gmsh

`catory.read_gmsh(path)` lit un fichier `.msh` ASCII Gmsh 2.2 ou 4.1 et renvoie
`(mesh, cell_groups)`. Le maillage est un `catory.Mesh` avec ses groupes de bord ;
les groupes de cellules sont des `catory.CellGroup` liés à ce maillage, prêts
pour `assign_material`. Les noms viennent de `$PhysicalNames` s'il est présent,
sinon des tags physiques numériques. Les courbes (dim 1) donnent les groupes de
bord en 2D, les surfaces (dim 2) les groupes de cellules en 2D et les groupes de
bord en 3D, les volumes (dim 3) les groupes de cellules en 3D.

```python
import catory

mesh, cell_groups = catory.read_gmsh("plaque.msh")
plane = catory.PlaneModel(mesh, young=200e9, poisson=0.0, thickness=1.0)
plane.assign_material(cell_groups["stiff"],
                      catory.Material(young=200e9, poisson=0.0))
plane.assign_material(cell_groups["soft"],
                      catory.Material(young=100e9, poisson=0.0))
plane.fix("left", ux=0.0)
plane.fix(0, uy=0.0)
plane.traction("right", tx=100e6)
result = plane.solve()
result.write_vtu("plaque.vtu")
```

L'[exemple](examples/gmsh_plate.py) lit le maillage de démonstration
`python/tests/data/series_2d_v41.msh`, résout la traction uniaxiale à deux
matériaux en série et écrit le VTU. Depuis la racine du dépôt :

```sh
PYTHONPATH=python python3 python/examples/gmsh_plate.py plaque.vtu
```

Limites : format ASCII seul, éléments linéaires seuls (types 1, 2 et 4), pas de
nœuds paramétriques ni d'entités périodiques ; un nom partagé par un groupe de
bord et un groupe de cellules est refusé, et un groupe de cellules vide est
ignoré.

## Grandes déformations planes hyperélastiques

`PlaneModel(..., hyperelastic=True)` sélectionne le chemin T3 néo-hookéen
compressible en contraintes planes décrit dans [plane](../plane/README.md).
Il se combine avec les groupes et `assign_material`, mais refuse `plastic`,
ses surcharges par élément et l'expansion thermique (`ModelError` atomique).
Un seul calcul peut suivre plusieurs fractions ordonnées, y compris répétées :
chaque fraction expose dans `fraction_history` ses réactions, son énergie,
`min_J`, `max_J`, `min_thickness` et `max_thickness`, sans valeur inventée.
Les traces de Newton commencent à l'itération zéro et les diagnostics
manquants ou incohérents sont refusés.

```python
import catory

mesh = catory.rectangle(1.0, 0.5, 2, 2)
plane = catory.PlaneModel(
    mesh, young=1000.0, poisson=0.3, thickness=0.1,
    fractions=(0.5, 1.0, 0.5, 0.0, 1.0), hyperelastic=True)
plane.fix("xmin", ux=0.0)
plane.fix(0, uy=0.0)
plane.fix("xmax", ux=0.3)
result = plane.solve()
for record in result.fraction_history:
    print(record.fraction, record.sum_rx_N, record.energy_J,
          record.min_J, record.min_thickness)
result.write_vtu("bande.vtu")
```

L'[exemple](examples/hyperelastic_strip.py) fait ce cycle en un seul calcul
et écrit la courbe JSON et le VTU final ; `stress_Pa` porte alors la contrainte
de Cauchy plane et `displacement_m` le déplacement total depuis la géométrie
de référence :

```sh
PYTHONPATH=python python3 python/examples/hyperelastic_strip.py courbe.json bande.vtu
```

Limites : contraintes planes T3 seulement, sans couplage thermique, plastique,
endommagement, contact ni dynamique ; les extrêmes de J et d'étirement
d'épaisseur sont globaux par fraction, pas des champs par élément. Les grands
pas ou grandes rotations peuvent nécessiter des fractions explicites plus
fines.

## Échange ciblé avec un outil de post-traitement

Pour examiner le champ fourni par le calcul thermique, exécuter ce script
avec le paquet Python et le solveur thermique [installés](README.md#install).

```python
import catory

mesh = catory.rectangle(1.0, 0.1, nx=10, ny=2)
heat = catory.ThermalModel(mesh, conductivity=20.0, thickness=0.01,
                           temperature_unit="degC")
heat.temperature("xmin", 20.0)
heat.temperature("xmax", 70.0)
field = heat.solve()
field.write_vtu("plaque.vtu")
```

Dans ParaView, ouvrir `plaque.vtu` et choisir `temperature_degC` aux points.
À mi-longueur, la température attendue est 45 °C. Sur les triangles,
`heat_flux_W_m2` vaut (−1000, 0) dans le plan. Le signe négatif indique
un transfert vers la gauche. La section de 0,001 m² conduit donc 1 W.
Les deux bords horizontaux sont adiabatiques.

Le VTU transporte la géométrie, les connectivités et les champs. Conserver
aussi le script pour retrouver les groupes, les matériaux et les conditions
aux limites. Pour comparer à un autre calcul, vérifier les coordonnées,
la connectivité, le support du champ et ses unités avant de soustraire
des valeurs. Deux listes de même longueur peuvent suivre des ordres différents.
Catory ne lit pas les scripts Gibiane et ne reconstruit pas un modèle depuis
ce VTU.

## Point matériel plastique uniaxial

Le point matériel plastique uniaxial se pilote aussi depuis Python. Il ne crée
ni maillage ni système : le binaire Blood `plastic` calcule l'historique
constitutif d'une déformation totale imposée, avec écrouissage isotrope linéaire.
La [barre élastoplastique 1D](../plastic/CHAIN.md) utilise cette loi pour résoudre l’équilibre entre éléments.

```python
import catory

material = catory.PlasticMaterial(
    young_pa=210e9, initial_yield_pa=250e6, hardening_pa=2e9)
history = material.history([0.001, 0.002, 0.0015, 0.001])
for step in history:
    print(step.number, step.regime, step.stress_pa,
          step.accumulated_plastic_strain,
          step.cumulative_dissipation_j_m3)
```

Le [cycle complet](examples/plastic_cycle.py) trace aussi une
sauvegarde VTU d'un point final. La [validation](../plastic/validation/README.md)
détaille les références fermées, les écarts normalisés et les limites ; l'article
comporte une [section plastique](../article/catory.html#plastique). Pour
reproduire depuis la racine du dépôt :

```sh
make -C plastic plastic
PYTHONPATH=python python3 python/examples/plastic_cycle.py cycle.vtu
```

## Préchargement statique élastique puis dynamique

`DynamicBar.history_from_preload(preload, forces, dt_s)` transfère le
déplacement final d'un historique `ChainHistory` calculé par le binaire
`plastic chain` vers le binaire `dynamics`, avec une vitesse initiale nulle.
L'historique statique doit rester purement élastique à tous les pas : un état
plastique est refusé même si le dernier pas est élastique après décharge. La
`DynamicBar` doit avoir exactement les mêmes éléments dans le même ordre, avec
les mêmes longueurs, sections et modules `E` que la `PlasticChain` ; les masses
volumiques sont fournies séparément à `from_plastic_chain`. Les grandeurs
géométriques et élastiques sont comparées exactement.

```python
import catory

chain = catory.PlasticChain([
    catory.ChainElement(0.8, 1.2e-4,
                        catory.PlasticMaterial(210e9, 250e6, 2e9)),
    catory.ChainElement(1.1, 2.5e-4,
                        catory.PlasticMaterial(70e9, 120e6, 0.0)),
])
preload = chain.history([2.0e-4, 4.7e-4])      # déplacement final imposé
bar = catory.DynamicBar.from_plastic_chain(chain, [7800.0, 2700.0])

statique = preload.final_step
maintien = bar.history_from_preload(
    preload, [statique.force_n] * 3, dt_s=1.0e-4)
liberation = bar.history_from_preload(
    preload, [0.0] * 101, dt_s=2.0e-5)

energie = liberation.initial_step.elastic_energy_j
derive = max(abs(step.kinetic_energy_j + step.elastic_energy_j - energie)
             for step in liberation)
print(statique.force_n, maintien.final_step.nodes[-1].acceleration_m_s2,
      max(abs(step.external_work_j) for step in liberation), derive)
```

L'historique dynamique repart à `t = 0` : `forces[0]` est la force nodale
appliquée dès cet instant, ce n'est pas une rampe issue du chargement statique.
Appliquer la force statique finale maintient donc le préchargement au repos
(accélération résiduelle de l'ordre du bruit d'arrondi) et appliquer une force
nulle le libère sans travail extérieur ; l'énergie cinétique plus élastique
reste égale à l'énergie élastique initiale. Le travail extérieur redémarre à
zéro et le bilan énergétique dynamique inclut cette énergie initiale. La reprise
`liberation.resume(k)` réutilise les champs nodaux du pas `k` sans conserver
d'autre état.

Limites : modèle linéaire élastique 1D en petites déformations, sans
amortissement ni plasticité ; le préchargement doit être un vrai `ChainHistory`
élastique de même géométrie ordonnée, section et module `E`, sans transfert
d'écrouissage, de contrainte résiduelle plastique ni de déformation plastique.
Les conditions aux limites restent le nœud 0 fixe et une force nodale à
l'extrémité droite, avec un pas de temps constant et une vitesse initiale
toujours nulle. Les incompatibilités et entrées invalides lèvent `ModelError`
avant tout lancement de binaire.

## Deux calculs à partir de la même précharge

Le [scénario à trois modèles](examples/preload_branches.py) utilise la chaîne
précédente. Après la mise en tension, deux essais indépendants partent du
même déplacement de 0,47 mm. L'un libère la barre en vibration sans butée.
L'autre maintient l'effort, le double puis le retire en présence d'une butée
à 0,705 mm. Le script compare le champ initial de la dynamique avec le champ
statique au maintien, puis vérifie la conservation de l'énergie en vibration.

```sh
make -C plastic plastic && make -C contact contact && make -C dynamics dynamics
PYTHONPATH=python python3 python/examples/preload_branches.py butee.vtu
```

Le fichier `butee.vtu` montre le pas à charge double, butée fermée.
La précharge vaut 4 968,12 N. La butée se ferme à une fois et demie cette
force. À charge double, elle reprend donc 2 484,06 N. Le calcul de contact
[contrôle la précharge](CONTACT.md) puis résout chaque équilibre sous les
charges totales spécifiées. Seule la branche dynamique utilise les déplacements
comme condition initiale. Ce scénario ne traite pas les chocs.

## Substituer une loi hyperélastique à la plasticité

Pour isoler l'effet du choix de loi, garder les sections, les modules et
la suite des déplacements imposés. Construire les deux exécutables avec
`make -C plastic plastic && make -C finite_strain finite_strain`.

```python
import catory

chain = catory.PlasticChain([
    (0.5, 1e-4, catory.PlasticMaterial(200e9, 200e6, 20e9)),
    (1.5, 2e-4, catory.PlasticMaterial(100e9, 150e6, 10e9)),
])
plastic = chain.history([d * 1e-6 for d in (0, 2000, 5500, 7700, 4500, 1300, -3100, 500)])
bar = catory.FiniteStrainBar.from_plastic_chain(chain)
elastic = bar.history(plastic.displacements)
for p, e in zip(plastic, elastic):
    print(p.displacement_m, p.force_n, e.force_n)
```

Au retour à 0,5 mm, l'effort plastique est pratiquement nul. La barre
hyperélastique fournit encore 4 999,38 N. Elle repart de la configuration
de référence et rejoue les déplacements sans hériter des déformations
plastiques. La comparaison change à la fois la loi et la cinématique.
L'[exemple](examples/finite_strain.py) exporte le dernier état hyperélastique
avec `PYTHONPATH=python python3 python/examples/finite_strain.py barre.vtu`.
Les [limites de la loi](FINITE_STRAIN.md) précisent les mesures de contrainte.

## Comparer trois réponses sur une même barre

Une barre de 1 m et de section 100 mm² reçoit un déplacement de bout.
Le premier calcul donne l’historique à rejouer. Le deuxième garde la
géométrie et le module initial et utilise une loi hyperélastique. Le
troisième introduit au centre une interface cohésive de mode I. Chaque
calcul commence sur une barre intacte. Construire les trois exécutables
avec `make -C plastic plastic && make -C finite_strain finite_strain && make -C damage damage`.

```python
import catory

material = catory.PlasticMaterial(1e11, 250e6, 1e9)
chain = catory.PlasticChain([(0.5, 1e-4, material)] * 2)
base = chain.history([0, 110e-6, 555e-6, 0, 555e-6, 1150e-6, 0, 55e-6])
elastic = catory.FiniteStrainBar.from_plastic_chain(chain)
large = elastic.history(base.displacements)
joint = catory.CohesiveInterface(position_m=0.5, area_m2=1e-4,
    stiffness_pa_per_m=1e12, strength_pa=1e7, fracture_energy_j_m2=5000)
cracked = catory.CohesiveBar.from_finite_strain_bar(elastic, joint)
past = cracked.history(base.displacements[:4])
result = past.resume(base.displacements[4:])
for p, h, c in zip(base, large, result):
    print(p.displacement_m, p.force_n, h.force_n, c.force_n, c.damage)
print(result.final_step.cumulative_dissipation_j)
```

À la première décharge complète, la force est nulle mais l’interface
conserve un dommage de 100/101. La reprise rejoue le passé et retrouve
500 N à 555 µm. Après rupture, à 55 µm, les deux barres continues portent
environ 550 N. L’interface ouverte ne transmet plus de traction et a dissipé
0,5 J. La limite plastique du premier calcul n’est jamais franchie.
Pour visualiser le saut, utiliser l’[exemple VTU](examples/cohesive_bar.py)
et conserver les deux nœuds de même coordonnée initiale à l’interface.
La [notice de rupture](DAMAGE.md) détaille les unités et les limites.
