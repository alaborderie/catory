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
