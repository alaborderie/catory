# Béton armé (`catory.reinforced`)

Le module `catory.reinforced` expose depuis le paquet Python installé les quatre
parcours du binaire Blood `reinforced` :

- `solve` : tirant uniaxial 1D béton armé (béton Mazars en traction + acier
  élastoplastique à écrouissage isotrope linéaire, adhérence parfaite) ;
- `solve_bar` : barre d'acier rectiligne noyée dans un triangle 2D T3 ;
- `solve_bar_mesh` : partition et assemblage creux (COO) d'une barre d'acier
  rectiligne traversant un maillage 2D T3 conforme ;
- `solve_coupled_tie` : tirant couplé 2D en contraintes planes (membrane béton
  T3 élastique ou Mazars en traction + barre d'acier noyée).

Aucune physique n'est réimplémentée côté paquet : `catory.reinforced` réutilise
directement le pilote de référence (`catory._reinforced_pilot`, identique octet
pour octet à `reinforced/pilot.py`) pour la validation, le formatage des
fichiers texte, la partition géométrique et le contrôle strict des sorties.
Tout le calcul mécanique et constitutif s'exécute dans le binaire Blood
`reinforced`.

## Installation et découverte du binaire

Compiler le solveur `reinforced` dans le dépôt Catory, puis installer le paquet
Python (Python >= 3.9, bibliothèque standard seule) :

```sh
make -C reinforced reinforced
python3 -m venv .venv
.venv/bin/pip install ./python
export CATORY_HOME="$PWD"
```

La roue ne contient pas de binaire. La découverte passe par
`catory.engine.find_binary("reinforced", binary)` (exposée aussi par
`catory.reinforced.find_binary`) dans l'ordre suivant :

1. l'argument explicite `binary=` ;
2. `$CATORY_REINFORCED` ;
3. `$CATORY_HOME/reinforced/build/reinforced` ;
4. `<dépôt>/reinforced/build/reinforced` lorsque le paquet est utilisé depuis un
   checkout source.

`PATH` et le répertoire courant ne sont jamais explorés. Une variable ou un
chemin explicite invalide lève `BinaryNotFoundError` sans repli silencieux.
L'argument optionnel `workdir=` conserve `model.txt` et `results.txt` dans le
dossier indiqué.

## Unités et conventions

Toutes les grandeurs sont en unités SI :

- longueurs, coordonnées et déplacements en m ;
- sections et aires en m², volumes en m³ ;
- modules et contraintes en Pa ;
- forces et réactions en N, raideurs et tangentes condensées en N/m (ou en N
  pour `dN/deps` sur le tirant 1D) ;
- densités d'énergie et de dissipation en J/m³, énergies et dissipations totales
  en J ;
- déformations et endommagement `D` sans dimension.

Les indices de nœuds, triangles et segments commencent à 0 en Python. Tous les
modèles et enregistrements de sortie sont des dataclasses gelées (immuables).

## Les quatre parcours

### 1. Tirant uniaxial 1D (`solve`)

```python
import catory.reinforced as reinforced

concrete = reinforced.Concrete(30e9, 1e-4, 0.8, 12000.0)  # Ec, K0, AT, BT
steel = reinforced.Steel(210e9, 500e6, 2e9)               # Es, fy, H
section = reinforced.Section(0.01, 0.0005)                # Ac, As (m^2)
result = reinforced.solve(
    concrete, steel, section,
    [5e-5, 5e-4, 3e-3, 1e-3, 0.0, 2e-3],
)
last = result.steps[-1]
print(last.force, last.tangent, last.concrete_damage, last.steel_alpha)
```

### 2. Barre noyée dans un triangle T3 (`solve_bar`)

```python
import catory.reinforced as reinforced

steel = reinforced.Steel(210e9, 500e6, 2e9)
triangle = reinforced.Triangle(0.0, 0.0, 2.0, 0.0, 0.0, 2.0)
rebar = reinforced.Rebar(0.0005, 0.2, 0.2, 1.2, 0.6)
bar = reinforced.solve_bar(
    steel, triangle, rebar,
    [(-1e-4, -5e-5, 3e-3, 0.0, -1e-4, 1e-4)],
)
print(bar.steps[-1].strain, bar.steps[-1].axial_force)
```

### 3. Assemblage multi-triangles d'une barre (`solve_bar_mesh`)

```python
import catory.reinforced as reinforced

steel = reinforced.Steel(210e9, 500e6, 2e9)
nodes = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
triangles = [(0, 1, 2), (0, 2, 3)]
rebar = reinforced.Rebar(0.0005, 0.1, 0.2, 1.8, 0.8)
steps = [(0.0, 0.0, 1e-3, 0.0, 1e-3, 0.0, 0.0, 0.0)]
result = reinforced.solve_bar_mesh(steel, nodes, triangles, rebar, steps)
print(len(result.segments), result.steps[0].forces)
```

### 4. Tirant couplé T3 béton + barre d'acier (`solve_coupled_tie`)

```python
import catory.reinforced as reinforced

nodes = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
triangles = [(0, 1, 2), (0, 2, 3)]
rebar = reinforced.Rebar(3e-4, 0.0, 0.5, 1.0, 0.5)
model = reinforced.CoupledTieModel(
    reinforced.MazarsConcrete(30e9, 0.0, 1e-4, 0.8, 10000.0),
    reinforced.Steel(210e9, 500e6, 2e9),
    0.1,
    "local_net_volume",        # ou "uniform_smeared_net"
    nodes, triangles, rebar,
    fixed=((0, 0), (0, 1), (3, 0)),
    driven=((1, 0), (2, 0)),
)
result = reinforced.solve_coupled_tie(model, [0.0, 5e-5, 3e-4, 1e-4, 0.0])
last = result.steps[-1]
print(last.reaction_driven_x, last.tangent_condensed, last.residual_max)
```

Voir aussi l'exemple exécutable [reinforced_tie.py](examples/reinforced_tie.py)
qui écrit une sortie VTU pour ParaView.

## Exceptions et contrôles de sortie

- `ValueError` : paramètres invalides, non finis ou hors domaine détectés côté
  Python avant l'appel au binaire.
- `BinaryNotFoundError` (sous-classe de `catory.CatoryError`) : binaire absent
  ou non exécutable.
- `InputRejected` (sous-classe de `PilotError`, `catory.InputRejected` et
  `catory.CatoryError`) : modèle refusé par Blood (code de sortie 2).
- `SolveFailed` (sous-classe de `PilotError`, `catory.SolveFailed` et
  `catory.CatoryError`) : échec de résolution, non-convergence Newton ou délai
  dépassé (code != 0, 2 ou timeout).
- `OutputError` (sous-classe de `PilotError`, `catory.OutputError` et
  `catory.CatoryError`) : sortie vide, tronquée (absence de saut de ligne final
  ou lignes manquantes), `stderr` non vide sur code 0, ou incohérence détectée
  par les contre-vérifications du pilote (en-têtes, lois constitutives,
  équilibre nodal, tangente condensée).

## Compatibilité historique et source unique

Les imports historiques depuis `reinforced/pilot.py` (`import pilot`,
`from reinforced import pilot`) et `reinforced/tie2d_adapter.py` restent
strictement inchangés, y compris l'empreinte SHA-256 de `reinforced/pilot.py`
utilisée par les protocoles scientifiques gelés (`tie2d_nonaffine/proof.py`,
`phase6/wu_elastic/study.py`). Les deux imports (`pilot` et `catory.reinforced`)
coexistent dans les deux ordres sans mutation globale des classes ni des
exceptions historiques.

Une génération à l'empaquetage depuis `../reinforced/pilot.py` est incompatible
avec une distribution source autonome (`sdist`) et avec `pip install ./python`
(copie isolée hors dépôt), tandis que les liens symboliques sont refusés par
`tools/publish.py`. Le paquet embarque donc le miroir `catory._reinforced_pilot`
strictement identique octet pour octet à `reinforced/pilot.py`, verrouillé par
test SHA-256 contre toute divergence.

## Limites documentées

- **Modèle Mazars** : branche d'endommagement en traction seule (`K0`, `AT`,
  `BT`, `beta = 1`), sans endommagement en compression (`AC`, `BC`), sans
  refermeture de fissure en compression (la raideur sécante `(1 - D) Ec` est
  conservée), sans régularisation non locale ni viscosité. Convention de charge
  2D : `eps_eq > kappa + 1e-12 * max(kappa, K0)` (`MAZARS_LOADING_REL`).
- **Solveur couplé et plafond de taille** : le solveur direct dense du tirant
  couplé (`solve_coupled_tie`) est plafonné à **256 nœuds** (et refuse plus de
  `2 * N` triangles avant les contrôles de conformité). L'assemblage acier seul
  (`solve_bar_mesh`) est plafonné à 500 000 nœuds (`1..1_000_000` DDL).
- **Branche de continuation expérimentale** : `experimental_line_search=False`
  par défaut ; son activation explicite est non validée et peut sélectionner une
  autre branche d'équilibre.
- **Hypothèses physiques** : petites déformations, adhérence parfaite (sans
  glissement acier-béton ni longueur de transfert), une seule barre droite par
  modèle, sans flexion ni effort tranchant de la barre, sans couplage thermique
  ou dynamique, sans validation expérimentale.

## Contrôle des déplacements imposés

Le lecteur Python de `solve_coupled_tie` refuse désormais avec `OutputError`
une sortie qui déplace un appui ou ne respecte pas le déplacement prescrit
à chaque pas. Pour une consigne nulle, la composante doit être exactement
nulle. Sinon la tolérance relative est de 1e-14, sans marge absolue.
Une translation rigide peut conserver les efforts et les déformations
tout en violant ces conditions. Le pilote historique reste inchangé.

## Option creuse élastique du tirant 2D

Les fonctions `format_coupled_model` et `solve_coupled_tie` acceptent
`sparse_elastic_direct=True` pour le modèle `CoupledTieModel` existant.
Le mode dense reste le défaut. La géométrie et la partition restent celles
du pilote historique, dont le coût peut être quadratique. Le solveur creux
ne prend que du béton élastique sans recherche linéaire et de l'acier qui
reste élastique. La limite de stockage du facteur est de 64 Mio.
La vérification de la raideur par le travail exige au moins une consigne
non nulle. Un retour à zéro est permis. Aucun repli automatique en dense.

La lecture creuse vérifie la provenance, la cinématique, les efforts locaux
et globaux, le travail et les énergies sans reconstruire de matrice dense.
Le résidu déclaré est comparé à 1e-12 fois le maximum de 1 N et des valeurs
absolues des forces nodales sur les composantes imposées, reconstruites
à partir des déplacements. Les arrondis peuvent changer le verdict au seuil.
