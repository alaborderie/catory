# Barre élastique 1D (`catory.bar`)

Le module autonome `catory.bar` pilote l'exécutable compilé `./build/bar` en
unités SI sans dépendance externe (Python >= 3.9, bibliothèque standard
uniquement). Tout le calcul éléments finis (assemblage, résolution, contrôle
d'équilibre) reste dans le binaire Blood.

## Interface

```python
from catory.bar import Bar1D, solve

model = Bar1D(
    length_m=2.0,
    area_m2=1e-4,
    young_pa=210e9,
    force_n=1000.0,
    elements=4,
)
result = model.solve(timeout=30.0)
print(result.tip_displacement_m, result.support_reaction_n)

# Forme fonctionnelle équivalente :
result = solve(2.0, 1e-4, 210e9, 1000.0, 4)
```

Paramètres SI :

- `length_m` (`m`) : longueur strictement positive dans la plage `f64` normale (`>= 2.2250738585072014e-308`).
- `area_m2` (`m²`) : section strictement positive dans la plage `f64` normale.
- `young_pa` (`Pa`) : module d'Young strictement positif dans la plage `f64` normale.
- `force_n` (`N`) : effort axial signé en `x = L` (positif en traction), nul ou dans la plage `f64` normale.
- `elements` : nombre d'éléments entier dans `1..1_000_000` (produit `elements + 1` nœuds).
- `binary` : chemin explicite optionnel vers l'exécutable `bar`.
- `timeout` : délai mural optionnel en secondes (`> 0`, fini).
- `max_output_bytes` : borne mémoire optionnelle sur `stdout` (par défaut bornée automatiquement selon `elements`, au plus 256 Mio).

Résultat immuable `BarResult` :

- `nodes` : tuple de `BarNode(index, x_m, u_m, reaction_n)`, indices `0..elements`.
- `x_m`, `u_m`, `reaction_n` : tuples nodaux correspondants.
- `tip_displacement_m` : déplacement en `x = L`.
- `support_reaction_n` : réaction d'encastrement en `x = 0` (`-force_n`).
- `max_free_residual_n` : plus grand résidu absolu sur les nœuds libres `1..elements`.
- `equilibrium_error_n` : `|sum(reaction_n) + force_n|`.
- `element_forces_n` : effort axial recalculé `k (u_{e+1} - u_e)` par élément (calcul hors échelle sans débordement intermédiaire).

## Résolution du binaire

`catory.bar.find_binary(binary=None)` applique strictement l'ordre de priorité suivant :

1. argument `binary=` ;
2. variable d'environnement `CATORY_BAR` ;
3. `$CATORY_HOME/build/bar` ;
4. `<source_tree>/build/bar` lorsque le paquet est utilisé depuis les sources.

Un réglage explicite invalide ou absent lève immédiatement `BinaryNotFoundError`
sans repli. `PATH` et le répertoire courant ne sont jamais explorés
implicitement. Hors dépôt (installation via `pip install ./python`), il suffit
de passer `binary=...` ou de définir `CATORY_BAR` ou `CATORY_HOME`.

## Hiérarchie d'erreurs (`catory.errors`)

- `ModelError` : paramètre invalide détecté côté Python (type, booléen, `NaN`/`inf`, sous-normal non nul, borne `elements`, `timeout`, `max_output_bytes`) avant tout lancement.
- `BinaryNotFoundError` : exécutable absent, non exécutable ou erreur `OSError` au lancement.
- `InputRejected` : code de sortie `2` du binaire `bar` (`returncode == 2`).
- `SolveFailed` : code de sortie `1` du binaire `bar` (raideur ou déplacement hors plage `f64`, échec d'équilibre ou d'écriture).
- `SolverError` : dépassement de délai (`returncode is None`), terminaison par signal (`returncode < 0`), ou autre code non nul.
- `OutputError` : sortie `stdout` tronquée, non-ASCII, mal formée, hors bornes mémoire, mauvais indices/nombre de lignes, ou violation des contrôles de cohérence (coordonnées, déplacements, réactions, bilan global, effort par élément et compatibilité avec les résidus cumulés).

## Exécution et sécurité

- Aucun shell (`subprocess.Popen` avec liste d'arguments, `stdin=DEVNULL`).
- Lecture non bloquante par sélecteur sur `stdout` et `stderr` avec plafond mémoire sur `stdout` et `stderr` (évite tout blocage de tube et toute croissance mémoire non bornée).
- En cas de dépassement de délai ou de borne mémoire, le processus fils est tué et récolté immédiatement.

## Exemple

```sh
make bar
PYTHONPATH=python python3 python/examples/bar_1d.py
```

## Limites connues

- Le module ne pilote que la barre uniforme 1D (`./build/bar`) : pas de section variable, pas de charge répartie, pas de plasticité ni dynamique (voir `catory.chain`, `catory.dynamics`).
- Le calcul analytique de contrôle suppose une barre uniforme encastrée en `x = 0` (`u(0) = 0`) soumise à une force unique en `x = L`.
- Pour `elements = 1_000_000`, la sortie texte brute représente environ 90 Mio ; `max_output_bytes` plafonne par défaut à 256 Mio et les tuples nodaux Python restent en mémoire dans `BarResult`.
- Le binaire `./build/bar` tolère un résidu d'équilibre jusqu'à `1e-8 |F|`, alors que le contrôle Python exige `1e-9 |F|` (conforme à `tests/bar_checks.py`) ; sur des déplacements sous-normaux extrêmes, le binaire peut réussir avec un résidu entre `1e-9 |F|` et `1e-8 |F|` qui sera rejeté par `OutputError`.
- Lorsque `|force_n|` est à quelques ULP de `sys.float_info.max`, un arrondi d'un ULP sur `u` peut porter `k (u_{e+1} - u_e)` légèrement au-delà de `sys.float_info.max` ; `element_forces_n` bascule alors en rationnel exact et sature à `±sys.float_info.max` au lieu de lever `OverflowError`.
