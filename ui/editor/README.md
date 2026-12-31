# Éditeur de modèle ingénieur `ui/editor`

Adaptateur Python standard (bibliothèque standard seule, aucune dépendance) entre
un maillage Gmsh MSH 2.2 ASCII 2D, un modèle ingénieur versionné en unités SI
et l'entrée texte réelle du solveur Blood `plane`. Le cœur Blood n'est pas
modifié. L'import, l'édition et l'export ne lancent aucun calcul. Les maillages
de quadrangles Q4 sont acceptés et calculés par le solveur Python `catory.q4`,
avec les limites listées dans [Maillages Q4](#maillages-q4). Sauf mention du Q4,
ce document décrit le parcours T3.

## Contrat d'intégration

- Point d'entrée bibliothèque : `ui.editor`.
  - `read_gmsh(path, *, unit)` et `parse_gmsh_text(text, *, unit)` :
    import strict MSH 2.2 ASCII 2D. `unit` est obligatoire et vaut `"m"` ou
    `"mm"`; les coordonnées sont converties en mètres SI.
  - `import_gmsh(path, *, unit, E_Pa, nu, thickness_m, hypothesis="plane_stress")`
    renvoie un `EditorModel` SI avec maillage, groupes physiques, matériau,
    épaisseur et hypothèse 2D (`plane_stress`, `plane_strain` ou
    `axisymmetric`).
  - `EditorModel` : modèle éditable. Nœuds, triangles T3 ou quadrangles Q4
    (`quads`, jamais les deux), matériau élastique
    (`E_Pa`, `nu`), épaisseur (`thickness_m`), contraintes nodales
    (`fix`), charges nodales (`force`), groupes physiques.
    `fix(node, axis, value_m)`, `force(node, axis, value_N)`,
    `add_node`, `add_triangle`, `set_material`, `set_thickness`,
    `nodes_in_group`, `fix_group` (`fix_group` est atomique : si un DDL est
    déjà fixé ou invalide, aucune contrainte n'est ajoutée).
  - Édition des charges, appuis et groupes (toutes les opérations sont
    strictement atomiques en cas d'erreur de validation) :
    - `force_group(name, axis, value_N, *, mode="per_node")` :
      `per_node` applique `value_N` à chaque nœud unique du groupe,
      `total_uniform` répartit `value_N` également sur ces nœuds, et
      `edge_traction` (groupe d'arêtes uniquement) répartit la résultante selon
      les longueurs d'arêtes `value_N * L_e / (2 * L_tot)` sur chaque extrémité
      (charge consistante T3, y compris bord raffiné non uniforme).
    - `pressure_group(name, pressure_Pa, *, unit="Pa")` applique une pression
      normale uniforme sur les seules arêtes extérieures T3. Une pression
      positive pousse vers l'intérieur, une pression négative vers l'extérieur,
      quels que soient le sens des arêtes et l'orientation des triangles.
      Chaque extrémité reçoit la moitié de la résultante normale de l'arête
      (`pressure_Pa * thickness_m * L_e`). Les contributions sont cumulées
      exactement par nœud et par axe avant conversion en forces nodales (N).
      La méthode ajoute et renvoie uniquement les composantes non nulles,
      figées en N dans `forces` à l'épaisseur de l'appel. Ce contrat v1
      reste inchangé. La méthode laisse `pressures` intacte et les changements
      ultérieurs d'épaisseur ne modifient pas ces forces.
      Elle refuse toute unité autre que `Pa`, une pression invalide, un modèle
      invalide, un groupe inconnu, vide ou d'une autre dimension, et toute
      arête absente, répétée ou interne. L'ajout est atomique, y compris en
      cas de sous-flux ou de débordement f64 ou de somme non finie avec les
      forces existantes.
    - `add_pressure(name, group, pressure_Pa, *, unit="Pa")` crée une
      `EdgePressure(name, group, pressure_Pa)` persistante. Son nom est
      unique et son groupe contient uniquement des arêtes extérieures.
      La convention de signe est celle de `pressure_group`.
      `set_pressure(name, pressure_Pa, *, group=None, unit="Pa")` modifie
      la valeur et, si précisé, le groupe. `remove_pressure(name)` la retire.
      Ces opérations atomiques renvoient la pression créée, modifiée ou retirée.
      Renommer un groupe met à jour ses références. Sa suppression reste
      interdite tant qu'une pression le référence.
    - `set_thermal_load(alpha_per_K, reference_temperature_K, temperatures)`
      définit atomiquement un chargement thermoélastique global
      (`ThermalLoad(alpha_per_K, reference_temperature_K,
      nodal_temperatures_K)`). `temperatures` accepte un scalaire uniforme,
      un mapping `{node_id: T_K}` ou une séquence de `N` températures (ou de
      couples `(node_id, T_K)`), couvrant exactement les nœuds `1..N`.
      `alpha_per_K` et `reference_temperature_K` sont finis, chaque
      température est finie et l'écart exact `T - T_ref` ne déborde pas.
      `clear_thermal_load()` retire le chargement et renvoie l'ancien (ou
      `None`). Toute erreur laisse le modèle intact.
    - `add_body_force(name, fx_N_m3, fy_N_m3, *, group=None)` crée une
      `BodyForce(name, group, fx_N_m3, fy_N_m3)` persistante de densité
      volumique en N/m³, appliquée soit à un groupe de cellules
      (`model.groups.cells`), soit à tout le maillage (`group=None`).
      `set_body_force(name, fx_N_m3, fy_N_m3, *, group=None)` modifie ses
      valeurs et, si précisé, son groupe (`group=None` conserve le groupe
      courant). `remove_body_force(name)` la retire. `add_gravity(name,
      density_kg_m3, *, gx_m_s2=0.0, gy_m_s2=-9.81, group=None)` crée la
      force volumique correspondante (`fx = density * gx`, `fy = density * gy`)
      avec une masse volumique strictement positive finie. Chaque triangle T3
      ciblé reçoit une distribution nodale consistante exacte
      `aire * thickness_m * (fx, fy) / 3` sur ses trois sommets.
    - `resolved_forces()` renvoie une nouvelle liste des forces figées suivies
      des forces des pressions puis volumiques par ordre de nom, calculées à
      l'épaisseur courante. L'export et le calcul utilisent cette liste sans
      modifier `forces`. Si une charge devient non représentable,
      `set_thickness` conserve l'épaisseur précédente.
    - `remove_fix(node, axis)`, `clear_group_fixes(name, axis=None)`,
      `remove_force(index)`, `clear_node_forces(node, axis=None)`,
      `clear_group_forces(name, axis=None)` ; les `clear_*` renvoient le nombre
      d'éléments supprimés.
    - `add_node_group(name, nodes)`, `add_edge_group(name, edges)`,
      `add_cell_group(name, cells)` (nom libre toutes dimensions, membres non
      vides, arêtes réelles de triangles), `rename_group(old_name, new_name)`,
      `remove_group(name)`.
    - `validate_ready_for_solve()` : valide le modèle et vérifie, sur chaque
      composante connexe du maillage, le blocage des trois mouvements de corps
      rigide (`translation x`, `translation y`, `rotation`) avec diagnostics
      français. Un calcul rationnel exact détecte aussi les mécanismes certains
      lorsque des sous-assemblages T3 se rejoignent en un seul nœud, même en
      chaîne ou en arbre. Le contrôle suppose chaque bloc biconnexe rigide.
      Cette hypothèse évite les faux refus mais peut masquer des mécanismes
      internes aux blocs cycliques, comme un quadrilatère articulé autour d'un
      trou. Ces mécanismes et le conditionnement numérique restent du ressort
      de `plane`.
      Avant le calcul, `validate_ready_for_solve()` et donc `solve` refusent
      aussi toute superposition d'aire positive entre triangles T3. Après
      filtrage par boîtes englobantes, des prédicats rationnels exacts sur
      les coordonnées SI stockées détectent les croisements sans sommet
      intérieur, les inclusions, les arêtes colinéaires avec les deux triangles
      du même côté et les doublons géométriques d'identifiants distincts.
      Ce diagnostic accepte les contacts d'aire nulle, y compris les interfaces
      conformes, les sommets communs, les contours de trous et les contacts
      non conformes avec des nœuds pendants.
  - `model.save(path)` / `EditorModel.load(path)` : JSON versionné
    (`format: "catory-editor-model"`, version 1, 2, 3, 4, 5, 6 ou 7), unités SI explicites,
    écriture atomique, relecture stricte.
  - `model.to_plane_text()` / `model.write_plane(path)` : entrée texte
    complète pour `plane`, sans commentaire, lignes LF, ordre canonique
    `thickness`, `material`, (`plane_strain` ou `axisymmetric`),
    (`expansion alpha T_ref`), `node`, `element`, `material_element`,
    (`temperature id T`), `fix`, `force`. En `axisymmetric`, la ligne
    `thickness` est omise (exigence de `plane`) et le champ JSON
    `thickness_m` reste présent pour la compatibilité du schéma mais n'a
    aucun rôle physique.
- Ligne de commande (mêmes conventions que `ui/bridge` : code 0 et stdout vide
  en succès, erreur française sur stderr et code non nul, écriture atomique) :

```sh
python3 ui/editor/run.py import MSH --unit m|mm --E PA --nu NU --thickness M \
  --model MODEL.json [--plane MODEL.txt]
python3 ui/editor/run.py edit MODEL.json --ops OPS.json --out OUT.json [--plane OUT.txt]
python3 ui/editor/run.py export MODEL.json MODEL.txt
python3 ui/editor/run.py validate MODEL.json [--check-conformity] [--svg OUT.svg]
```

La commande `edit` applique atomiquement un lot fermé d'opérations JSON SI
(`format: "catory-editor-edits"`, `version: 1`, champ `"operations"` non vide)
sur une copie du modèle (appuis, charges, pressions persistantes, matériaux par
groupe, forces volumiques, chargement thermique, gestion de groupes), sans
interprétation de code ni dispatch libre. `set_thermal_load` accepte
`alpha_per_K`, `reference_temperature_K` et `temperatures` (ou
`temperatures_K`) ; `clear_thermal_load` n'a aucun autre champ. Elle
refuse les clés JSON dupliquées, booléens numériques, nombres non finis et
collisions source/lot/cible/verrou partagé, signale l'indice (1-based) de
l'opération fautive (ou le diagnostic de validation finale pour une somme de
forces en débordement) et ne laisse aucune écriture partielle en cas d'échec
Python, même tardif (mêmes limites que `import` en cas d'arrêt brutal `SIGKILL`).

- Collisions : `import` refuse avant toute écriture que `--model` ou
  `--plane` désigne le maillage source ou que les deux sorties soient le même
  fichier ; `export` refuse que la sortie plane désigne le modèle source.
  Les alias relatifs, liens symboliques et liens physiques sont détectés.
  Une sortie unique est écrite par remplacement atomique. Pour `import` avec
  `--plane`, chaque cible est remplacée atomiquement et reste visible : les
  anciennes versions sont copiées en `.bak` sans être déplacées, puis les
  `.bak` sont supprimés après succès. Sur échec ou interruption Python
  (`KeyboardInterrupt`, `MemoryError`, etc.), les cibles déjà remplacées sont
  restaurées depuis leur `.bak` ; si cette restauration échoue ou est
  elle-même interrompue, le `.bak` encore nécessaire est conservé et son
  chemin est signalé sur stderr lorsque l'exception peut porter une note. Une
  interruption après le remplacement d'une sortie unique laisse la nouvelle
  cible complète ; avant le remplacement, l'ancienne cible reste intacte et le
  temporaire est nettoyé. Un arrêt brutal (`SIGKILL`, `SIGTERM`) n'est pas
  rattrapé : chaque cible reste ancienne ou nouvelle, jamais absente, et des
  `.tmp`/`.bak` peuvent subsister. Aucune atomicité multi-fichier n'est
  promise entre les deux cibles.
- Tests sans solveur ni build (désactivation explicite des tests Blood réels) :

```sh
CATORY_EDITOR_REAL_TESTS=0 python3 -m unittest discover -s ui/editor/tests -v
```

### Vérifier les interfaces T3 hors solveur

```sh
python3 ui/editor/run.py validate MODEL.json --check-conformity
```

La commande reste silencieuse si le modèle est conforme (code 0). Elle décrit
les écarts sur stderr (code 1). Une erreur d'usage donne le code 2.

Pour localiser les écarts, ajouter `--svg OUT.svg`. Les deux options sont
indépendantes et acceptées dans les deux ordres. Avec `--svg` seul, un modèle
valide avec des écarts donne le code 0 si l’écriture réussit. Avec les deux
options, le SVG est écrit avant le signalement des écarts (code 1). La sortie
doit être distincte du JSON source.

```python
from ui.editor import render_conformity_svg, write_conformity_svg

svg = render_conformity_svg(model, title="Interfaces de la poutre")
issues = write_conformity_svg(model, "interfaces.svg")
```

Le rendu renvoie une chaîne SVG 1.1 autonome, sans script ni ressource
externe. L’écriture atomique, également disponible avec
`model.write_conformity_svg(path, title=None)`, renvoie le tuple complet des
écarts. La limite `MAX_SVG_BYTES` est de 16 Mio en UTF-8.

Les axes SI en mètres ont la même échelle (proportions 1:1), avec Y vers
le haut. Les formes restent lisibles sans couleur. Un losange à point central
signale les nœuds coïncidents, une cible en croix repère le nœud pendant sur
son arête pointillée et un segment tiret-point borné par deux traits indique
le recouvrement colinéaire. Le panneau précise les identifiants N et T et
les coordonnées du point repéré (milieu du recouvrement pour un segment).
Les 24 premiers écarts sont numérotés, les suivants restent dessinés et
leur nombre est indiqué. Aucune soudure ni correction automatique.

`ui.editor.check_interface_conformity(model)` ou
`model.check_interface_conformity()` valide d'abord le modèle puis renvoie un
tuple déterministe de `InterfaceIssue` immuables. Chaque écart indique sa
famille (`kind`), les identifiants de nœuds (`nodes`) et de triangles incidents
(`cells`), les coordonnées en mètres (`coordinates_m`) et un message en français
(`message`). Le contrôle utilise les coordonnées stockées sans tolérance.

- `coincident_nodes` regroupe les identifiants distincts au même point.
- `hanging_node` signale un nœud strictement intérieur à une arête, suivi
  dans `nodes` des deux extrémités de cette arête.
- `collinear_edges` indique deux paires d'extrémités d'arêtes distinctes
  qui se recouvrent sur une longueur positive.

Une arête commune avec les mêmes identifiants est conforme. Un trou sans
contact ne produit aucun écart. Deux arêtes qui se touchent seulement par
un sommet commun ne se recouvrent pas. Si ce contact ponctuel utilise deux
identifiants distincts, le diagnostic signale la coïncidence. Une fissure
volontaire peut donc produire plusieurs écarts à examiner.

`ui.editor.require_interface_conformity(model)` renvoie le modèle inchangé
ou lève `ConformityError` (sous-classe de `ModelError`) avec le tuple
`issues`. Aucune soudure ni modification automatique n'a lieu. Sans demande
explicite, `validate()`, `validate_ready_for_solve()` et `solve` conservent
leurs règles actuelles pour les contacts d'aire nulle.

### Diagnostic facultatif de qualité géométrique T3

```sh
python3 ui/editor/run.py quality MODEL.json [--json] \
  [--min-angle 15.0] [--max-angle 150.0] [--max-aspect 5.0] \
  [--min-mean-ratio 0.3]
```

Le diagnostic est strictement en lecture seule : aucune modification ni
remaillage automatique du modèle. Il calcule pour chaque triangle T3 son aire,
ses arêtes, ses angles, son aspect ratio (`R_circ / (2 r_in)`, égal à 1 pour
un triangle équilatéral) et son mean ratio (`4√3 A / (a² + b² + c²)`, dans
`(0, 1]`), en arithmétique rationnelle exacte puis normalisation par la plus
grande arête avant conversion en flottant, pour éviter débordement, sous-flux et
dépendance à l'ordre cyclique des sommets. Un triangle d'aire nulle ou dont
l'aire physique s'arrondit à zéro est refusé proprement, de même qu'un rapport
d'aires non fini. Les seuils par défaut signalent `min_angle < 15°`,
`max_angle > 150°`, `aspect_ratio > 5` ou `mean_ratio < 0.3` ; les triangles
signalés sont ordonnés du pire au meilleur (mean ratio croissant, aspect ratio
décroissant, angle minimal croissant, identifiant croissant). Le mode texte
affiche un résumé français sur stdout ; `--json` produit un JSON strict
(`allow_nan=False`). Le code de sortie reste 0 même si des triangles sont
signalés ; seuls des seuils invalides ou un modèle invalide donnent un code
non nul.

En Python : `ui.editor.check_mesh_quality(model, *, min_angle_deg=15.0,
max_angle_deg=150.0, max_aspect_ratio=5.0, min_mean_ratio=0.3)` renvoie un
`QualityReport` immuable (`to_dict()` JSON-sérialisable strict) contenant
`TriangleQuality` (`triangle_id`, `area_m2`, `min_edge_m`, `max_edge_m`,
`min_angle_deg`, `max_angle_deg`, `aspect_ratio`, `mean_ratio`).

### Parcours CLI reproductible sans écrire de Python (`series_bimaterial.msh`)

Les fichiers autonomes `ui/editor/examples/series_bimaterial.msh`,
`series_ops_a.json` et `series_ops_b.json` permettent de rejouer un cas
bimatériau A/B complet (pression persistante 21 MPa, permutation des zones
`west`/`east` à 70 GPa, écart interne `+100 µm` et extrémité chargée inchangée)
uniquement par ligne de commande (les deux appels `solve` exigent un créneau
libre sur `/tmp/catory-heavy.lock` et un binaire `plane` validé) :

```sh
(
set -eu
OUT=$(mktemp -d "${TMPDIR:-/tmp}/catory-series.XXXXXXXX")
printf 'Dossier de cette exécution %s\n' "$OUT"
python3 ui/editor/run.py import ui/editor/examples/series_bimaterial.msh \
  --unit mm --E 210e9 --nu 0.3 --thickness 0.01 --model "$OUT/base.json"
python3 ui/editor/run.py edit "$OUT/base.json" \
  --ops ui/editor/examples/series_ops_a.json \
  --out "$OUT/model-a.json" --plane "$OUT/model-a.plane.txt"
python3 ui/editor/run.py edit "$OUT/base.json" \
  --ops ui/editor/examples/series_ops_b.json \
  --out "$OUT/model-b.json" --plane "$OUT/model-b.plane.txt"
python3 ui/editor/run.py solve "$OUT/model-a.json" 1 "$OUT/result-a.txt" \
  --bundle "$OUT/bundle-a.json" --role A
python3 ui/editor/run.py solve "$OUT/model-b.json" 1 "$OUT/result-b.txt" \
  --bundle "$OUT/bundle-b.json" --role B
python3 ui/editor/run.py verify-ab \
  --model-a "$OUT/model-a.json" --factor-a 1 --bundle-a "$OUT/bundle-a.json" --result-a "$OUT/result-a.txt" \
  --model-b "$OUT/model-b.json" --factor-b 1 --bundle-b "$OUT/bundle-b.json" --result-b "$OUT/result-b.txt" \
  --check-mechanics --comparison "$OUT/delta.csv"
printf 'Comparaison vérifiée dans %s\n' "$OUT/delta.csv"
)
```

### Export ParaView `.vtu` facultatif (VTK XML ASCII)

```sh
python3 ui/editor/run.py vtu MODEL.json --out MODEL.vtu [--result RESULT.txt]
```

En Python : `ui.editor.render_vtu(model, result=None)` renvoie une chaîne XML
ASCII et `ui.editor.write_vtu(model, path, *, result=None, protected_paths=())`
l'écrit atomiquement en renvoyant le `Path`. Seule la bibliothèque standard est
utilisée et les sources (modèle JSON, résultat optionnel) ne sont jamais
modifiées. La CLI `vtu` protège automatiquement les chemins du modèle et du
résultat source ; l'API Python `write_vtu` protège le verrou partagé, les
répertoires, les liens symboliques et tout chemin passé dans
`protected_paths` (collision exacte, résolue ou par inode).

Le maillage T3 exporte les points 3D `(x, y, 0)` et des cellules
`VTK_TRIANGLE = 5` en `PointData`/`CellData` ASCII. Le modèle fournit toujours
`cell_id`, `young_Pa`, `poisson` et `thickness_m` par élément (matériaux par
groupe résolus), ainsi que `material_group_id` (identifiant 1..n des groupes de
cellules triés, 0 hors groupe) si le modèle contient des groupes de cellules.
Avec un résultat `CATORY-EDITOR-RESULT 1` (`plane_stress`), `2`
(`plane_strain`, champ `szz_Pa` en plus) ou `3` (`axisymmetric`, champs
`srr_Pa`, `szz_Pa`, `stt_Pa` circonférentiel et `srz_Pa` à la place de
`sxx_Pa`/`syy_Pa`/`sxy_Pa`), l'export ajoute le vecteur
`displacement_m`, le vecteur `reaction_N` (composante z nulle) et les scalaires
de contraintes et `von_mises_Pa`. En `axisymmetric`, le champ `thickness_m`
n'est pas exporté car l'épaisseur n'existe pas dans cette hypothèse. Avec un chargement thermique,
`PointData` contient en plus les scalaires `temperature_K` (température nodale)
et `delta_temperature_K` (`T - T_ref`, calculé exactement en rationnel puis
arrondi une fois en f64, refusant tout débordement). Les longueurs,
déplacements, contraintes et contraintes de von Mises sont en unités SI
(m, N, Pa) et les températures en K.

Le résultat est validé strictement contre le modèle (mêmes nombres de nœuds et
de triangles, hypothèse cohérente, valeurs toutes finies, cohérence du von
Mises). Si le résultat fournit `node_ids`/`cell_ids` (ou les alias `nodes` et
`triangles` portant des identifiants), ils doivent correspondre exactement aux
identifiants du modèle dans l'ordre. Le rendu et l'écriture refusent les
valeurs non finies ou incompatibles, les répertoires, toute destination lien
symbolique (même pendant), le verrou partagé `/tmp/catory-heavy.lock`, ainsi
que tout chemin protégé ou alias vers celui-ci. En cas d'échec, aucune sortie
partielle n'est laissée.

### Analyse modale 2D et flambement linéaire 2D facultatifs

Deux analyses linéaires opt-in sont exposées sans modifier le modèle JSON ni
lancer Blood `plane` :

```sh
python3 ui/editor/run.py modal MODEL.json --density RHO [--modes N] \
  [--mass consistent|lumped] [--json] [--vtu OUT.vtu]
python3 ui/editor/run.py buckling MODEL.json [--modes N] [--json] \
  [--vtu OUT.vtu]
```

En Python :

```python
from ui.editor import run_buckling_analysis, run_modal_analysis

modal = run_modal_analysis(model, density_kg_m3=7850.0, n_modes=4,
                           mass_formulation="consistent")
buckling = run_buckling_analysis(model, n_modes=4)
```

`run_modal_analysis` renvoie un `catory.ModalResult` (fréquences, pulsations,
modes mass-normalisés) et `run_buckling_analysis` un
`catory.BucklingResult2D` (facteurs de charge critiques positifs, déplacement
de pré-flambement), en déléguant aux solveurs `catory.solve_modal_2d` et
`catory.solve_buckling_2d`. Les nœuds sont convertis par une table
`node.id -> index 0-based`, les triangles sont réorientés positivement et les
charges du flambement utilisent les charges nodales exactes combinées de
`EditorModel.resolved_forces()` (forces fixes, pressions et forces volumiques
si présents). Le modèle n'est jamais modifié.

Les deux analyses refusent explicitement avec `ModelError` : un modèle invalide
(`model.validate()` est appelé d'abord), l'hypothèse `axisymmetric`, les
matériaux hétérogènes (`material_assignments` ou `material_groups` non vides),
les déplacements prescrits non nuls (seuls les appuis homogènes `u=0` sont
supportés), les entrées booléennes, non finies, non numériques ou hors plage
(par exemple `10**5000`), ainsi que les maillages dépassant 240 DDL libres. Le
flambement refuse en plus un chargement thermique, l'absence de chargement non
nul sur un DDL libre et les cas sans mode critique positif (traction pure).

Par défaut, la CLI affiche un compte rendu français lisible ; `--json` produit
un JSON strict (`allow_nan=False`) issu de `result.to_dict()`. Avec
`--vtu OUT.vtu`, le premier mode est exporté via `result.write_vtu(mesh,
OUT.vtu)`. Avant toute écriture, la CLI refuse les liens symboliques sur la
cible ou ses parents, les collisions avec `MODEL.json` (même chemin, chemin
résolu ou même inode) et le verrou partagé `/tmp/catory-heavy.lock` ; toute
erreur donne un code de retour 1 et un diagnostic français sur stderr.

### Analyse dynamique transitoire 2D Newmark-β facultative

La troisième analyse linéaire opt-in est la dynamique transitoire 2D
Newmark-β, sans modifier le modèle JSON ni lancer Blood `plane` :

```sh
python3 ui/editor/run.py transient MODEL.json --density RHO --dt DT \
  --steps N [--mass consistent|lumped] [--alpha A] [--beta B] \
  [--json] [--pvd OUT.pvd]
```

En Python :

```python
from ui.editor import run_transient_analysis

result = run_transient_analysis(
    model, density_kg_m3=7850.0, dt_s=1e-6, n_steps=20,
    mass_formulation="consistent", rayleigh_alpha=0.0,
    rayleigh_beta=0.0)
```

`run_transient_analysis` renvoie un `catory.TransientResult2D` (pas 0 à
`t = 0` puis `N` pas constant, déplacements, vitesses, accélérations et
énergies cinétique, de déformation et totale) en déléguant à
`catory.solve_transient_2d`. La conversion `EditorModel -> catory.Mesh`,
les appuis homogènes et les charges nodales exactes combinées de
`EditorModel.resolved_forces()` (forces fixes, pressions et forces volumiques)
sont réutilisés ; le chargement est appliqué en échelon constant
`f(t) = f_resolved`. Le modèle n'est jamais modifié.

L'analyse refuse explicitement avec `ModelError` : un modèle invalide
(`model.validate()` est appelé d'abord), l'hypothèse `axisymmetric`, les
matériaux hétérogènes, les déplacements prescrits non nuls, un chargement
thermique, une masse volumique, un pas de temps ou un nombre de pas non
strictement positifs, des coefficients de Rayleigh négatifs, les entrées
booléennes, non finies, non numériques ou hors plage (par exemple
`10**5000`), ainsi que les maillages dépassant 240 DDL libres.

Par défaut, la CLI affiche un compte rendu français lisible (pas, temps final,
déplacement maximal, énergies cinétique, de déformation et totale, résidu
relatif maximal) ; `--json` produit un JSON strict (`allow_nan=False`) issu de
`result.to_dict()`. Avec `--pvd OUT.pvd`, la série temporelle est exportée via
`result.write_pvd(mesh, OUT.pvd)` (collection PVD et un VTU par pas, y compris
le pas 0). Avant toute écriture, la CLI refuse les liens symboliques sur la
cible ou ses parents (et l'exporteur revérifie avant publication), les
collisions avec `MODEL.json` (même chemin, chemin résolu, inode ou lien
physique), le verrou partagé `/tmp/catory-heavy.lock`, une cible qui est un
répertoire existant ou un répertoire parent absent ; toute erreur donne un
code de retour 1 et un diagnostic français sur stderr.

### Analyse harmonique FRF 2D et post-traitement des contraintes facultatifs

Deux commandes opt-in supplémentaires ne modifient jamais le modèle JSON ni
ne lancent Blood `plane` :

```sh
python3 ui/editor/run.py harmonic MODEL.json --density RHO \
  --freq F1,F2,... | --fmin FMIN --fmax FMAX --nfreq N \
  [--rayleigh-alpha A] [--rayleigh-beta B] \
  [--structural-damping ETA] [--mass consistent|lumped] [--json]
python3 ui/editor/run.py stress MODEL.json --result RESULT.txt|json [--json]
```

En Python :

```python
from ui.editor import run_harmonic_analysis, run_stress_analysis

harmonic = run_harmonic_analysis(
    model, frequencies_Hz=[0.0, 100.0, 200.0], density_kg_m3=7850.0,
    rayleigh_alpha=0.0, rayleigh_beta=0.0, structural_damping=0.02,
    mass_formulation="consistent")
report = run_stress_analysis(model, result)
```

`run_harmonic_analysis` renvoie un `catory.HarmonicResult` (pas de réponse
complexe par fréquence, amplitudes, résidu relatif, masse totale) en déléguant
à `catory.solve_harmonic_2d`. La conversion `EditorModel -> catory.Mesh`, la
table `node.id -> index`, la réorientation positive des triangles, les appuis
homogènes et les charges nodales exactes de `EditorModel.resolved_forces()`
(forces fixes, pressions et forces volumiques) sont réutilisées. L'analyse
refuse explicitement avec `ModelError` : un modèle invalide, l'hypothèse
`axisymmetric`, les matériaux hétérogènes, un chargement thermique, les
déplacements prescrits non nuls, une liste `frequencies_Hz` vide, non finie,
négative ou de plus de 500 valeurs, une masse volumique non strictement
positive, des amortissements négatifs ou non finis, les entrées booléennes ou
hors plage f64 (par exemple `10**5000`), les maillages sans DDL libre ou
dépassant **120 DDL libres** (limite dense du solveur harmonique), ainsi
qu'une résonance exacte non amortie (matrice dynamique singulière). La CLI
accepte soit une liste `--freq` séparée par des virgules, soit une plage
linéaire `--fmin/--fmax/--nfreq` ; le compte rendu texte français donne les
fréquences, le pic d'amplitude et le résidu maximal, et `--json` produit le
JSON strict de `result.to_dict()`.

`run_stress_analysis` post-traite un résultat statique `ui/editor` (objet
`CATORY-EDITOR-RESULT` relu par `ui.editor.provenance.parse_result`, objet
validé ou dictionnaire JSON contenant `elements` avec `sxx_Pa`/`syy_Pa`/
`sxy_Pa` et éventuellement `szz_Pa`, ou en axisymétrique `srr_Pa`/`szz_Pa`/
`stt_Pa`/`srz_Pa`, ou encore `stresses` avec `stress_zz`/`stress_tt`). Pour
chaque triangle, il calcule via `catory.principal_stresses_2d` (contraintes
planes et déformations planes) ou `catory.principal_stresses_3d` (axisymétrique
avec `(srr, szz, stt, srz, 0, 0)`) les contraintes principales `sigma1_Pa`,
`sigma2_Pa`, `sigma3_Pa`, von Mises, Tresca, pression hydrostatique,
cisaillement maximal dans le plan, angle principal en degrés, ainsi que la
moyenne nodale pondérée par aire avec les `node.id` préservés et les extrema
globaux (`max_von_mises_Pa`, `max_tresca_Pa`, `max_principal_Pa`,
`min_principal_Pa`, identifiant et indice de l'élément critique). Le rapport
`EditorStressReport.to_dict()` est strictement JSON (`allow_nan=False`). Les
données manquantes, non finies, booléennes, hors plage f64 (par exemple
`±10**5000`), d'une longueur incompatible ou d'une hypothèse différente du
modèle sont refusées avec `ModelError`. La CLI `stress` charge le résultat
texte `CATORY-EDITOR-RESULT` avec la même convention que `vtu`, accepte aussi
un résultat JSON, et affiche en texte français les extrema von Mises, Tresca,
`σ1` max, `σ3` min et l'élément critique, ou le JSON strict avec `--json`.

## Choisir l'hypothèse 2D

Par défaut, `plane_stress` impose une contrainte hors plan nulle (contraintes
planes). Pour imposer une déformation hors plan nulle (déformations planes),
choisir `plane_strain` à l'import Gmsh T3. La contrainte `szz` peut alors être
non nulle. L'épaisseur reste obligatoire dans les deux cas.

Le choix opt-in `axisymmetric` sélectionne l'élasticité linéaire axisymétrique
T3 de `plane` en coordonnées `(r, z) = (x_m, y_m)`. Le modèle JSON reste en
version 4 (ou 5/6 le cas échéant) avec `hypothesis: "axisymmetric"`, sans
changer les numéros de version ; `thickness_m` reste requis par le schéma mais
est ignoré et n'est jamais écrit dans l'entrée `plane` ni dans le VTU. En mode
axisymétrique, `validate()` impose :

- `r = x_m >= 0` pour tous les nœuds et un rayon centroïde d'élément
  strictement positif et non négligeable, ainsi que `nu` loin des limites
  singulières `-1` et `0.5` (mêmes tolérances que `plane`) ;
- aucun déplacement radial `fix x` non nul sur un nœud d'axe `r = 0`
  (`fix` et `fix_group` refusent atomiquement, la contrainte inchangée) ;
- le refus explicite des chargements dont l'intégrale plane serait fausse :
  pressions persistantes et `pressure_group`, forces volumiques et gravité,
  chargement thermique (`expansion`), et mode `edge_traction` de `force_group`.
  Les charges nodales `force`, `force_group` (`per_node`, `total_uniform`) et
  les appuis restent disponibles. Aucune intégrale `2*pi*r` n'est calculée
  implicitement.

`validate_ready_for_solve()` n'exige en axisymétrique qu'un blocage axial `y`
par composante connexe (seul mode rigide restant), comme `plane`. La sortie
texte omet `thickness` et place `axisymmetric` juste après `material`, comme
`catory.PlaneModel.to_text()`. Le calcul produit un résultat
`CATORY-EDITOR-RESULT 3` avec `HYPOTHESIS axisymmetric` et des lignes de
contraintes `srr szz stt srz von_mises` ; le paquet de provenance passe en
version 3 (`result_v3`). Le contrôle mécanique `--check-mechanics` reste
indisponible en axisymétrique et le refuse explicitement plutôt que d'appliquer
le bilan plan.

```sh
python3 ui/editor/run.py import piece.msh --unit mm --E 70e9 --nu 0.33 \
  --thickness 0.002 --hypothesis plane_strain --model piece.json --plane piece.txt
```

En Python, passer `hypothesis="plane_strain"` ou `"axisymmetric"` à
`import_gmsh` ou appeler `model.set_hypothesis(...)`. Dans la liste des
opérations de `edit`, utiliser
`{"op":"set_hypothesis","hypothesis":"plane_strain"}` (ou
`"axisymmetric"`). Les trois valeurs `plane_stress`, `plane_strain` et
`axisymmetric` sont admises. Le passage à `axisymmetric` est atomique : si le
maillage ou les chargements existants ne satisfont pas ses invariantes, le
modèle reste dans son hypothèse précédente. Une valeur invalide laisse le
modèle intact.

## Maillages Q4

Un maillage de quadrangles linéaires à quatre nœuds (Gmsh type `3`) suit le
même parcours que les T3, de l'import au résultat. L'import ne crée ni appui ni
charge : la commande `edit` les ajoute, ici sur les groupes d'arêtes `left`,
`bottom` et `right` du maillage. Un calcul sans déplacement imposé est refusé.

```sh
python3 ui/editor/run.py import plaque.msh --unit mm --E 210e9 --nu 0.3 \
  --thickness 0.01 --model maillage.json
cat > appuis.json <<'JSON'
{"format": "catory-editor-edits", "version": 1, "operations": [
  {"op": "fix_group", "group": "left", "axis": "x", "value_m": 0.0},
  {"op": "fix_group", "group": "bottom", "axis": "y", "value_m": 0.0},
  {"op": "add_pressure", "name": "traction", "group": "right",
   "pressure_Pa": -21e6, "unit": "Pa"}
]}
JSON
python3 ui/editor/run.py edit maillage.json --ops appuis.json --out plaque.json
python3 ui/editor/run.py solve plaque.json 1 resultat.txt \
  --bundle preuve.json --role single
python3 ui/editor/run.py vtu plaque.json --result resultat.txt --out plaque.vtu
```

**Moteur.** Le solveur Blood `plane` ne lit que des triangles. `solve` confie
donc un maillage Q4 à `catory.q4` (Python pur, factorisation de Cholesky dense,
intégration 2 × 2), sous le même verrou et le même préflight. Aucun quadrangle
n'est découpé en triangles. Le résultat porte `ENGINE catory.q4`, voir
[son format](SOLVE.md#maillages-q4--catory-editor-result-4).

**Forme des éléments.** Les quatre sommets sont donnés en sens trigonométrique.
`validate()` refuse un quadrangle dégénéré (sommets confondus ou alignés, marge
`1e-10 × plus_grande_arête²` à chaque sommet), un quadrangle horaire et un
quadrangle non convexe ou croisé. Un T3 peut garder une orientation quelconque,
pas un Q4 : `catory.q4` exige le sens trigonométrique et l'éditeur ne réordonne
pas les sommets.

**Ce qui marche** : hypothèses `plane_stress` et `plane_strain`, un matériau
homogène, appuis et déplacements imposés, forces nodales, `force_group` (les
trois modes), `pressure_group` et pressions persistantes, groupes de nœuds,
d'arêtes et de cellules, commande `edit`, superpositions et mécanismes avant
calcul, conformité et SVG, qualité, VTU, provenance, `verify-bundle`,
`verify-ab` (avec `--comparison` et `--match-exact`) et `--check-mechanics`.

**Refusé en Q4**, avec un message explicite et sans modifier le modèle :

- maillage mixte T3/Q4 (à l'import, à la lecture JSON et par `add_triangle`) :
  ni `plane` ni `catory.q4` ne résolvent les deux familles ensemble ;
- hypothèse `axisymmetric` ;
- chargement thermique ;
- matériaux par groupe (`assign_material`) ;
- forces volumiques et gravité ;
- entrée texte `plane` : `export`, `--plane` de `import` et `edit`,
  `to_plane_text()` et `write_plane()` ;
- analyses `modal`, `buckling`, `transient`, `harmonic` et `stress` ;
- le seuil de qualité `min_mean_ratio` (`--min-mean-ratio`), remplacé par
  `min_jacobian_ratio` (`--min-jacobian`).

L'AT2, l'endommagement et la plasticité ne sont proposés par l'éditeur ni en
T3 ni en Q4.

**Limites.**

- Au plus 300 DDL libres (`catory.q4.DENSE_DOF_LIMIT`), refusé avant la prise
  du verrou. La lecture et l'édition gardent les bornes générales du modèle.
- Contraintes données au centre de chaque quadrangle, pas aux points de Gauss
  ni aux nœuds.
- Pas d'énergie élastique dans le résultat.
- Pas d'opération `add_quad` : un maillage Q4 vient de l'import Gmsh ou du JSON.
- Le Q4 bilinéaire complet est trop raide en flexion (verrouillage en
  cisaillement). Sur la flexion pure d'une poutre 1000 × 200 mm testée par
  `test_q4_editor.py`, la flèche est sous-estimée d'environ 11 % avec 10 × 2
  éléments et 3 % avec 20 × 4. Raffiner le maillage et comparer deux finesses.

**Qualité.** `quality` reprend `catory.mesh_quality_q4` : angles aux sommets,
allongement et rapport des jacobiens (1 pour un rectangle). Un quadrangle est
signalé si `min_angle < 15°`, `max_angle > 150°`, `aspect_ratio > 5` ou
`jacobian_ratio < 0.3`.

## Du maillage au calcul

Cet exemple suppose un maillage connecté avec un groupe de nœuds `appui`
contenant deux points distincts, un groupe de triangles `insert` et un
groupe d'arêtes extérieures `bord`.

```python
from ui.editor import import_gmsh

model = import_gmsh("piece.msh", unit="mm", E_Pa=70e9, nu=0.33, thickness_m=0.002)
model.fix_group("appui", "x")
model.fix_group("appui", "y")
model.assign_material("insert", 210e9, 0.3)
model.add_pressure("vent", "bord", 1200)
model.validate_ready_for_solve()
model.save("model.json")
```

`assign_material(group, E_Pa, nu)` crée ou remplace une affectation et
renvoie le `MaterialAssignment` enregistré. `remove_material(group)` renvoie
l'affectation retirée et refuse son absence. Les cellules sans affectation
utilisent le matériau global, modifiable par `set_material`.
`resolved_cell_materials()` renvoie uniquement les affectations explicites
par numéro de cellule croissant, à partir de 1.

Seuls les groupes de cellules existants sont admis. Deux groupes peuvent
couvrir une même cellule si leurs valeurs de E et de nu sont identiques.
Tout conflit annule l'édition. Le renommage conserve les affectations.
Retirer l'affectation avant de supprimer son groupe. Pour calculer deux
cas et contrôler les résultats, suivre les commandes de comparaison ci-dessous.

## Format du modèle versionné (SI)

Le JSON UTF-8 impose les clés exactes de chaque version.

- La v1 ci-dessous interdit la clé `pressures`. La lecture conserve chaque
  force telle quelle, sans en déduire une pression.
- La v2 exige en plus `pressures`, une liste d'objets ayant exactement les
  trois clés de cet exemple `{"name": "vent", "group": "bord", "pressure_Pa": 1200}`.
  Seule l'unité Pa est admise. Les forces issues des pressions persistantes
  ne figurent jamais dans `forces`.

- La v3 exige `pressures` (éventuellement vide) et `material_assignments`.
  Cette dernière liste contient un objet par groupe affecté, avec exactement
  les clés de cet exemple `{"group": "insert", "E_Pa": 210000000000.0, "nu": 0.3}`.
  Les doublons de groupe sont refusés. Les v1 et v2 interdisent cette clé.

- La v4 exige exactement les clés de la v3 et `hypothesis`, avec la valeur
  `"plane_strain"`, `"plane_stress"` ou `"axisymmetric"`. Les listes
  `pressures` et `material_assignments` restent obligatoires même vides. Les
  versions précédentes interdisent `hypothesis` et impliquent `plane_stress`.
  Un modèle `axisymmetric` est écrit en v4 (avec listes vides) et ne peut
  contenir ni pression, ni force volumique, ni chargement thermique.
- La v5 exige les clés de la v4 et `body_forces`, liste d'objets ayant
  exactement les clés `{"name": "gravite", "group": "beam", "fx_N_m3": 0.0,
  "fy_N_m3": -9810.0}` (`group` vaut `null` pour tout le maillage). Chaque
  nom est unique ; un groupe fourni doit être un groupe de cellules existant.
- La v6 exige les clés de la v5 et `thermal_load`, objet ayant exactement les
  clés `{"alpha_per_K": 12e-6, "reference_temperature_K": 300.0,
  "nodal_temperatures_K": [[1, 320.0], [2, 320.0]]}`. Les couples
  `[node_id, T_K]` couvrent exactement les nœuds `1..N` sans doublon,
  manque ni nœud inconnu ; les grandeurs sont finies et `T - T_ref` reste
  représentable en f64. La v6 est écrite uniquement quand `thermal_load`
  est présent ; sans lui, les versions v1 à v5 restent strictement
  inchangées. Après `clear_thermal_load()`, la sérialisation redescend donc
  exactement vers la version précédente.

- La v7 est réservée aux maillages Q4. Elle exige exactement `format`,
  `version`, `units`, `nodes`, `quads`, `material`, `thickness_m`,
  `constraints`, `forces`, `groups`, `pressures` et `hypothesis`
  (`plane_stress` ou `plane_strain`). `quads` est une liste non vide d'objets
  `{"id": 1, "nodes": [1, 2, 3, 4]}`. La clé `triangles` est refusée.

Une nouvelle version, et non une clé facultative en plus : chaque version
impose ses clés exactes, un lecteur antérieur refuse ainsi un modèle Q4 par son
numéro, et un Q4 n'a pas la clé `triangles` que les v1 à v6 exigent. Un modèle
T3 s'écrit comme avant, octet pour octet.

Toute autre version est refusée. L'écriture trie les affectations par groupe et
les forces volumiques par nom. Elle produit la v6 dès qu'un chargement
thermique est présent, sinon la v5 dès qu'une force volumique est présente,
sinon conserve exactement les versions précédentes : v4 en déformations
planes. En contraintes planes, elle produit la v3 avec affectations, sinon la
v2 avec pressions et la v1 sans pressions. Un maillage Q4 s'écrit toujours en
v7.

```json
{
  "format": "catory-editor-model",
  "version": 1,
  "units": {"system": "SI", "length": "m", "force": "N", "stress": "Pa"},
  "nodes": [{"id": 1, "x_m": 0.0, "y_m": 0.0}],
  "triangles": [{"id": 1, "nodes": [1, 2, 3]}],
  "material": {"E_Pa": 210000000000.0, "nu": 0.3},
  "thickness_m": 0.01,
  "constraints": [{"node": 1, "axis": "x", "value_m": 0.0}],
  "forces": [{"node": 2, "axis": "x", "value_N": 1000.0}],
  "groups": {
    "nodes": {"nom": [1]},
    "edges": {"nom": [[1, 2]]},
    "cells": {"nom": [1]}
  }
}
```

Les identifiants de nœuds et d'éléments sont la suite `1..n` dans l'ordre du
fichier. Les groupes sont facultatifs mais toujours présents à l'écriture
(`{"nodes": {}, "edges": {}, "cells": {}}` par défaut). Les contraintes sont
uniques par couple `(nœud, axe)` et triées ; les charges peuvent être répétées
sur un même DDL (elles s'additionnent comme dans `plane`, somme finie exigée).
Les nombres sont finis et, s'ils sont non nuls, dans la plage normale `f64`
(`abs(x) >= 2.2250738585072014e-308`), comme l'accepte `plane` ; `-0.0` est
normalisé en `0.0`. Seuls les chiffres ASCII `0-9` sont acceptés dans les
jetons numériques (les chiffres Unicode comme `０.３` ou `٥` sont refusés).
Un texte décimal non nul qui sous-flue vers zéro ou vers un sous-normal est
refusé (`1e-400`, `1e-320`) au lieu d'être confondu avec zéro ; un zéro exact
(`0`, `-0.0`, `0e-400`) est conservé normalisé en `0.0`. La somme des charges
d'un DDL suit la somme exacte de `plane` : elle reste acceptée quand sa valeur
exacte est finie même si des termes intermédiaires débordent
(`1e308 + 1e308 - 1e308 - 1e308 = 0`) ; une somme exacte hors plage `f64` est
refusée. Un JSON trop profondément imbriqué est refusé par `ModelError`.
Les références de nœuds ou d'éléments dans les structures mutées doivent être
des entiers (`int`, jamais `bool` ni `float`) et sont contrôlées avant
`save`, `write_plane` ou `to_plane_text`.

## Import Gmsh MSH 2.2 ASCII 2D

Sections acceptées uniquement : `$MeshFormat` (`2.2 0 8`), `$PhysicalNames`
facultative, `$Nodes`, `$Elements`. Toute autre section (par exemple
`$Periodic`, `$NodeData`) est refusée, ainsi que les doublons, sections
manquantes, lignes mal formées, en-têtes ou compteurs incohérents.

- Nœuds : identifiants Gmsh entiers positifs uniques, coordonnées finies ;
  tous les `z` égaux (maillage planaire, `z` ignoré). L'ordre du fichier est
  conservé et les nœuds sont renumérotés `1..n` dans le modèle.
- Éléments linéaires acceptés : type `15` point (groupe de nœuds), type `1`
  segment (arête de bord, doit être une arête d'une cellule), type `2`
  triangle T3 ou type `3` quadrangle Q4 (les cellules, d'une seule famille par
  fichier). Les autres types (quadratiques, tétraèdres, etc.) sont refusés. Un
  même élément ne peut référencer deux fois le même nœud.
- Groupes physiques : premier tag = tag physique (`0` ou absent = aucun),
  les autres tags sont vérifiés entiers puis ignorés. Noms depuis
  `$PhysicalNames`, sinon le tag numérique en texte. Un nom ne peut désigner
  qu'une seule dimension ; un même nom ne peut apparaître pour deux tags.
  Tout nom physique déclaré doit être référencé par au moins un élément de sa
  dimension : sinon le fichier est refusé avec un diagnostic, sans perdre
  silencieusement le nom. Les arêtes de groupe sont canonisées `(min, max)`,
  triées et dédupliquées. Un entier Gmsh (compteur, identifiant ou tag) est
  limité à 19 chiffres ; au-delà, le fichier est refusé par `GmshError` (les
  noms ou textes contenant un surrogate isolé sont aussi refusés).
- Connectivité stricte (en Q4, lire « quadrangle » et voir
  [les formes refusées](#maillages-q4)) : au moins un triangle ; nœuds tous utilisés par au
  moins un triangle ; pas de triangle répété (même ensemble de sommets) ; pas
  de triangle dégénéré au sens `plane`
  (`|produit vectoriel| <= 1e-10 * plus_grande_arête²`) ; coordonnées et aires
  finies. Un groupe d'arêtes référence une arête réelle de triangle.
  `validate()` refuse les arêtes partagées par plus de deux triangles et
  les replis où deux triangles occupent le même côté d'une arête commune.
  Une arête intérieure avec un triangle de chaque côté reste licite, y compris
  dans un groupe. Le contrôle général des superpositions d'aire positive,
  même sans arête commune, intervient dans `validate_ready_for_solve()`.
  Un modèle qui passe `validate()` reste lisible, modifiable et exportable.
- Unités explicites : `unit="m"` conserve les coordonnées, `unit="mm"`
  multiplie par `1e-3`. Toute autre valeur ou absence d'unité est refusée.
  La conversion refuse un non-zéro qui devient sous-normal ou nul (sous-flux)
  et conserve exactement les zéros (`0`, `-0.0`, `0e-400`).

## Conversion `plane`

Le texte produit est directement celui lu par `plane/src/input.blood` :
`thickness` et `material` uniques, `node`/`element` aux identifiants `1..n`
dans l'ordre du modèle, puis une ligne `material_element ID E_Pa nu` par
cellule explicitement affectée, par ID croissant, avant `fix`/`force`.
En déformations planes uniquement, une ligne `plane_strain` suit immédiatement
`material E_Pa nu`, avant le premier nœud. En axisymétrique, la ligne
`thickness` est omise, une ligne `axisymmetric` suit immédiatement `material`,
et aucune ligne `expansion`/`temperature` n'est émise.
Un recouvrement compatible produit une seule ligne. Les groupes physiques restent dans
le modèle JSON pour l'édition et ne sont pas écrits dans l'entrée `plane`.
`to_plane_text()` refuse tout modèle invalide. Les nombres sont écrits avec
`repr(float)` comme le fait l'API Python `catory.PlaneModel.to_text()`.
Avec un chargement thermique, l'export ajoute
`expansion alpha_per_K T_ref` après `material` (et `plane_strain`) et une
ligne `temperature node_id T_K` par nœud avant `fix`/`force`. Sans chargement
thermique, le texte est strictement inchangé.

## Vérifier la provenance avant comparaison

En déformations planes, le paquet de provenance v2 embarque le résultat
`CATORY-EDITOR-RESULT 2` dans `result_v2`. Il contient l'énergie élastique
(`ENERGY`, J) et la contrainte `szz` utilisée pour le von Mises 3D.
`--check-mechanics` vérifie aussi ces grandeurs et l'équilibre. La comparaison
CSV exige la même hypothèse des deux côtés, même avec `--match-exact`.
Voir [le contrat de calcul](SOLVE.md).

Le V1 nu, sans paquet de provenance, ne distingue pas toujours deux calculs.
Par exemple, 1 000 N multipliés par 2 et 2 000 N multipliés par 1 peuvent
donner exactement les mêmes octets. Conserver les modèles attendus et
produire les paquets dès le calcul.

```sh
python3 ui/editor/run.py solve model.json 1 a.txt --bundle a.json --role A
python3 ui/editor/run.py solve model.json 0.5 b.txt --bundle b.json --role B
python3 ui/editor/run.py verify-bundle --model model.json --factor 1 --bundle a.json --role A --result a.txt
python3 ui/editor/run.py verify-ab \
  --model-a model.json --factor-a 1 --bundle-a a.json --result-a a.txt \
  --model-b model.json --factor-b 0.5 --bundle-b b.json --result-b b.txt \
  --check-mechanics --extract-a vue-a.txt --extract-b vue-b.txt
```

Utiliser les deux extractions après succès. Le paquet JSON
`catory-editor-provenance` v1 lie rôle, modèle complet, facteur et V1 par
SHA-256 **non authentifié**. Une personne pouvant tout réécrire peut aussi
recalculer ces empreintes. Un ancien V1 nu ne peut jamais être certifié
rétroactivement. Voir [le contrat et les options](SOLVE.md#provenance-et-comparaison-ab).

## Exemple analytique reproductible

`ui/editor/examples/traction_strip.msh` est une bande 1000 × 200 mm (épaisseur
10 mm, acier E = 210 GPa, ν = 0,3), maillage T3 à 2 triangles, en millimètres.
Le script suivant importe en `mm`, fixe le bord gauche en x, le coin inférieur
gauche en y, applique 42 kN répartis sur les deux nœuds du bord droit (21 kN
chacun), vérifie l'aller-retour JSON et écrit `model.json` et `model.plane.txt` :

```sh
python3 ui/editor/examples/traction_strip.py /tmp/catory-editor-example
```

Solution analytique en traction uniaxiale plane (exacte aux nœuds pour ce T3) :

- contrainte `σxx = F / (H t) = 21 MPa` ;
- déplacement `ux(x) = σxx x / E`, donc `ux(1 m) = 1e-4 m` (0,1 mm) ;
- contraction `uy(y) = -ν σxx y / E`, donc `uy(0,2 m) = -6e-6 m`.

Le test contrôle aussi les charges nodales par équilibre indépendant :
21 kN en x sur chacun des deux nœuds du bord droit, résultante 42 kN,
moment `-4,2 kN·m` par rapport à l'origine, aucun effort transverse.

## Exemple Gmsh 2D multi-éléments : poutre console

`ui/editor/examples/cantilever_2d.msh` décrit une poutre console
1000 × 200 mm (épaisseur 10 mm) en maillage Gmsh 2.2 ASCII millimétrique :
grille régulière 8 × 2 (27 nœuds, 32 triangles T3 positifs non dégénérés),
groupes physiques `clamp` (2 segments à `x = 0`), `tip_load` (2 segments à
`x = 1000 mm`) et `beam` (32 triangles). Le script
`ui/editor/examples/cantilever_2d.py DOSSIER_SORTIE` importe en `mm`, encastre
`clamp` (`ux = uy = 0`), applique `F_y = -10 000 N` par
`force_group("tip_load", "y", -10000.0, mode="edge_traction")` — répartition
exacte `-2500, -5000, -2500 N` et équilibre global `-10 000 N` /
`-10 000 N·m` —, vérifie `validate_ready_for_solve()` et l'aller-retour JSON,
puis écrit les variantes A (acier `E = 210 GPa`) et B (aluminium
`E = 70 GPa`) : `model-a.json`, `model-a.plane.txt`, `model-b.json`,
`model-b.plane.txt`. La référence analytique imprimée est Euler-Bernoulli
`delta_eb = F L^3 / (3 E I)` avec `I = t H^3 / 12`.

## Choix et cas valides

- Bibliothèque standard seule, comme le pont `ui/bridge` : aucune dépendance,
  aucun calcul, aucun binaire Blood. Le modèle est un JSON versionné lisible,
  éditable via `EditorModel`, et l'entrée `plane` est produite sans état
  caché. Les identifiants Gmsh non contigus sont renumérotés `1..n` dans
  l'ordre du fichier (nœuds puis triangles de type 2) ; les identifiants
  d'éléments de bord ne décalent pas les triangles.
- Sont valides : un maillage avec nœuds non contigus, coordonnées `z`
  constantes (même non nulles), retours CRLF, lignes blanches entre sections,
  noms physiques entre guillemets avec espaces, groupes de nœuds (type 15),
  d'arêtes (type 1) et de cellules (type 2), tags physiques numériques sans
  `$PhysicalNames`, triangles d'orientation quelconque sans doublon, modèle
  JSON avec contraintes et charges répétées. L'exemple `traction_strip.msh`
  couvre les unités `mm`, les groupes `bottom_left`/`left`/`right`/`body` et
  l'aller-retour complet.
- Les tests unitaires couvrent l'aller-retour JSON exact (flottants compris),
  l'égalité octet pour octet avec `catory.PlaneModel.to_text()`, les erreurs
  de format, de compteurs, de types d'éléments, de connectivité, de groupes et
  d'unités (`cm`, `in`, unités JSON altérées), le seuil réel de
  dégénérescence et les diagnostics d'ambiguïté, les sous-flux numériques et
  zéros exacts, les chiffres Unicode refusés, les collisions de chemins,
  l'écriture multi-cible sans cible absente, les interruptions et la
  restauration `.bak`, les noms surrogate et entiers géants, l'imbrication
  JSON profonde, les erreurs d'écriture et les codes de sortie CLI. Ils
  couvrent aussi `force_group` (`per_node`, `total_uniform`, `edge_traction`
  sur bord non uniforme et refus atomiques), les suppressions et le CRUD des
  groupes, `validate_ready_for_solve`, les superpositions géométriques T3
  (`test_overlap.py` et `RealOverlapTests`), la conformité facultative des
  interfaces (`test_conformity.py`) et son export (`test_conformity_svg.py`),
  ainsi que le cas `cantilever_2d`
  (import, équilibre, aller-retour JSON et variantes A/B).
  Les assertions XML seules ne vérifient pas le rendu. Pour contrôler la
  lisibilité des repères, ouvrir le SVG et l’inspecter aussi en niveaux de gris.

## Refus et limites

- Seule la commande `solve` lance le solveur Blood.
- Matériau élastique isotrope en contraintes planes, déformations planes ou
  axisymétrique (`E > 0`, `-1 < nu < 0.5`), épaisseur unique `> 0` (inutilisée
  en axisymétrique). Dilatation thermique isotrope globale (`alpha` unique,
  températures nodales) persistée en v6, éditée et exportée vers `plane` et
  VTU, hors axisymétrique où `plane` la refuse. En axisymétrique, pressions,
  forces volumiques, gravité et mode `edge_traction` sont explicitement
  refusés faute d'intégration `2*pi*r`. Pas de plasticité, d'`expansion_element`
  par cellule, d'AT2, d'endommagement, de contact, d'anisotropie, d'éléments
  quadratiques ni de 3D. Les refus propres aux quadrangles sont listés dans
  [Maillages Q4](#maillages-q4).
- Les fichiers Gmsh version 4.1, binaires, non planaires ou avec sections
  supplémentaires sont refusés explicitement ; aucun champ n'est ignoré
  silencieusement hormis les tags Gmsh au-delà du tag physique et `z` constant.
- Groupes : un nom ne peut être utilisé que pour une seule dimension ; une
  arête de groupe doit être l'arête d'un triangle ; tout nœud doit appartenir
  à au moins un triangle ; un triangle doit être non dégénéré au critère de
  `plane`. Un nom physique déclaré mais sans élément est refusé. Sans
  `$PhysicalNames`, le nom est le tag numérique en texte : un même entier
  utilisé à la fois en 1D (arêtes) et en 2D (cellules), ou pour deux tags
  différents, est donc ambigu et refusé ; les tags numériques 1D et 2D sans
  noms doivent rester distincts (c'est une limite du format de noms de groupe
  à espace unique). Les groupes ne sont pas écrits dans l'entrée `plane`.
- Nombres : seuls les chiffres ASCII sont acceptés (les chiffres Unicode sont
  refusés dans les nombres, entiers et tags Gmsh). Un jeton décimal non nul
  hors plage normale `f64` est refusé, même s'il arrondit à zéro ou à un
  sous-normal (`1e-400`, `1e-320`, ou produit d'une conversion `mm`). Les
  zéros exacts restent nuls.
- Écriture : en cas d'échec ou d'interruption Python, les anciennes cibles
  sont restaurées et les temporaires nettoyés au mieux ; une restauration
  impossible ou interrompue laisse le `.bak` nécessaire et son chemin est
  signalé lorsque l'exception peut porter une note. Une sortie unique
  interrompue après son remplacement reste nouvelle et complète. Un modèle ou
  un maillage invalide n'écrit aucune cible. Un arrêt brutal laisse chaque
  cible ancienne ou nouvelle sans la supprimer, avec d'éventuels `.tmp`/`.bak`
  résiduels. Aucune collision avec l'entrée ou entre sorties n'est permise.
