# Structures : portiques et treillis 2D/3D (statique, modal, flambement, dynamique, FRF)

Ce guide couvre la suite complète d'analyse structurale Python livrée avec le
paquet :

- **Portiques / poutres** : `catory.frame2d` (`solve_frame_2d`), `frame3d`
  (`solve_frame_3d`), `frame_modal` (`solve_frame_modal_2d`), `frame_modal3d`
  (`solve_frame_modal_3d`), `frame_buckling` (`solve_frame_buckling_2d`),
  `frame_buckling3d` (`solve_frame_buckling_3d`), `frame_dynamics`
  (`solve_frame_dynamics_2d`, `solve_frame_dynamics_3d`) et `frame_harmonic`
  (`solve_frame_harmonic_2d`, `solve_frame_harmonic_3d`) ;
- **Treillis** : `catory.truss` (`solve_truss_2d`, `solve_truss_3d`),
  `truss_modal` (`solve_truss_modal_2d`, `solve_truss_modal_3d`),
  `truss_buckling` (`solve_truss_buckling_2d`, `solve_truss_buckling_3d`) et
  `truss_dynamics` (`solve_truss_dynamics_2d`, `solve_truss_dynamics_3d`,
  `solve_truss_harmonic_2d`, `solve_truss_harmonic_3d`).

Tous sont écrits en Python standard, sans dépendance externe et sans appel aux
binaires Blood. Ils reposent sur une factorisation dense de Cholesky (états
statiques et dynamique transitoire), une diagonalisation cyclique de Jacobi
(problèmes aux valeurs propres modaux et flambement) ou une élimination de
Gauss complexe avec pivotage partiel (FRF harmoniques), avec des limites
explicites de degrés de liberté libres. Les indices Python commencent à 0. Les
unités sont SI : longueurs en m, forces en N, moments en N·m, modules en Pa,
masses volumiques en kg/m³, déplacements en m, rotations en rad, fréquences en
Hz, pulsations en rad/s, énergies en J.

## Portiques 2D (`catory.frame2d`)

### Modèle et conventions

Un nœud porte trois degrés de liberté `(ux, uy, rz)` : translations en m et
rotation en rad. Un élément est une barre-poutre d'Euler-Bernoulli droite à
six degrés de liberté locaux `(u_i, v_i, theta_i, u_j, v_j, theta_j)`.

`FrameMember2D` est un dataclass gelé :

```text
FrameMember2D(
    node_i, node_j,
    young_Pa, area_m2, inertia_m4,
    distributed_t_N_m=0.0,
    distributed_n_N_m=0.0,
)
```

- `young_Pa > 0`, `area_m2 > 0`, `inertia_m4 > 0` (Pa, m², m⁴) ; une valeur
  non finie, booléenne ou non positive lève `ModelError`.
- `node_i != node_j` et les deux indices doivent être dans le maillage ; des
  nœuds coïncidents donnent une longueur nulle et lèvent `ModelError`.
- `distributed_t_N_m` est une charge répartie axiale uniforme en N/m le long de
  l'axe local `i -> j` (positive dans le sens `i -> j`).
- `distributed_n_N_m` est une charge répartie transversale uniforme en N/m
  normale à l'axe local, positive vers la gauche de `i -> j` (pour un élément
  horizontal `i -> j` dirigé vers `+x`, elle est orientée vers `+y`).

Les matrices locales sont exactes : rigidité axiale `EA/L`, termes de flexion
`12EI/L³`, `6EI/L²`, `4EI/L`, `2EI/L`, chargés en `T^T K_loc T`. Les charges
réparties sont converties en charges nodales cohérentes exactes :
`q_t L/2` axialement, `q_n L/2` et moments `± q_n L²/12` en flexion. Les forces
d'extrémité par élément sont exactement
`f_int_loc = K_loc u_loc - f_eq_loc`, ce qui inclut les moments d'encastrement
des charges réparties.

### Résolution

```text
solve_frame_2d(
    nodes,
    members,
    *,
    fixed_dofs=(),
    nodal_forces=None,
) -> FrameResult2D
```

- `nodes` : séquence de `(x, y)` en m.
- `members` : séquence non vide de `FrameMember2D`.
- `fixed_dofs` : soit un mapping `{(node, axis): valeur}` où `axis` vaut
  `"x"`, `"y"`, `"rz"` (ou `0`, `1`, `2`) et `valeur` est un déplacement en m
  ou une rotation en rad **éventuellement non nul**, soit un itérable de paires
  `(node, axis)` pour des appuis homogènes nuls. Des valeurs prescrites
  différentes pour un même DDL lèvent `ModelError`.
- `nodal_forces` : mapping `{(node, axis): valeur}` en N pour une translation ou
  N·m pour un moment ; les contributions d'une même clé sont sommées, et les
  forces imposées sur un DDL fixé n'entrent pas dans le second membre libre
  (réactions).
- Chaque composante connexe doit bloquer ses trois modes de corps rigide
  (deux translations et une rotation) : un mode libre, un nœud isolé ou un
  mécanisme lève `ModelError`. Un nœud isolé (sans élément) est refusé même si
  ses DDL sont fixés.
- **Limite dense : 300 DDL libres** (`DENSE_DOF_LIMIT = 300`) ; au-delà,
  `ModelError`. Il faut au moins un DDL libre.

### Résultat et exceptions

`FrameResult2D` est gelé et expose :

| Champ | Unité / contenu |
| --- | --- |
| `displacements` | tuple de `(ux, uy, rz)` par nœud, m et rad |
| `reactions` | tuple de `(Rx, Ry, Mz)` par nœud, N et N·m (nuls sur les DDL libres) |
| `element_forces` | tuple de `FrameElementResult2D` dans l'ordre des membres |
| `relative_residual` | résidu relatif `||K u - f||` sur les DDL libres |
| `equilibrium_N` | norme `hypot` du déséquilibre global en force (N) |
| `moment_equilibrium_N_m` | déséquilibre global en moment (N·m) |
| `n_nodes`, `n_elements`, `n_free_dofs` | compteurs entiers |

`FrameElementResult2D` porte `element` (indice 0-based), `length_m`, et les six
forces locales d'extrémité `axial_i_N`, `shear_i_N`, `moment_i_N_m`,
`axial_j_N`, `shear_j_N`, `moment_j_N_m` (N et N·m) dans les axes locaux
`i -> j`. Pour un élément tractionné, `axial_j_N` est positif en traction et
`axial_i_N` vaut l'opposé. Tous les résultats exposent `to_dict()` (JSON strict,
sans NaN ni infini).

Erreurs : `ModelError` pour tout argument, géométrie, appui, indice ou limite
de DDL invalide, ainsi que pour un mécanisme ou un mode de corps rigide non
contraint (matrice `K_ff` non strictement définie positive ou singulière).
`SolveFailed` pour un débordement/sous-débordement numérique, une valeur non
finie, un résidu relatif `> 1e-10` ou un déséquilibre global supérieur à
`1e-8` fois l'échelle des forces/moments.

### Exemple exécutable

```python
import math
import catory

E, A, I, L = 210e9, 0.01, 1e-4, 2.0
result = catory.solve_frame_2d(
    [(0.0, 0.0), (L, 0.0)],
    [catory.FrameMember2D(0, 1, E, A, I)],
    fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
    nodal_forces={(1, "y"): 1000.0},
)
expected_uy = 1000.0 * L ** 3 / (3.0 * E * I)
print(math.isclose(result.displacements[1][1], expected_uy, rel_tol=1e-12))
print(result.element_forces[0].moment_i_N_m)   # -P L
print(result.reactions[0])                     # réactions en N et N.m
print(result.n_free_dofs, result.relative_residual)

# Poutre bi-encastrée sous charge transversalement répartie : moment
# d'encastrement exact ±q L²/12 et flèche à mi-portée q L⁴/(384 E I).
q = -1200.0
result = catory.solve_frame_2d(
    [(0.0, 0.0), (L / 2.0, 0.0), (L, 0.0)],
    [
        catory.FrameMember2D(0, 1, E, A, I, distributed_n_N_m=q),
        catory.FrameMember2D(1, 2, E, A, I, distributed_n_N_m=q),
    ],
    fixed_dofs={
        (0, "x"): 0.0, (0, "y"): 0.0, (0, "rz"): 0.0,
        (2, "x"): 0.0, (2, "y"): 0.0, (2, "rz"): 0.0,
    },
)
print(result.displacements[1][1])
print(result.element_forces[0].moment_i_N_m)
```

## Portiques 3D (`catory.frame3d`)

### Modèle et repère local

Chaque nœud porte six degrés de liberté `(ux, uy, uz, rx, ry, rz)` :
translations en m et rotations droitières en rad. Un élément droit à douze
degrés de liberté locaux combine axial, torsion de Saint-Venant et flexion
d'Euler-Bernoulli dans les deux plans principaux.

`FrameMember3D` est un dataclass gelé :

```text
FrameMember3D(
    node_i, node_j,
    young_Pa, shear_Pa,
    area_m2, iy_m4, iz_m4, j_torsion_m4,
    ref_up=(0.0, 0.0, 1.0),
    distributed_x_N_m=0.0,
    distributed_y_N_m=0.0,
    distributed_z_N_m=0.0,
)
```

- `young_Pa > 0`, `shear_Pa > 0`, `area_m2 > 0`, `iy_m4 > 0`, `iz_m4 > 0`,
  `j_torsion_m4 > 0` : modules en Pa, section en m², inerties en m⁴.
- `iy_m4` gouverne la flexion dans le plan local `(e_x, e_z)` (rotation `ry`),
  `iz_m4` la flexion dans le plan `(e_x, e_y)` (rotation `rz`).
- Le repère local est construit à partir de `i -> j` :
  `e_x = (p_j - p_i)/L`, `e_y = normalise(ref_up × e_x)`,
  `e_z = e_x × e_y`, avec `det([e_x, e_y, e_z]) = +1`. `ref_up` doit être un
  triplet fini non nul et non colinéaire à l'axe de l'élément ; pour un poteau
  vertical (axe `z`), le `ref_up` par défaut `(0, 0, 1)` est colinéaire et
  lève `ModelError` : fournir par exemple `ref_up=(1.0, 0.0, 0.0)` ou
  `(0.0, 1.0, 0.0)`.
- `distributed_x_N_m`, `distributed_y_N_m`, `distributed_z_N_m` sont des charges
  réparties uniformes en N/m dans le **repère local** de l'élément. Elles sont
  converties en forces nodales cohérentes `q L/2` et en moments
  `M_z,i = + q_y L²/12`, `M_z,j = - q_y L²/12`,
  `M_y,i = - q_z L²/12`, `M_y,j = + q_z L²/12`.

### Résolution et résultat

```text
solve_frame_3d(nodes, members, fixed_dofs=(), nodal_forces=None) -> FrameResult3D
```

`fixed_dofs` accepte un mapping `{(node, axis): valeur}` (déplacements/rotations
non nuls autorisés) ou un itérable de paires `(node, axis)` homogènes ;
`axis` vaut `"x"`, `"y"`, `"z"`, `"rx"`, `"ry"`, `"rz"` ou `0..5`.
`nodal_forces` associe une force en N ou un moment en N·m à `(node, axis)`.
Chaque composante connexe doit bloquer ses six modes de corps rigide. La
matrice est assemblée en `T^T K_loc T` avec `T = diag(R, R, R, R)`.

`FrameResult3D` (gelé) expose `displacements` (six composantes par nœud),
`reactions` (six composantes par nœud, N et N·m), `element_forces` (tuple de
`FrameElementResult3D`), `relative_residual`, `equilibrium_N` (max des résidus
de force), `moment_equilibrium_N_m` (max des résidus de moment), `n_nodes`,
`n_elements`, `n_free_dofs` et `to_dict()`.

`FrameElementResult3D` porte `element`, `length_m`, `forces_i` et `forces_j`,
chacun tuple de six composantes locales `(N, V_y, V_z, T, M_y, M_z)` en N et
N·m, calculées par `f_int_loc = K_loc u_loc - f_eq_loc` dans le repère local
`(e_x, e_y, e_z)`.

**Limite dense : 300 DDL libres** (`DENSE_DOF_LIMIT = 300`) ; au moins un DDL
libre. `ModelError` pour entrées invalides, géométrie dégénérée, `ref_up`
colinéaire, nœud isolé, mécanisme/mode rigide non contraint ou limite
dépassée. `SolveFailed` pour valeurs sous-normales non résolues (forces nodales
ou déplacements prescrits), débordements, résidu relatif `> 1e-10` ou
déséquilibre global supérieur à `1e-8` de l'échelle.

```python
import math
import catory

E, G, A = 210e9, 80e9, 0.01
IY, IZ, J, L = 2e-5, 3e-5, 5e-5, 2.0
result = catory.solve_frame_3d(
    [(0.0, 0.0, 0.0), (L, 0.0, 0.0)],
    [catory.FrameMember3D(0, 1, E, G, A, IY, IZ, J)],
    fixed_dofs={(0, axis): 0.0
                for axis in ("x", "y", "z", "rx", "ry", "rz")},
    nodal_forces={(1, "y"): 1000.0, (1, "rx"): 500.0},
)
uy, rx = result.displacements[1][1], result.displacements[1][3]
print(math.isclose(uy, 1000.0 * L ** 3 / (3.0 * E * IZ), rel_tol=1e-12))
print(math.isclose(rx, 500.0 * L / (G * J), rel_tol=1e-12))
print(result.element_forces[0].forces_i)
print(result.relative_residual, result.equilibrium_N)
```

## Sections transversales (`catory.sections`)

Le module `catory.sections` fournit six sections standard sous forme de
dataclass gelée `CrossSection`. Les longueurs sont en m, les aires en m², les
moments d'inertie et la constante de torsion en m⁴, les modules élastiques en
m³ et les rayons de giration en m. Les axes suivent `frame2d`/`frame3d` :
`iy_m4` est le moment d'inertie par rapport à l'axe centroïde horizontal `y`,
`iz_m4` par rapport à l'axe centroïde vertical `z` (un `height_m >= width_m`
ne garantit donc pas `iy_m4 >= iz_m4` pour toute forme, par exemple une section
en T à semelle large et âme mince).

Champs de `CrossSection` : `shape` (`"rectangle"`, `"hollow_rectangle"`,
`"circle"`, `"tube"`, `"i_beam"` ou `"t_section"`), `area_m2`, `iy_m4`,
`iz_m4`, `j_torsion_m4` (constante de Saint-Venant `J`), `wy_el_m3` et
`wz_el_m3` (modules élastiques minimaux, fibre extrême la plus éloignée),
`ry_m` et `rz_m` (`sqrt(Iy/A)`, `sqrt(Iz/A)`), `centroid_z_m` (distance
verticale du bas de la section au centroïde), `height_m` et `width_m`.
Toutes les valeurs sont finies, strictement positives et normales ; la
validation vérifie aussi `centroid_z_m <= height_m` et `J <= Iy + Iz` (à une
tolérance numérique de `1e-12`). `to_dict()` renvoie les douze champs en JSON
strict et rejette toute valeur non flottante, NaN, infinie, non positive,
sous-normale ou violant ces bornes (`centroid_z_m <= height_m`, `J <= Iy + Iz`).

Constructeurs (arguments uniquement par mot-clé, longueurs en m) :

```text
rectangle_section(*, width_m, height_m) -> CrossSection
hollow_rectangle_section(*, width_m, height_m, wall_thickness_m) -> CrossSection
circle_section(*, diameter_m) -> CrossSection
tube_section(*, outer_diameter_m, wall_thickness_m) -> CrossSection
i_beam_section(*, height_m, flange_width_m, web_thickness_m, flange_thickness_m) -> CrossSection
t_section(*, height_m, flange_width_m, web_thickness_m, flange_thickness_m) -> CrossSection
```

- **Rectangle** : `A = b h`, `Iy = b h³/12`, `Iz = h b³/12`. La torsion `J`
  est la série de Fourier exacte de Saint-Venant pour le rectangle, de côté
  court `a` et de côté long `b` :
  `J = a³ b [1/3 - (64/pi⁵)(a/b) sum_{n impair} tanh(n pi b/(2a))/n⁵]`,
  évaluée avec la queue haute précision de `sum 1/n⁵` sur les entiers impairs.
- **Rectangle creux** : paroi uniforme `t` strictement inférieure à la moitié
  de `width_m` et de `height_m`. `A = 2 t (b + h - 2 t)`,
  `Iy = (b h³ - (b - 2 t)(h - 2 t)³)/12` et
  `Iz = (h b³ - (h - 2 t)(b - 2 t)³)/12`, calculés exactement en
  `Fraction`. La torsion est la formule de Bredt-Batho en cellule fermée
  `J = 4 A_m² t / P_m` avec `A_m = (b - t)(h - t)` et
  `P_m = 2(b + h - 2 t)` (exacte à la limite parois minces).
- **Cercle** : `A = pi D²/4`, `Iy = Iz = pi D⁴/64`, `J = 2 Iy = pi D⁴/32`.
- **Tube** : paroi uniforme `t` strictement inférieure à `D/2`, diamètre
  intérieur `d = D - 2 t`. Les propriétés polynomiales sont évaluées
  exactement en `Fraction` avec la forme factorisée
  `D⁴ - d⁴ = (D - d)(D + d)(D² + d²)` (aucune annulation catastrophique même
  pour `t / D = 1e-10`), puis `A = pi(D² - d²)/4`,
  `Iy = Iz = pi(D⁴ - d⁴)/64` et `J = 2 Iy`.
- **Poutre en I** : deux membrures égales et âme centrée, avec
  `web_thickness_m < flange_width_m` et `flange_thickness_m < height_m / 2`.
  Hauteur d'âme `h_w = h - 2 t_f`, `A = 2 b_f t_f + h_w t_w`,
  `Iy = (b_f h³ - (b_f - t_w) h_w³)/12`,
  `Iz = (2 t_f b_f³ + h_w t_w³)/12`, centroïde `h/2`. La torsion est la somme
  exacte des constantes de Saint-Venant des rectangles constitutifs :
  `J = 2 J_rect(b_f, t_f) + J_rect(t_w, h_w)`, qui tend vers
  `(2 b_f t_f³ + h_w t_w³)/3` pour parois minces et respecte toujours
  `0 < J <= Iy + Iz`.
- **Section en T** : semelle supérieure et âme centrée, avec
  `web_thickness_m < flange_width_m` et `flange_thickness_m < height_m`.
  Hauteur d'âme `h_w = h - t_f`, aires `A_f = b_f t_f` et `A_w = t_w h_w`,
  `A = A_f + A_w`. Le centroïde est mesuré depuis le bas de l'âme :
  `z_c = (A_f (h - t_f/2) + A_w h_w/2) / A`. `Iy` est la somme exacte par le
  théorème des axes parallèles (sans soustraction de grands termes) :
  `Iy = b_f t_f³/12 + A_f (z_c - (h - t_f/2))² + t_w h_w³/12 + A_w (z_c - h_w/2)²`,
  et `Iz = (t_f b_f³ + h_w t_w³)/12`. La torsion est
  `J = J_rect(b_f, t_f) + J_rect(t_w, h_w)`, qui tend vers
  `(b_f t_f³ + h_w t_w³)/3` pour parois minces et respecte toujours
  `0 < J <= Iy + Iz`.

Les propriétés polynomiales sont évaluées en arithmétique rationnelle exacte
(`Fraction`, directement sur les entrées pour les rectangles creux et tubes, ou
après redimensionnement en puissance de deux pour les autres formes), avec rejet
de tout débordement, sous-débordement ou résultat sous-normal (`ModelError`). Toute longueur non
finie, booléenne ou non positive, toute épaisseur hors domaine ou tout conflit
d'invariants lève `ModelError`.

```python
import math
import catory

E, G, L = 210e9, 80e9, 3.0
beam = catory.i_beam_section(
    height_m=0.20, flange_width_m=0.12,
    web_thickness_m=0.008, flange_thickness_m=0.012)
post = catory.rectangle_section(width_m=0.10, height_m=0.20)
result = catory.solve_frame_3d(
    [(0.0, 0.0, 0.0), (L, 0.0, 0.0), (2.0 * L, 0.0, 0.0)],
    [
        catory.FrameMember3D(
            0, 1, E, G, beam.area_m2, beam.iy_m4, beam.iz_m4,
            beam.j_torsion_m4),
        catory.FrameMember3D(
            1, 2, E, G, post.area_m2, post.iy_m4, post.iz_m4,
            post.j_torsion_m4),
    ],
    fixed_dofs={(0, axis): 0.0
                for axis in ("x", "y", "z", "rx", "ry", "rz")},
    nodal_forces={(2, "z"): -1000.0},
)
P = -1000.0
expected_uz = P * L ** 3 / (3.0 * E) * (7.0 / beam.iy_m4 + 1.0 / post.iy_m4)
print(math.isclose(result.displacements[2][2], expected_uz, rel_tol=1e-12))
print(result.relative_residual, result.equilibrium_N)
print(beam.j_torsion_m4 <= beam.iy_m4 + beam.iz_m4)
```

## Treillis 2D et 3D (`catory.truss`)

### Modèle

Un treillis est constitué de barres articulées à deux nœuds, sans moment et
sans cisaillement. Chaque barre porte une raideur axiale unique `EA/L` et une
déformation thermique libre éventuelle.

```text
TrussMember(node_i, node_j, young_Pa, area_m2, thermal_strain=0.0)
```

- `young_Pa > 0` (Pa), `area_m2 > 0` (m²) ; `thermal_strain` est sans
  dimension et vaut `alpha * delta_T`. Par défaut il est nul.
- La raideur élastique est `EA/L` et la force thermique équivalente est
  `E A thermal_strain`. L'effort axial mécanique vaut
  `axial_force_N = E A (axial_strain - thermal_strain)`, positif en traction ;
  `axial_strain` est la déformation axiale géométrique totale (déplacement
  relatif projeté divisé par `L`).
- Les longueurs et directions sont calculées par différences directes de
  coordonnées, ce qui rend la translation par `2**52` exacte.

### Solveurs et résultats

```text
solve_truss_2d(nodes, members, *, fixed_dofs=(), nodal_forces=None) -> TrussResult
solve_truss_3d(nodes, members, *, fixed_dofs=(), nodal_forces=None) -> TrussResult
```

En 2D les nœuds sont `(x, y)` et les axes `"x"`, `"y"` (ou `0`, `1`) ; en 3D
les nœuds sont `(x, y, z)` et les axes `"x"`, `"y"`, `"z"` (ou `0`, `1`, `2`).
`fixed_dofs` accepte un mapping `{(node, axis): valeur}` (déplacements prescrits
non nuls autorisés) ou un itérable de paires homogènes nulles ; `nodal_forces`
est un mapping `{(node, axis): force}` en N, les contributions répétées étant
sommées via `fsum`. Chaque composante connexe doit être stable : un mécanisme,
un nœud isolé ou une barre de longueur nulle lève `ModelError`.

`TrussResult` (gelé) expose :

| Champ | Unité / contenu |
| --- | --- |
| `dim` | `2` ou `3` |
| `displacements` | tuple de `(ux, uy)` ou `(ux, uy, uz)` par nœud, m |
| `reactions` | tuple de forces nodales par nœud, N (nulles sur DDL libres) |
| `element_forces` | tuple de `TrussElementResult` dans l'ordre des barres |
| `relative_residual` | résidu relatif sur les DDL libres |
| `equilibrium_N` | norme du déséquilibre global en force, N |
| `moment_equilibrium_N_m` | moment global résiduel, N·m (autour de `nodes[0]` ; en 3D norme des trois composantes) |
| `n_nodes`, `n_elements`, `n_free_dofs` | compteurs |

`TrussElementResult` porte `element` (0-based), `length_m`, `axial_force_N`
(N), `axial_stress_Pa` (Pa, soit `E * (axial_strain - thermal_strain)`) et
`axial_strain` (déformation totale, sans dimension). Les résultats exposent
`to_dict()` (JSON strict).

**Limite dense : 300 DDL libres** (`DENSE_DOF_LIMIT = 300`) dans les deux
dimensions, au moins un DDL libre. `ModelError` pour entrées invalides,
géométrie dégénérée, mécanisme/mode de corps rigide non contraint, limite
dépassée, ou valeurs de chargement/appui non finies. `SolveFailed` pour
débordement/sous-débordement (par exemple une rigidité `EA/L` ou un effort
thermique hors plage f64), valeurs sous-normales non résolues, résidu relatif
`> 1e-10` ou équilibre global hors tolérance `1e-8` relative.

### Exemples exécutables

```python
import catory

E, A, P = 210e9, 0.01, 1000.0
L, H = 8.0, 3.0
result = catory.solve_truss_2d(
    [(0.0, 0.0), (L, 0.0), (L / 2.0, H)],
    [
        catory.TrussMember(0, 1, E, A),
        catory.TrussMember(0, 2, E, A),
        catory.TrussMember(1, 2, E, A),
    ],
    fixed_dofs=[(0, "x"), (0, "y"), (1, "y")],
    nodal_forces={(2, "y"): -P},
)
print([element.axial_force_N for element in result.element_forces])
print(result.reactions)
print(result.equilibrium_N, result.moment_equilibrium_N_m)
```

```python
import catory

E, A, P = 210e9, 0.01, 1000.0
nodes = [
    (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
]
members = [
    catory.TrussMember(0, 1, E, A),
    catory.TrussMember(1, 2, E, A),
    catory.TrussMember(2, 0, E, A),
    catory.TrussMember(0, 3, E, A),
    catory.TrussMember(1, 3, E, A),
    catory.TrussMember(2, 3, E, A),
]
fixed = [(node, axis) for node in (0, 1, 2)
         for axis in ("x", "y", "z")]
result = catory.solve_truss_3d(
    nodes, members, fixed_dofs=fixed,
    nodal_forces={(3, "x"): P, (3, "y"): 2.0 * P, (3, "z"): -P},
)
print([element.axial_force_N for element in result.element_forces])
print(result.displacements[3])
print(result.equilibrium_N, result.moment_equilibrium_N_m)
```

Dilatation thermique : en 2D, une barre `(0, 0)-(L, 0)` encastrée en `0`
(`x, y`) et guidée en `1` (`y`) avec `thermal_strain=theta` s'allonge librement
de `theta L` avec un effort nul ; deux barres colinéaires
`(0, 0)-(L/2, 0)-(L, 0)` encastrées aux deux extrémités (`0` et `2` en `x, y`)
et guidées au milieu (`1` en `y`) développent `axial_force_N = -E A theta` et
`axial_strain = 0` (le solveur exige au moins un DDL libre et aucun mécanisme).

## Analyse modale de portiques 2D (`catory.frame_modal`)

### Modèle et masses

`solve_frame_modal_2d` résout le problème aux valeurs propres
`K_ff phi = omega² M_ff phi` d'un portique 2D d'Euler-Bernoulli à trois DDL
par nœud `(ux, uy, rz)`.

```text
solve_frame_modal_2d(
    nodes,
    members,
    *,
    fixed_dofs=(),
    n_modes=6,
    mass_formulation="consistent",
    tol=1e-12,
) -> FrameModalResult2D
```

`members` est une séquence non vide de `FrameModalMember2D` :

```text
FrameModalMember2D(
    node_i, node_j,
    young_Pa, area_m2, inertia_m4, density_kg_m3,
)
```

avec `young_Pa`, `area_m2`, `inertia_m4`, `density_kg_m3` strictement positifs
(Pa, m², m⁴, kg/m³). `fixed_dofs` accepte un mapping `{(node, axis): 0.0}` ou
un itérable de paires `(node, axis)` ; seuls des déplacements **homogènes nuls**
sont admis (une valeur prescrite non nulle lève `ModelError`). Axes `"x"`,
`"y"`, `"rz"` ou `0`, `1`, `2`.

Deux formulations de masse sont disponibles, avec `m_el = rho A L` :

- `"consistent"` : masse cohérente exacte d'Euler-Bernoulli. En axial,
  `(m_el/6) [[2, 1], [1, 2]]` ; en flexion sur `(v_i, theta_i, v_j, theta_j)`,
  `(m_el/420) [[156, 22L, 54, -13L], [22L, 4L², 13L, -3L²],
  [54, 13L, 156, -22L], [-13L, -3L², -22L, 4L²]]`.
- `"lumped"` : `m_el/2` sur chacun des quatre DDL translationnels locaux
  (`u_i, v_i, u_j, v_j`) et une inertie de rotation strictement positive
  `m_el L²/420` sur chaque rotation (`theta_i, theta_j`), ce qui garde `M_ff`
  strictement définie positive même si toutes les translations sont fixées.

`total_mass_kg = sum(rho A L)` est identique pour les deux formulations. La
matrice `K_ff` doit être strictement définie positive (détection de mécanisme
par Cholesky normalisé, indépendante de `E` et de `tol`) : un mécanisme ou un
mode de corps rigide non contraint lève `ModelError`. `tol` doit vérifier
`0 < tol <= 1` ; la tolérance de Jacobi est plafonnée à `min(tol, 1e-12)` pour
que l'ordre spectral ne dépende pas d'un `tol` relâché. Chaque mode est
normalisé en masse (`phi^T M phi = 1`), affiné, ré-orthogonalisé, vérifié
(résidu relatif et M-orthonormalité `<= 1e-10`, sinon `SolveFailed`) et reçoit
un signe déterministe (plus grande composante libre positive). Les modes sont
triés par fréquence croissante.

### Résultat

`FrameModalResult2D` (gelé) expose `modes` (tuple de `FrameMode2D`),
`mass_formulation`, `n_nodes`, `n_elements`, `n_free_dofs`, `total_mass_kg`,
`max_m_orthogonality_error` et `to_dict()`. Chaque `FrameMode2D` porte
`mode_index` (1-based), `frequency_hz`, `omega_rad_s`, `displacements` (tuple
de `(ux, uy, rz)` par nœud, normalisé en masse), `max_amplitude_m` (maximum de
`hypot(ux, uy, rz)` sur les nœuds), `relative_residual` et `to_dict()`. Il
n'existe pas d'export VTU pour ce module.

**Limite dense : 240 DDL libres** (`DENSE_DOF_LIMIT = 240`) ; il faut au moins
un DDL libre et `1 <= n_modes <= n_free_dofs`, sinon `ModelError`. Un échec
numérique, un résidu ou une orthonormalité hors tolérance lève `SolveFailed`.

```python
import catory

E, A, I, RHO, L = 210e9, 0.01, 1e-4, 7850.0, 2.0
n = 8
nodes = [(L * i / n, 0.0) for i in range(n + 1)]
members = [
    catory.FrameModalMember2D(i, i + 1, E, A, I, RHO)
    for i in range(n)
]
result = catory.solve_frame_modal_2d(
    nodes, members,
    fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
    n_modes=3,
    mass_formulation="consistent",
)
print([round(mode.frequency_hz, 3) for mode in result.modes])
print(result.total_mass_kg, result.max_m_orthogonality_error)
print(result.modes[0].displacements[n], result.modes[0].relative_residual)
```

## Analyse modale de portiques 3D (`catory.frame_modal3d`)

`solve_frame_modal_3d` résout `K_ff phi = omega² M_ff phi` pour un portique 3D
d'Euler-Bernoulli à six DDL par nœud `(ux, uy, uz, rx, ry, rz)` (translations
en m, rotations droitières en rad). Les éléments sont des
`FrameModalMember3D` :

```text
FrameModalMember3D(
    n0, n1,
    young_Pa, shear_modulus_Pa,
    area_m2, inertia_y_m4, inertia_z_m4, torsion_J_m4,
    density_kg_m3,
    ref_axis=None,
)
```

`inertia_y_m4` gouverne la flexion dans le plan local `(e_x, e_z)` (rotation
`ry`) et `inertia_z_m4` la flexion dans `(e_x, e_y)` (rotation `rz`) ;
`torsion_J_m4` est la constante de torsion de Saint-Venant. Les propriétés de compatibilité
`node_i`/`node_j`, `shear_Pa`, `iy_m4`, `iz_m4`, `j_torsion_m4` sont exposées.
Le repère local est construit par différences directes de coordonnées puis
`e_x = (p_j - p_i)/L`, `e_y = normalise(ref_axis × e_x)`,
`e_z = e_x × e_y`, avec Gram-Schmidt et `det([e_x,e_y,e_z]) = +1`. Si
`ref_axis` est omis (`None`), un axe global non colinéaire est choisi
automatiquement ; un `ref_axis` fourni doit être non nul et non colinéaire à
l'élément (`ModelError` sinon).

```text
solve_frame_modal_3d(
    nodes, members,
    fixed_dofs=(),
    *,
    n_modes=6,
    mass_formulation="consistent",
    tol=1e-10,
    max_sweeps=60,
) -> FrameModalResult3D
```

`fixed_dofs` accepte un mapping homogène nul `{(node, axis): 0.0}` ou un
itérable de paires ; seuls des appuis homogènes nuls sont admis (`ModelError`
sinon). Axes `"x"`, `"y"`, `"z"`, `"rx"`, `"ry"`, `"rz"` ou `0..5`. Avec
`m_el = rho A L` :

- `"consistent"` : masse cohérente exacte d'Euler-Bernoulli. Axial
  `(m_el/6)[[2,1],[1,2]]` ; torsion autour de `e_x` avec l'inertie polaire
  **`I_p = inertia_y_m4 + inertia_z_m4`** (et non `torsion_J_m4`, qui ne sert
  qu'à la rigidité), soit `rho I_p L [[1/3,1/6],[1/6,1/3]]` ; flexion dans
  chaque plan principal avec la matrice de Hermite `m_el/420` (signes conjugués
  par `theta_y = -dw/dx` dans le plan `(x, z)`).
- `"lumped"` : masse diagonale strictement positive : `m_el/2` sur chaque
  translation, `m_el L²/420` sur chaque rotation de flexion (`ry`, `rz`),
  `rho I_p L/2` sur les rotations de torsion (`rx`).

Chaque composante connexe doit bloquer ses six modes de corps rigide
(`ModelError` sinon), `K_ff` doit être strictement définie positive, `1 <=
n_modes <= n_free_dofs`, `0 < tol <= 1`, `1 <= max_sweeps <= 100000`. La résolution passe par factorisation de Cholesky normalisée de `M_ff /
m_scale` et diagonalisation cyclique de Jacobi de tolérance `min(tol,
1e-12)` ; chaque mode
est normalisé en masse (`phi^T M phi = 1`), affiné, ré-orthogonalisé, vérifié
(résidu relatif et M-orthonormalité `<= 1e-10`, sinon `SolveFailed`) et reçoit
un signe déterministe. **Limite dense : 240 DDL libres** (`DENSE_DOF_LIMIT =
240`).

`FrameModalResult3D` (gelé) expose `modes` (tuple de `FrameMode3D`),
`total_mass_kg`, `mass_formulation`, `n_nodes`, `n_members`, `n_free_dofs`,
`n_requested_modes`, `max_relative_residual`, `max_orthogonality_error` et
`to_dict()`. Chaque `FrameMode3D` expose `mode_index` (1-based),
`frequency_Hz`, `angular_frequency_rad_s`, `period_s`, `generalized_mass_kg`,
`generalized_stiffness_N_m`, `relative_residual`, `displacements` (six-uplets
par nœud) et `to_dict()`. Il n'existe pas d'export VTU.

## Flambement linéaire de portiques 2D (`catory.frame_buckling`)

### Principe et charges axiales réparties

`solve_frame_buckling_2d` réutilise `FrameMember2D` (y compris ses charges
réparties `distributed_t_N_m` et `distributed_n_N_m`) et calcule :

1. l'état statique linéaire de pré-flambement via `solve_frame_2d`, avec les
   mêmes appuis homogènes nuls et les forces nodales `nodal_forces` ; la force
   axiale de référence de chaque élément est `N_e = axial_j_N` de
   `FrameElementResult2D` (positive en traction, négative en compression) ;
2. la matrice de rigidité géométrique cohérente exacte de l'élément
   d'Euler-Bernoulli sur les DDL de flexion `(v_i, theta_i, v_j, theta_j)` :
   pour une force axiale constante `N`,
   `K_g_loc = (N/(30 L)) [[36, 3L, -36, 3L], [3L, 4L², -3L, -L²],
   [-36, -3L, 36, -3L], [3L, -L², -3L, 4L²]]`, nulle sur les DDL axiaux ;
3. le problème généralisé `(K_ff + lambda K_g_ff) phi = 0`, dont les facteurs
   de charge critiques `lambda > 0` sont triés par ordre croissant.

Avec une charge axiale uniformément répartie `q_t`, l'effort normal varie
linéairement le long de l'élément entre `N_i = -axial_i_N` et
`N_j = axial_j_N` (forces d'extrémité exactes issues de l'état statique). Le
module décompose `N(xi) = N_moyen + delta_N (xi - 1/2)` et ajoute à la matrice
constante la matrice exacte du terme linéaire, obtenue par intégration
rationnelle exacte de `(xi - 1/2) h'_a(xi) h'_b(xi)` sur `[0, 1]` (c'est
la table `_GEOMETRIC_LINEAR_TEMPLATE` du module). Le résultat est invariant par
inversion de l'orientation de l'élément (`i -> j` avec `q_t` opposé donne le
même facteur critique). Pour une colonne console sous poids propre réparti,
cela converge vers la valeur classique `7.83734744 E I / L³` pour `q_t`
critique (ou `7.83734744 E I / L²` pour le poids total).

```text
solve_frame_buckling_2d(
    nodes,
    members,
    *,
    fixed_dofs=(),
    nodal_forces=None,
    n_modes=4,
    tol=1e-12,
) -> FrameBucklingResult2D
```

- `fixed_dofs` : mapping `{(node, axis): 0.0}` ou itérable de paires ; seuls
  des appuis **homogènes nuls** sont acceptés (`ModelError` sinon). Axes
  `"x"`, `"y"`, `"rz"` ou `0`, `1`, `2`.
- `nodal_forces` : mapping `{(node, axis): valeur}` en N ou N·m, ou `None`.
- Un chargement doit être présent : au moins une force nodale non nulle sur un
  DDL libre, ou au moins une charge répartie non nulle saisie dans les
  membres ; sinon `ModelError` (« the frame has no external load »). Un
  chargement de pure traction peut ne produire aucun mode positif, ce qui lève
  `ModelError`.
- `n_modes >= 1`, `n_modes <= n_free_dofs`, `0 < tol <= 1` ; la tolérance de
  Jacobi est plafonnée à `min(tol, 1e-12)`. Les seuls modes retenus vérifient
  `mu > 1e-12 * max(|mu|)` dans le problème normalisé, ce qui donne
  `lambda = (k_scale / g_scale) / mu > 0`. S'il existe moins de `n_modes`
  modes positifs, `ModelError`.
- La matrice `K_ff` doit être strictement définie positive (mécanisme ou mode
  rigide non contraint -> `ModelError`). Des rigidités `K` ou géométriques
  `K_g` sous-normales ou des résidus hors tolérance lèvent `SolveFailed` ;
  le résidu statique de pré-flambement, le résidu de chaque mode
  `||K phi + lambda K_g phi|| / (||K phi|| + ||lambda K_g phi||)` et la
  K-orthogonalité sont contrôlés à `1e-10` (`SolveFailed` sinon).

### Résultat

`FrameBucklingResult2D` (gelé) expose `modes` (tuple de
`FrameBucklingMode2D`), `n_nodes`, `n_elements`, `n_free_dofs`,
`static_relative_residual`, `max_k_orthogonality_error` et `to_dict()`. Chaque
`FrameBucklingMode2D` porte `mode_index` (1-based), `load_factor` (sans
dimension, positif), `displacements` (tuple de `(ux, uy, rz)` par nœud),
`max_amplitude_m` et `relative_residual`, plus `to_dict()`. Le mode est
normalisé par `max(|ux|, |uy|) = 1` sur tous les nœuds (repli sur
`max(|rz|) = 1` s'il n'a aucune composante translationnelle), avec un signe
déterministe (premier DDL global dans l'ordre des nœuds atteignant le maximum
absolu rendu positif) ; `max_amplitude_m = max hypot(ux, uy)` sur les nœuds.
Il n'existe pas d'export VTU pour ce module.

**Limite dense : 240 DDL libres** (`DENSE_DOF_LIMIT = 240`), au moins un DDL
libre.

### Exemples exécutables

```python
import math
import catory

E, A, I, L = 210e9, 0.01, 1e-4, 2.0
n = 8
nodes = [(L * i / n, 0.0) for i in range(n + 1)]
members = [
    catory.FrameMember2D(i, i + 1, E, A, I)
    for i in range(n)
]
result = catory.solve_frame_buckling_2d(
    nodes, members,
    fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
    nodal_forces={(n, "x"): -1.0},
    n_modes=2,
)
exact = math.pi ** 2 * E * I / (4.0 * L ** 2)
print(result.modes[0].load_factor, exact)
print(result.modes[0].displacements[n])
print(result.static_relative_residual, result.max_k_orthogonality_error)
```

```python
import catory

E, A, I, L = 210e9, 0.01, 1e-4, 2.0
n = 8
nodes = [(L * i / n, 0.0) for i in range(n + 1)]
# Colonne console sous poids propre uniformément réparti : q_t = -1e6 N/m.
members = [
    catory.FrameMember2D(
        i, i + 1, E, A, I, distributed_t_N_m=-1.0e6)
    for i in range(n)
]
result = catory.solve_frame_buckling_2d(
    nodes, members,
    fixed_dofs=[(0, "x"), (0, "y"), (0, "rz")],
    n_modes=1,
)
expected = 7.83734744 * E * I / (L ** 3) / 1.0e6
print(result.modes[0].load_factor, expected)
print(result.modes[0].relative_residual)
```

## Flambement linéaire de portiques 3D (`catory.frame_buckling3d`)

`solve_frame_buckling_3d` réutilise `FrameMember3D` (y compris ses charges
réparties locales `distributed_x_N_m`, `distributed_y_N_m`,
`distributed_z_N_m`) et calcule l'état statique de pré-flambement par
`solve_frame_3d` avec appuis homogènes nuls. Les efforts axiaux de référence
sont extraits des forces locales d'extrémité (`n_i = -forces_i[0]`,
`n_j = forces_j[0]`, positif en traction, négatif en compression). La matrice de
rigidité géométrique cohérente exacte est assemblée dans les deux plans de
flexion locaux `(x, y)` et `(x, z)` (avec les signes conjugués
`diag(1,-1,1,-1)` du plan `(x,z)`), y compris la partie linéaire exacte d'un
effort normal variant le long d'un élément sous charge axiale répartie. Le
problème `(K_ff + lambda K_g_ff) phi = 0` est résolu sous forme normalisée
Cholesky + Jacobi (tolérance plafonnée à `min(tol, 1e-12)`), avec facteurs
positifs triés par ordre croissant.

```text
solve_frame_buckling_3d(
    nodes, members,
    fixed_dofs=(),
    *,
    nodal_forces=None,
    n_modes=4,
    tol=1e-10,
    max_sweeps=60,
) -> FrameBucklingResult3D
```

`fixed_dofs` n'accepte que des appuis homogènes nuls ; un chargement doit être
présent (au moins une force nodale non nulle sur un DDL libre ou une charge
répartie non nulle dans les membres), sinon `ModelError`. `nodal_forces` est un
mapping `{(node, axis): valeur}` en N ou N·m. `n_modes >= 1`,
`n_modes <= n_free_dofs`, `0 < tol <= 1` ; s'il existe moins de `n_modes` modes
positifs (par exemple traction pure), `ModelError`. Chaque mode est affiné et
vérifié (résidu relatif `<= 1e-10`, K-orthogonalité `<= 1e-8`), normalisé à
`max(|phi|) = 1` avec signe déterministe.
**Limite dense : 240 DDL libres**.

`FrameBucklingResult3D` (gelé) expose `modes` (tuple de
`FrameBucklingMode3D`), `prebuckling` (`FrameResult3D`), `n_nodes`,
`n_members`, `n_free_dofs`, `n_requested_modes`, `max_relative_residual`,
`max_orthogonality_error` et `to_dict()`. Chaque `FrameBucklingMode3D` expose
`mode_index` (1-based), `load_factor`, `relative_residual`,
`displacements` (six-uplets `(ux, uy, uz, rx, ry, rz)` par nœud) et
`to_dict()`. Il n'existe pas d'export VTU.

## Dynamique transitoire de portiques 2D/3D (`catory.frame_dynamics`)

`frame_dynamics` réutilise les membres et les formulations de raideur/masse de
`frame_modal` (`FrameModalMember2D`) et `frame_modal3d`
(`FrameModalMember3D`). Le système libre

```text
M_ff a + C_ff v + K_ff u = f(t),    C_ff = alpha M_ff + beta K_ff
```

est intégré par Newmark à accélération moyenne (`beta = 1/4`, `gamma = 1/2`),
avec accélération initiale exacte à `t = 0` et matrice effective
`K_eff = (4/dt²) M_ff + (2/dt) C_ff + K_ff` factorisée une fois par Cholesky
normalisée puis réutilisée à chaque pas. La limite dense est de **240 DDL
libres** et `1 <= n_steps <= 2000` ; chaque pas vérifie le résidu dynamique
relatif `<= 1e-8` (`SolveFailed` sinon).

```text
solve_frame_dynamics_2d(
    nodes, members, *,
    fixed_dofs=(), dt_s, n_steps,
    mass_formulation="consistent",
    rayleigh_alpha=0.0, rayleigh_beta=0.0,
    initial_displacements=None, initial_velocities=None,
    nodal_forces=None, force_history=None,
) -> FrameDynamicsResult

solve_frame_dynamics_3d(
    nodes, members, *,
    fixed_dofs=(), dt_s, n_steps,
    mass_formulation="consistent",
    rayleigh_alpha=0.0, rayleigh_beta=0.0,
    initial_displacements=None, initial_velocities=None,
    nodal_forces=None, force_history=None,
) -> FrameDynamicsResult
```

- `fixed_dofs` : mapping homogène nul ou paires `(node, axis)` ; axes 2D
  `"x"`, `"y"`, `"rz"` ou `0..2`, 3D `"x"`, `"y"`, `"z"`, `"rx"`, `"ry"`,
  `"rz"` ou `0..5`. Chaque composante connexe doit bloquer ses modes de corps
  rigide (`ModelError` sinon).
- `initial_displacements` et `initial_velocities` : mappings
  `{(node, axis): valeur}` en m (translations) ou rad (rotations), et en m/s
  (translations) ou rad/s (rotations) ; une valeur non nulle sur un DDL fixé
  est refusée.
- `nodal_forces` est un chargement constant `{(node, axis): force}` (N ou N·m)
  ou `None` ; `force_history` est soit un appelable `f(t)` retournant un
  mapping, évalué à `t = 0` et à chaque instant, soit une séquence de
  `n_steps + 1` mappings. `nodal_forces` et `force_history` sont mutuellement
  exclusifs ; si les deux sont absents, le chargement est nul.
- `mass_formulation` vaut `"consistent"` ou `"lumped"` (voir les formulations
  des membres ci-dessus), `rayleigh_alpha`, `rayleigh_beta` sont finis et
  `>= 0`, `dt_s > 0`, `n_steps` entier `1..2000`.

`FrameDynamicsResult` (gelé) expose `dimension` (2 ou 3), `n_nodes`,
`n_members`, `n_dofs`, `n_free_dofs`, `mass_formulation`, `dt_s`, `n_steps`,
`rayleigh_alpha_s_inv`, `rayleigh_beta_s`, `total_mass_kg`,
`max_relative_residual`, `steps` et `to_dict()`. Chaque `FrameDynamicsStep`
expose `step_index` (0 à `n_steps`), `time_s`, `displacements`, `velocities`,
`accelerations` (triplets 2D ou six-uplets 3D par nœud),
`kinetic_energy_J`, `strain_energy_J`, `total_energy_J`, `relative_residual`
et `to_dict()`. Il n'existe pas d'export VTU/PVD.

```python
import catory

E, A, I, RHO, L = 210e9, 0.01, 1e-4, 7850.0, 2.0
n = 4
nodes = [(L * i / n, 0.0) for i in range(n + 1)]
members = [catory.FrameModalMember2D(i, i + 1, E, A, I, RHO)
           for i in range(n)]
fixed = [(0, "x"), (0, "y"), (0, "rz")]
result = catory.solve_frame_dynamics_2d(
    nodes, members,
    fixed_dofs=fixed,
    dt_s=1e-4,
    n_steps=10,
    nodal_forces={(n, "y"): -1000.0},
    rayleigh_alpha=2.0,
    rayleigh_beta=1e-6,
)
print(len(result.steps), result.n_free_dofs, result.total_mass_kg)
print(result.steps[-1].displacements[-1], result.max_relative_residual)
```

## Réponse harmonique FRF de portiques 2D/3D (`catory.frame_harmonic`)

`frame_harmonic` résout la réponse fréquentielle permanente de portiques
Euler-Bernoulli avec les mêmes membres et masses que `frame_modal` /
`frame_modal3d`. À chaque fréquence `f` (Hz), `omega = 2 pi f`, le système
complexe est

```text
Z(omega) U(omega) = F,
Z(omega) = (K_ff - omega² M_ff)
           + i (omega (alpha M_ff + beta K_ff) + eta K_ff)
```

où `alpha = rayleigh_alpha` (s⁻¹), `beta = rayleigh_beta` (s) et
`eta = structural_damping` (sans dimension) sont finis et `>= 0`.
`nodal_forces` associe `(node, axis)` à une force en N ou un moment en N·m
réel ou `complex` (la partie imaginaire est acceptée directement dans la
valeur). La matrice complexe est normalisée, factorisée par élimination de
Gauss avec pivotage partiel, raffinée une fois et contrôlée avec un résidu
relatif `<= 1e-8` (`SolveFailed` sinon). Une résonance exacte non amortie lève
`SolveFailed`. **Limite dense : 120 DDL libres et 1 à 500 fréquences**.

```text
solve_frame_harmonic_2d(
    nodes, members, *,
    fixed_dofs, frequencies_Hz, nodal_forces,
    mass_formulation="consistent",
    rayleigh_alpha=0.0, rayleigh_beta=0.0,
    structural_damping=0.0,
) -> FrameHarmonicResult

solve_frame_harmonic_3d(
    nodes, members, *,
    fixed_dofs, frequencies_Hz, nodal_forces,
    mass_formulation="consistent",
    rayleigh_alpha=0.0, rayleigh_beta=0.0,
    structural_damping=0.0,
) -> FrameHarmonicResult
```

`fixed_dofs` est un keyword obligatoire et n'accepte que des appuis homogènes
nuls ; `frequencies_Hz` est une séquence de 1 à 500 fréquences réelles finies
`>= 0`, retournées dans l'ordre demandé. `FrameHarmonicResult` (gelé) expose
`dimension`, `n_nodes`, `n_members`, `n_dofs`, `n_free_dofs`,
`mass_formulation`, `rayleigh_alpha_s_inv`, `rayleigh_beta_s`,
`structural_damping`, `total_mass_kg`, `max_relative_residual`, `steps` et
`to_dict()`. Chaque `FrameHarmonicStep` expose `frequency_Hz`,
`angular_frequency_rad_s`, `displacements_real`, `displacements_imag`,
`amplitudes`, `max_amplitude`, `relative_residual` et `to_dict()`. Il n'existe
pas d'export VTU/PVD.

```python
import catory

E, A, I, RHO, L = 210e9, 0.01, 1e-4, 7850.0, 2.0
nodes = [(0.0, 0.0), (L, 0.0), (2.0 * L, 0.0)]
members = [catory.FrameModalMember2D(i, i + 1, E, A, I, RHO)
           for i in range(2)]
fixed = [(0, "x"), (0, "y"), (0, "rz")]
result = catory.solve_frame_harmonic_2d(
    nodes, members,
    fixed_dofs=fixed,
    frequencies_Hz=[0.0, 10.0, 50.0],
    nodal_forces={(2, "y"): complex(0.0, -1000.0)},
    structural_damping=0.05,
)
print([round(step.max_amplitude, 12) for step in result.steps])
print(result.n_free_dofs, result.max_relative_residual)
```

## Analyse modale de treillis 2D/3D (`catory.truss_modal`)

`solve_truss_modal_2d` et `solve_truss_modal_3d` résolvent la vibration libre
de treillis articulés à deux ou trois DDL par nœud. Les barres sont des
`TrussModalMember` :

```text
TrussModalMember(n0, n1, young_Pa, area_m2, density_kg_m3)
```

Les propriétés de compatibilité `node_i`/`node_j` sont exposées. Les longueurs et directions sont
calculées par différences directes de coordonnées (invariance par translation
`2**52`). Un test de rang de la matrice de compatibilité libre `B_free`
(tolérance relative `1e-10`) refuse tout mécanisme ou mode de corps rigide
indépendamment de `E`, `A` et `rho` (`ModelError`). Avec `m_el = rho A L` :

- `"consistent"` : `(m_el/6) * [[2 I_d, I_d], [I_d, 2 I_d]]` ;
- `"lumped"` : `(m_el/2) * I_{2d}` sur la diagonale.

```text
solve_truss_modal_2d(
    nodes, members, fixed_dofs=(),
    *, n_modes=6, mass_formulation="consistent",
    tol=1e-12, max_sweeps=60,
) -> TrussModalResult

solve_truss_modal_3d(
    nodes, members, fixed_dofs=(),
    *, n_modes=6, mass_formulation="consistent",
    tol=1e-12, max_sweeps=60,
) -> TrussModalResult
```

`fixed_dofs` n'accepte que des appuis homogènes nuls ; axes `"x"`, `"y"`,
`"z"` ou indices selon la dimension. Les modes sont normalisés en masse
(`phi^T M phi = 1`), affinés, ré-orthogonalisés et vérifiés (résidu relatif et
M-orthonormalité `<= 1e-10`, `SolveFailed` sinon), triés par fréquence
croissante. **Limite dense : 240 DDL libres**. `TrussModalResult` expose
`dimension`, `modes`, `total_mass_kg`, `mass_formulation`, `n_nodes`,
`n_members`, `n_free_dofs`, `n_requested_modes`, `max_relative_residual`,
`max_orthogonality_error` et `to_dict()`. Chaque `TrussMode` expose
`mode_index` (1-based), `frequency_Hz`, `angular_frequency_rad_s`,
`period_s`, `generalized_mass_kg`, `generalized_stiffness_N_m`,
`relative_residual`, `displacements` (paires ou triplets par nœud) et
`to_dict()`. Il n'existe pas d'export VTU.

## Flambement linéaire de treillis 2D/3D (`catory.truss_buckling`)

`solve_truss_buckling_2d` et `solve_truss_buckling_3d` réutilisent les barres
`TrussMember` (avec déformation thermique libre éventuelle) et l'état de
pré-flambement de `solve_truss_2d`/`solve_truss_3d` sous appuis homogènes nuls.
L'effort axial `N` de chaque barre (positif en traction, négatif en
compression) construit la raideur géométrique transverse exacte

```text
K_g,e = (N / L) * [[P, -P], [-P, P]],    P = I_d - u u^T
```

où `u` est la direction unitaire de la barre. En compression, la matrice
assemblée est semi-définie négative et les facteurs critiques positifs sont
triés par ordre croissant.

```text
solve_truss_buckling_2d(
    nodes, members, fixed_dofs=(),
    *, nodal_forces=None, n_modes=4,
    tol=1e-10, max_sweeps=60,
) -> TrussBucklingResult

solve_truss_buckling_3d(
    nodes, members, fixed_dofs=(),
    *, nodal_forces=None, n_modes=4,
    tol=1e-10, max_sweeps=60,
) -> TrussBucklingResult
```

`fixed_dofs` homogène nul uniquement ; un chargement doit être présent et un
chargement de traction pure ne produit aucun facteur positif (`ModelError`).
Le test de compatibilité cinématique refuse les mécanismes, `K_ff` doit être
définie positive, `n_modes <= n_free_dofs`, `0 < tol <= 1`, tolérance de Jacobi
plafonnée à `min(tol, 1e-12)`. Chaque mode est affiné, vérifié (résidu
`<= 1e-10`, K-orthogonalité `<= 1e-8`), normalisé à `max(|phi|) = 1` avec signe
déterministe. **Limite dense : 240 DDL libres**. `TrussBucklingResult` expose
`dimension`, `modes`, `prebuckling` (`TrussResult`), `n_nodes`, `n_members`,
`n_free_dofs`, `n_requested_modes`, `max_relative_residual`,
`max_orthogonality_error` et `to_dict()`. Chaque `TrussBucklingMode` expose
`mode_index`, `load_factor`, `relative_residual`, `displacements` (paires ou
triplets) et `to_dict()`. Il n'existe pas d'export VTU.

## Dynamique transitoire et FRF harmonique de treillis (`catory.truss_dynamics`)

`truss_dynamics` regroupe les solveurs transitoires et harmoniques des
treillis articulés 2D/3D, réutilisant `TrussModalMember` et la même matrice de
compatibilité `B_free`. La dynamique transitoire utilise Newmark à
accélération moyenne (`beta = 1/4`, `gamma = 1/2`), l'accélération initiale
exacte et une factorisation unique de `K_eff` ; la FRF harmonique résout
`(K - omega² M + i(omega C + eta K)) U = F` avec les mêmes amortissements
Rayleigh et structurel que les portiques. Limites : dynamique **240 DDL
libres** et `1..2000` pas (résidu `<= 1e-8`) ; harmonique **120 DDL libres** et
`1..500` fréquences (résidu `<= 1e-10`, résonance exacte non amortie ->
`SolveFailed`).

```text
solve_truss_dynamics_2d/3d(
    nodes, members, *,
    fixed_dofs, dt_s, n_steps,
    mass_formulation="consistent",
    rayleigh_alpha=0.0, rayleigh_beta=0.0,
    initial_displacements=None, initial_velocities=None,
    nodal_forces=None, force_history=None,
) -> TrussDynamicsResult

solve_truss_harmonic_2d/3d(
    nodes, members, *,
    fixed_dofs, frequencies_Hz, nodal_forces,
    mass_formulation="consistent",
    rayleigh_alpha=0.0, rayleigh_beta=0.0,
    structural_damping=0.0,
) -> TrussHarmonicResult
```

`fixed_dofs` est un keyword obligatoire homogène nul dans les deux familles ;
axes `"x"`, `"y"`, `"z"` ou indices selon la dimension. En dynamique,
`nodal_forces` (mapping constant) et `force_history` (appelable ou séquence de
`n_steps + 1` mappings) sont mutuellement exclusifs ; les champs initiaux sont
des mappings `{(node, axis): valeur}`. En harmonique, `nodal_forces` associe
une force réelle ou `complex` à `(node, axis)`, et `frequencies_Hz` contient
1 à 500 fréquences réelles finies `>= 0`.

Résultats : `TrussDynamicsResult` expose `dimension`, `n_nodes`, `n_members`,
`n_dofs`, `n_free_dofs`, `mass_formulation`, `dt_s`, `n_steps`,
`rayleigh_alpha_s_inv`, `rayleigh_beta_s`, `total_mass_kg`,
`max_relative_residual`, `steps` et `to_dict()` ; chaque `TrussDynamicsStep`
expose `step_index` (0 à `n_steps`), `time_s`, `displacements`, `velocities`,
`accelerations` (paires 2D ou triplets 3D par nœud), `kinetic_energy_J`,
`strain_energy_J`, `total_energy_J`, `relative_residual` et `to_dict()`.
`TrussHarmonicResult` expose `dimension`, `n_nodes`, `n_members`, `n_dofs`,
`n_free_dofs`, `mass_formulation`, `rayleigh_alpha_s_inv`,
`rayleigh_beta_s`, `structural_damping`, `total_mass_kg`,
`max_relative_residual`, `steps` et `to_dict()` ; chaque `TrussHarmonicStep`
expose `frequency_Hz`, `angular_frequency_rad_s`, `displacements_real`,
`displacements_imag`, `amplitudes`, `max_amplitude`, `relative_residual` et
`to_dict()`. Il n'existe pas d'export VTU/PVD.

```python
import catory

nodes = [(0.0, 0.0), (4.0, 0.0), (2.0, 3.0)]
members = [catory.TrussModalMember(0, 2, 210e9, 0.01, 7850.0),
           catory.TrussModalMember(1, 2, 210e9, 0.01, 7850.0)]
fixed = [(0, "x"), (0, "y"), (1, "x"), (1, "y")]
result = catory.solve_truss_dynamics_2d(
    nodes, members,
    fixed_dofs=fixed,
    dt_s=1e-4,
    n_steps=20,
    nodal_forces={(2, "y"): -1000.0},
    rayleigh_alpha=0.5,
)
print(len(result.steps), result.n_free_dofs, result.total_mass_kg)
print(result.steps[-1].displacements[2], result.max_relative_residual)
```

```python
import catory

nodes = [(0.0, 0.0), (4.0, 0.0), (2.0, 3.0)]
members = [catory.TrussModalMember(0, 2, 210e9, 0.01, 7850.0),
           catory.TrussModalMember(1, 2, 210e9, 0.01, 7850.0)]
fixed = [(0, "x"), (0, "y"), (1, "x"), (1, "y")]
result = catory.solve_truss_harmonic_2d(
    nodes, members,
    fixed_dofs=fixed,
    frequencies_Hz=[0.0, 50.0, 100.0],
    nodal_forces={(2, "y"): complex(0.0, -1000.0)},
    structural_damping=0.05,
)
print([round(step.max_amplitude, 12) for step in result.steps])
print(result.n_free_dofs, result.max_relative_residual)
```

## Limites et refus communs

Ces solveurs denses visent la validation, le prototypage et les petits ou
moyens modèles (mémoire `O(n_free²)`, factorisation `O(n_free³)`). Limites
explicites de DDL libres :

| Famille | Limite dense | Autres limites |
| --- | --- | --- |
| Statique `frame2d`, `frame3d`, `truss` | 300 DDL libres | au moins un DDL libre |
| Modal `frame_modal`, `frame_modal3d`, `truss_modal` | 240 DDL libres | `1 <= n_modes <= n_free_dofs`, `0 < tol <= 1` |
| Flambement `frame_buckling`, `frame_buckling3d`, `truss_buckling` | 240 DDL libres | `1 <= n_modes <= n_free_dofs`, `0 < tol <= 1` |
| Dynamique `frame_dynamics`, `truss_dynamics` | 240 DDL libres | `1 <= n_steps <= 2000`, `dt_s > 0` |
| Harmonique `frame_harmonic`, `truss_harmonic` | 120 DDL libres | 1 à 500 fréquences, résidu `<= 1e-8` (portiques) ou `<= 1e-10` (treillis) |

Aucun ne remplace un solveur creux pour les grands maillages ; chaque barre
porte son propre matériau et sa propre section, mais il n'y a ni estimation
d'erreur, ni grands déplacements, ni plasticité, ni export VTU/PVD pour les
résultats modaux, de flambement, transitoires ou harmoniques. Les dataclasses
sont gelées et les entrées ne sont jamais modifiées. Les renvois vers les
guides continus sont [MODAL.md](MODAL.md), [BUCKLING.md](BUCKLING.md),
[ELEMENTS.md](ELEMENTS.md) et [HARMONIC.md](HARMONIC.md).
