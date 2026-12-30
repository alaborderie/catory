# Triangulation T3 de domaines polygonaux 2D avec ou sans trous (`catory.polygon`)

Le module `catory.polygon` construit un maillage conforme `catory.Mesh` de
triangles linéaires T3 en Python pur (bibliothèque standard uniquement).
Utiliser `polygon` pour un contour simple, convexe ou concave, et
`polygon_with_holes` pour un domaine connexe percé d'un ou plusieurs trous.

Unités SI : coordonnées en mètres (`m`), longueurs en `m`, aires en `m²`. Les
indices de sommets, d'arêtes de bord et de cellules commencent à `0`.

## Interface

```python
from catory.polygon import polygon

l_bracket = [
    (0.0, 0.0), (3.0, 0.0), (3.0, 1.0),
    (1.0, 1.0), (1.0, 2.0), (0.0, 2.0),
]
mesh = polygon(
    l_bracket,
    boundaries={"bottom": [0], "right": [1], "all": range(6)},
    refine=2,
)
```

Paramètres de `polygon(vertices, *, boundaries=None, refine=0, holes=None, max_vertices=4096, max_cells=200_000)` :

- `vertices` : itérable ordonné de couples `(x, y)` finis en mètres. Le contour
  est ouvert : ne pas répéter le premier sommet en fin de liste. Les contours
  donnés en sens trigonométrique (CCW) ou horaire (CW) sont acceptés.
- `boundaries` : dictionnaire optionnel `{nom: [id_arete, ...]}` où l'arête `i`
  relie `vertices[i]` à `vertices[(i + 1) % n]`. Si le contour d'entrée est CW,
  il est réorienté en CCW pour produire des triangles d'aire positive et des
  normales extérieures `(dy, -dx)`, **tout en conservant exactement les
  indices d'arêtes d'origine et leur ordre** dans chaque groupe. Si
  `boundaries is None`, un groupe `"boundary"` contenant toutes les arêtes
  extérieures orientées CCW est créé.
- `refine` : nombre de passes de raffinement uniforme conforme 1-vers-4
  (`0 <= refine <= 12`). Chaque triangle est divisé en 4 sous-triangles par les
  milieux d'arêtes partagés ; chaque arête de bord est divisée en 2 sous-arêtes
  en conservant l'orientation CCW (normale extérieure `(dy, -dx)`) et l'ordre
  des identifiants d'arêtes dans chaque groupe (les sous-arêtes d'une même
  arête suivent le sens CCW, donc l'opposé du sens d'entrée pour un contour CW).
- Par compatibilité, `polygon` accepte toujours uniquement `holes=None` ou
  un itérable ordonné vide. Un argument non vide lève `ModelError` et
  invite à utiliser `polygon_with_holes`.
- `max_vertices`, `max_cells` : bornes vérifiées **avant** la triangulation et
  avant l'allocation du maillage raffiné (`(n - 2) * 4**refine <= max_cells`).

## Domaine à trous

```python
from catory.polygon import polygon_with_holes

outer = [(0, 0), (8, 0), (8, 3), (5, 3), (5, 5), (0, 5)]
holes = [
    [(1, 1), (1, 4), (2, 4), (2, 1)],
    [(4, 1), (4, 2), (7, 2), (7, 1)],
]
mesh = polygon_with_holes(outer, holes, refine=2)
loaded = polygon_with_holes(
    outer, holes, refine=2,
    outer_boundaries={"rim": range(6)},
    hole_boundaries={"heater": [(0, i) for i in range(4)],
                     "cooler": [(1, i) for i in range(4)]},
)
```

La signature est `polygon_with_holes(outer, holes=(), *, outer_boundaries=None,
hole_boundaries=None, refine=0, max_vertices=4096, max_cells=200_000)`.
Chaque contour est ouvert et simple. Les deux sens de parcours sont admis
indépendamment. L'ordre des trous dans `holes` fixe leur numérotation.

Sans dictionnaire de groupes, `outer` désigne le bord extérieur et `hole_0`,
`hole_1`, etc. désignent les bords des trous. Le groupe `holes` les concatène
dans cet ordre et n'existe que s'il y a des trous. Le groupe `boundary`
rassemble le bord extérieur puis tous les bords des trous.

Le solide reste à gauche de chaque facette orientée, donc le bord extérieur
est parcouru en sens trigonométrique (CCW) et chaque trou en sens horaire
(CW). La normale unitaire sortante `(dy, -dx) / longueur` pointe ainsi vers
le vide du trou sur un bord intérieur.

Pour nommer des groupes, fournir des indices d'arêtes dans `outer_boundaries`
et des couples `(indice_trou, indice_arête)` dans `hole_boundaries`. Les
indices désignent toujours les contours d'entrée. Chaque groupe conserve
l'ordre demandé, même après réorientation. Les sous-arêtes issues d'une même
arête suivent le sens qui laisse le solide à gauche. Un nom commun aux deux
dictionnaires lève `ModelError`.

Pour `H` trous et `N` sommets cumulés sur tous les contours, les bornes
`N <= max_vertices` et `(N + 2*H - 2) * 4**refine <= max_cells` sont vérifiées
avant la triangulation et l'allocation du maillage raffiné. Chaque pont ajoute
deux occurrences de sommets au parcours, ce qui explique le terme `2*H`.

## Triangulation et raffinement

1. Une mise à l'échelle commune représente exactement les coordonnées
   binaires par des entiers pour décider des orientations et intersections.
2. La méthode d'Eberly relie chaque trou au contour courant par un pont
   visible. Si un sommet apparaît plusieurs fois, le secteur angulaire local
   détermine à quelle occurrence rattacher le pont sans croiser le bord.
3. La découpe d'oreilles privilégie la qualité des triangles et distingue
   les occurrences d'un sommet dans le parcours. Les deux passages sur un
   pont partagent les mêmes nœuds physiques. Le pont reste intérieur.
4. Dans un quadrilatère convexe, un changement de diagonale intérieure
   peut améliorer la qualité des triangles sans déplacer le bord.
5. Chaque passe de raffinement conforme partage les milieux entre triangles
   voisins, produit quatre enfants par triangle et double les facettes de bord.

## Prédicats robustes et refus explicites

- Tous les prédicats topologiques (orientation, aire signée, intersection de
  segments, inclusion dans un triangle fermé, détection de rebroussement) sont
  évalués en arithmétique entière exacte à partir de `float.as_integer_ratio()`,
  sans dépendre d'une tolérance flottante.
- Les sommets colinéaires traversants (angle intérieur `180°` sur un segment de
  bord subdivisé) sont acceptés et conservés.
- Sont refusés explicitement par `catory.ModelError` :
  - moins de 3 sommets, coordonnées non finies, types non numériques ou
    conteneurs non ordonnés ;
  - sommets dupliqués ou sommet de fermeture répété ;
  - rebroussements d'arêtes consécutives (pointe d'angle `0°`) ;
  - auto-intersections, contacts entre arêtes non adjacentes, fentes/ponts
    tentant de représenter un trou ;
  - polygones d'aire nulle ;
  - trous hors du contour extérieur, imbriqués, en contact ou en intersection
    entre eux ou avec le bord extérieur ;
  - indices d'arêtes ou de trous hors limites, noms communs aux deux
    dictionnaires de groupes ;
  - dépassement de `max_vertices`, `max_cells` ou `MAX_REFINE` ;
  - débordement ou sous-flux `binary64` d'une aire de cellule (`<= 0` ou non finie),
    effondrement d'un milieu d'arête ou coïncidence de deux nœuds créés en
    précision flottante lors du raffinement.

## Témoin d'équerre en L (patch affine réel)

Voir `python/examples/polygon_l_bracket.py` et `python/tests/test_polygon_e2e.py`.
Sur l'équerre `(0,0), (3,0), (3,1), (1,1), (1,2), (0,2)` m :

- Aire exacte `4 m²`, moments exacts `(x, y, x², xy, y²) = (5, 3, 28/3, 3, 10/3)`.
- Contraintes planes : `E = 30 GPa`, `ν = 0.2`, épaisseur `0.04 m`, champ
  imposé au bord `u = (3x + 2y) * 1e-5 m`, `v = (x - 2y) * 1e-5 m`.
- Contraintes constantes exactes : `σxx = 812 500 Pa`, `σyy = -437 500 Pa`,
  `σxy = 375 000 Pa` ; énergie de déformation exacte `3.55 J`.
- Les réactions nodales au bord valent la demi-somme des efforts des deux
  segments incidents (traction constante fois demi-longueur et épaisseur, coins
  compris), et sont nulles aux nœuds intérieurs.

## Plaque perforée en L (patch thermique affine)

L'exemple `python/examples/polygon_perforated_plate.py` reprend la géométrie
ci-dessus avec `refine=2` (256 triangles, 56 nœuds de bord). Le test
`python/tests/test_polygon_holes_e2e.py` reconstruit le solide par carrés
unitaires et intègre exactement les monômes `(1, x, y, x², xy, y²)`.
Il obtient `(28, 100, 64, 1486/3, 208, 622/3)` en unités SI.

On impose `T = 20 + 3x - 2y` en °C sur `boundary`. Pour une conductivité
`k = 50 W/(m K)` et une épaisseur `t = 0,04 m`, le flux vaut
`q = -k grad(T) = (-150, 100) W/m²`. Chaque facette orientée fournit une
puissance entrante `k t (3 dy + 2 dx)`, répartie à parts égales entre ses
extrémités. Les réactions intérieures sont nulles. Pour `s = 2**refine`,
on trouve notamment `Q(1, 1) = 7/s W` et `Q(4, 1) = -3/s W`.

Les calculs CG et LDLᵀ vérifient les températures, les flux, les réactions et
les bilans `ΣQ = 0 W`, `ΣxQ = 168 W m`, `ΣyQ = -112 W m` et
`ΣTQ = 728 W °C`. Le test relit aussi le VTU et traite un second cas où les
trous reçoivent des flux de signes opposés et le bord extérieur reste à 20 °C.

## Limites connues

- Un seul domaine connexe, éventuellement percé de plusieurs trous simples
  disjoints. Les domaines multi-composantes et les îlots sont exclus.
- La triangulation initiale par découpe d'oreilles guidée par la qualité ne crée
  pas de nœuds de Steiner intérieurs (des triangles effilés peuvent apparaître
  sur des géométries très allongées avant raffinement).
- Pour `polygon`, la validation d'auto-intersection et la découpe d'oreilles sont en `O(n²)`
  sur le nombre de sommets du contour, bornées par `max_vertices` (4096 par
  défaut, soit de l'ordre de 13 s en Python pur pour un cercle à 4096 sommets).
- Un raffinement sur des géométries à l'échelle de l'ULP `binary64` refuse
  l'effondrement d'arête, l'inversion de sous-triangle et les milieux
  coïncidents ; un contact d'un milieu sur l'intérieur d'une autre arête non
  incidente (sans sommets confondus) n'est pas re-testé par une seconde passe
  `O(B²)`.
