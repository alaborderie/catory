# Triangulation T3 de contours polygonaux simples 2D (`catory.polygon`)

Le module `catory.polygon` construit un maillage conforme `catory.Mesh` de
triangles linéaires T3 à partir d'un contour polygonal simple 2D (convexe ou
concave), en Python pur (bibliothèque standard uniquement, aucune dépendance
externe).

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
- `holes` : non pris en charge. Seuls `None` ou une séquence ordonnée vide
  sont acceptés ; tout `holes` non vide, mapping, ensemble ou chaîne lève
  `ModelError` afin de ne jamais combler silencieusement un trou.
- `max_vertices`, `max_cells` : bornes vérifiées **avant** la triangulation et
  avant l'allocation du maillage raffiné (`(n - 2) * 4**refine <= max_cells`).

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

## Limites connues

- Pas de polygones à trous ni de domaines multi-composantes.
- La triangulation initiale par découpe d'oreilles guidée par la qualité ne crée
  pas de nœuds de Steiner intérieurs (des triangles effilés peuvent apparaître
  sur des géométries très allongées avant raffinement).
- La validation d'auto-intersection et la découpe d'oreilles sont en `O(n²)`
  sur le nombre de sommets du contour, bornées par `max_vertices` (4096 par
  défaut, soit de l'ordre de 13 s en Python pur pour un cercle à 4096 sommets).
- Un raffinement sur des géométries à l'échelle de l'ULP `binary64` refuse
  l'effondrement d'arête, l'inversion de sous-triangle et les milieux
  coïncidents ; un contact d'un milieu sur l'intérieur d'une autre arête non
  incidente (sans sommets confondus) n'est pas re-testé par une seconde passe
  `O(B²)`.
