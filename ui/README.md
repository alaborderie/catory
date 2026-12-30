# Interface locale

Interface ingénieur en français : `ui/static/` (HTML, CSS, JavaScript, sans dépendance ni ressource distante).

Prototype local, essayé sous Linux sur deux exemples de 8 triangles. Il ne constitue pas une validation.
Prérequis : Python 3, Blood et Clang pour compiler `plane`.

L’[éditeur en ligne de commande](editor/README.md) importe un maillage Gmsh 2.2 ASCII 2D
et applique des opérations JSON sur les appuis, les charges et les matériaux par groupe.
Le [guide du calcul](editor/SOLVE.md) décrit le lancement du solveur sous Linux
et la comparaison mécanique de deux résultats. Ce parcours fonctionne sans interface graphique.

Autres interfaces : [application native](native/README.md), [pont texte](bridge/README.md),
[export GLB](glb/README.md), [rendu hors ligne](bloodshot/README.md).

```sh
python3 ui/server.py
```

Le serveur écoute sur `http://127.0.0.1:8000/` par défaut (`--port` pour changer). Le solveur `plane` doit
être compilé une fois (`flock /tmp/catory-heavy.lock make -C plane plane`). La notice est intégrée à la page (bouton « Notice »).

## Contrat attendu du serveur

- Le serveur ne sert que `ui/static/index.html` (`/`) et `ui/static/assets/`.
- `GET /api/examples` renvoie `{examples:[{id,title,description,load_um,min_um,max_um,nodes,cells}]}`.
  Coordonnées en mm, indices de nœuds à partir de 0, cellules polygonales.
- `POST /api/solve` avec `{id,load_um}` renvoie `{frames:[{displacement_um,force_n,u_um,damage}]}`.
  Champs nodaux ; `damage` vaut `null` pour un modèle élastique.
- Erreurs : statut HTTP d'échec et `{"error": "..."}`.

## Comportement

- Tout changement d'exemple ou de chargement efface les résultats et abandonne la requête en cours.
  « Annuler » ignore la réponse ; il n'arrête pas forcément le calcul côté serveur.
- Une réponse incomplète ou non numérique est refusée en entier.
- Couleurs en 12 paliers, même échelle pour tous les pas. L'amplification ne change que le dessin.
- La courbe ne montre que les pas renvoyés par le serveur, sans point ajouté à l'origine.

## Limites

- Maillages plans uniquement. Valeurs lues aux nœuds, sans interpolation au curseur.
- Le dessin sur canvas n'a pas été mesuré sur de grands maillages (essais : 960 triangles factices ; les exemples réels en ont 8).
- Au clavier, l'inspection passe par le numéro de nœud.

## Modèle mécanique des exemples

Les deux cas sont des calculs plans en **contraintes planes** (σzz = σxz = σyz = 0), petites
déformations, sur des triangles à 3 nœuds. Le rectangle mesure 1000 × 200 mm, avec x de 0 à
1000 mm et y de 0 à 200 mm. L'épaisseur vaut 10 mm (élastique) ou 100 mm (AT2).

| Bord ou nœud | Condition |
| --- | --- |
| Bord gauche, x = 0 | ux = 0, uy libre |
| Nœud 0, coin inférieur gauche | uy = 0 (supprime la translation verticale) |
| Bord droit, x = 1000 mm | ux imposé (la charge saisie, par pas), uy libre |
| Bords haut et bas | libres |

Aucune force répartie ou ponctuelle n'est appliquée. La force affichée est la valeur absolue de la
somme des réactions en x sur le bord droit. La traction est uniaxiale et homogène : le bord supérieur
se contracte de uy = −ν ux × 200/1000. Pour l'AT2, le champ d n'a aucune valeur imposée.

## Ce que montrent les exemples réels

- « Bande AT2 » : 8 triangles. D est uniforme sur toute la bande à chaque pas ; il n'y a ni fissure
  ni localisation à observer.
- La rampe n'a que 4 pas, donc le pic de force est mal résolu : sa valeur et sa position ne sont pas
  à lire sur la courbe. À faible charge (environ 150 µm et moins), la courbe ne fait que monter.
- « Bande élastique » : 8 triangles ; à 100 µm la force vaut 42 kN, égale à E A u / L.

## Test navigateur

Depuis la racine du dépôt, sans rien installer (Node 22+ et un Chrome/Chromium local) :

```sh
node ui/browser/test.mjs
```

Le test cherche le `chrome-headless-shell` du cache Playwright puis les Chrome du système ;
la variable `CHROME` impose un autre binaire. `--screenshots DOSSIER` enregistre des captures.
Il démarre son propre serveur factice et couvre le parcours au clavier, la synchronisation
champs, tableau et courbe, les largeurs 390 et 320 px et les erreurs 422 et 503 sans résultat obsolète.

Contre le serveur réel, lancer `python3 ui/server.py`, puis :

```sh
node ui/browser/test.mjs --url http://127.0.0.1:8000/
```

Ne pas préfixer cette commande de `flock /tmp/catory-heavy.lock` : le serveur prend ce verrou à
chaque calcul, et le client qui le détiendrait bloquerait le serveur jusqu'à l'expiration du test.
Ce mode n'intercepte rien, parcourt chaque exemple à son chargement par défaut et compare
l'affichage à la réponse du serveur. Il ne teste pas les erreurs 422 et 503, qu'il ne peut pas provoquer. Si un autre calcul détient le
verrou, le serveur répond 503 et le test échoue : le relancer ensuite.
