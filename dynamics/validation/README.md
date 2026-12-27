# Dispersion du premier mode longitudinal

Depuis la racine du dépôt, avec Blood et Python 3, exécuter les commandes suivantes.

```sh
make -C dynamics check test
python3 -I dynamics/validation/measure.py --json /tmp/dynamics-replay.json
python3 -I -m unittest discover -s dynamics/validation -v
```

Le fichier `results.json` contient les mesures de référence, les empreintes des
sources et celle du binaire. Les tests comparent les résultats numériques avec
tolérance car un autre compilateur peut produire un exécutable différent.

La barre de longueur 2 m, de section 100 mm², de module 200 GPa et de masse
volumique 8 000 kg/m³ est fixe à gauche et libre à droite. Elle part du repos
avec un déplacement axial de 0,1 mm × sin(πx/(2L)). La période continue vaut
T = 4L √(ρ/E) = 1,6 ms. Les fréquences angulaires sont exprimées en rad/s.

Pour n éléments identiques, h = L/n et θ = π/(2n). L’insertion du vecteur
sin(iθ) dans les lignes de raideur et de masse cohérente donne
ω_h² = (E/ρ) 6(1 − cos θ) / (h²(2 + cos θ)). La dernière ligne a une
demi-pondération dans les deux matrices. Pour le schéma de Newmark à
accélération moyenne, l’angle par pas vaut 2 atan(ω_h Δt / 2).

Les deux erreurs de dispersion ont des signes opposés. Les mesurer ensemble
pourrait dissimuler une erreur par compensation.

- **Espace.** Avec 64 pas par période, la pulsation mesurée est la racine
  de −a(L,0)/u(L,0), avant toute avancée temporelle. L’erreur ω_h/ω − 1
  passe de 6,44 × 10⁻³ à 2,51 × 10⁻⁵ entre 4 et 64 éléments.
- **Temps.** Avec 16 éléments, à t = T/4, la pulsation numérique est
  atan2(−v(L,t)/ω_h, u(L,t))/t. La phase reste dans le premier demi-tour.
  Le retard relatif 1 − ω_num/ω_h passe de 1,26 × 10⁻² à 5,02 × 10⁻⁵
  entre 16 et 256 pas par période.

L’ordre mesuré est log₂ du rapport entre deux erreurs successives.
Les derniers rapports donnent 2,00003 en espace et 1,99961 en temps.
Le résidu maximal enregistré sur les deux séries est 1,41 × 10⁻¹¹ N.
La mesure d’énergie rapporte l’écart à l’énergie initiale théorique du mode
discret, divisé par cette énergie. Le test complémentaire sur 401 états
compare tous les champs à la solution discrète, même avec Δt = 10T.
Un tel pas ne permet pas de résoudre la vibration continue.

Ces essais portent sur un seul mode libre sans amortissement. Ils ne mesurent
ni les modes supérieurs, ni la réponse forcée, ni les performances du moteur.
