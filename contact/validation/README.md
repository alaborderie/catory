# Deux butées sur une barre élastique

Depuis la racine du dépôt, avec Blood et Python 3, exécuter

```sh
make -C contact contact
python3 -I contact/validation/measure.py --json /tmp/contact-cycle.json
python3 -I -m unittest discover -s contact/validation
```

La barre encastrée à gauche mesure 2 m. Avec E = 100 GPa et A = 100 mm²,
chaque moitié a une raideur de 10 N/µm. À 1 et 2 m, deux charges égales F
poussent vers deux butées de jeu initial 1 µm. Les déplacements a et b
en µm suivent trois branches.

| F par point (N) | a (µm) | b (µm) |
|---|---|---|
| F ≤ 10/3 | F/5 | 3F/10 |
| 10/3 ≤ F ≤ 10 | (F + 10)/20 | 1 |
| F ≥ 10 | 1 | 1 |

Les efforts internes valent 10a et 10(b − a) en N. L'équilibre donne les
efforts résistants des butées F − 10a + 10(b − a) et F − 10(b − a).
À jeu et réaction nuls les deux statuts sont admissibles.

Sur chaque intervalle, le travail est la force moyenne multipliée par
la variation de a + b. Le cycle passe par les deux seuils à la montée et
à la descente pour intégrer exactement chaque branche linéaire. À chaque
étape le travail cumulé doit égaler l'énergie 5[a² + (b − a)²] en µJ.
Cette intégrale diffère du terme instantané F(a + b) du solveur.
La vérification rationnelle précède la comparaison des sorties en SI.
On tolère 10⁻⁹ N, 10⁻¹⁵ m et 10⁻¹⁵ J en valeur absolue.

Les 13 étapes incluent une inversion à −5 N. Les huit maillages de 2 à
256 éléments représentent exactement les champs affines par morceaux.
L'essai mesure donc la précision numérique et les changements de contact.
Il ne mesure aucun ordre de convergence spatiale. Le rapport results.json
contient les empreintes des sources et du binaire local, qui peut varier
selon la plateforme.
