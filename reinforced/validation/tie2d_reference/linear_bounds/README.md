# Lot 4 — Encadrement du tirant élastique

Deux contrôles indépendants ciblent le modèle linéaire du lot 2. Ils utilisent
la bibliothèque standard de Python, sans import des programmes exploratoires,
sans solveur Blood et sans génération de maillage en éventail.

## Réaction continue

`bracket_verifier.py` travaille en contraintes planes, avec adhérence parfaite
et acier linéaire. Les longueurs sont L = 0,8 m et H = 0,15 m. La section
d’acier de 0,0003 m² ramène l’épaisseur de 0,1 m à 0,098 m. Les modules sont
30 et 210 GPa, ν = 1/5 et U = 40 µm. Dans les coordonnées r = x/L, s = y/H,
la barre est à s = 1/2 et le déplacement horizontal est imposé sur le tiers
supérieur droit. Le facteur de force vaut 22 050 N et le rapport de rigidité
de la barre vaut 1/7.

Les deux vecteurs proviennent d’une étude exploratoire non publiée. Les fichiers sont
copiés octet pour octet. Chaque entier est divisé par 10¹⁰ dans l’ordre
de la base enrichie, en conservant la première occurrence des doublons.

| Fichier source et destination | Entiers | SHA-256 attendu |
|---|---:|---|
| `lower.json` → `data/lower.json` | 245 | `961ee6b87e489d05f210d8a3dfd4916cb7e4df49dacd8041e98641f77a6c6993` |
| `upper.json` → `data/upper.json` | 408 | `716245a6ad1574b5f651440a0d09a6526d08741dfe0f98e6a6ee216e0133c688` |

La vérification reprend la convention de base et les coefficients proposés.
Elle reconstruit les polynômes en r et s − sₖ par bande et intègre exactement
leurs produits avec des fractions et des entiers. Elle ne suppose aucune
optimalité des vecteurs. Le minimum de l’énergie donne le majorant après
contrôle des raccords et des traces polynomiales sur chaque bande pilotée.
Une translation verticale constante est libre. Pour le minorant, le potentiel
d’Airy fournit les contraintes. Le programme contrôle l’équilibre, les
tractions et la résultante unitaire, puis intègre le saut de cisaillement
depuis l’extrémité libre de la barre. L’inégalité de Cauchy-Schwarz appliquée
au travail unitaire donne le minorant par l’énergie complémentaire.

L’encadrement à reproduire, arrondi vers l’extérieur au centième de newton,
est **14 605,65 N ≤ R ≤ 14 665,05 N**. Dans `results.json`, les deux réactions
rapportées du lot 2 sur 36 × 27 échouent au critère de précision à 1 %
(`conformity: pass`, `accuracy: fail`, écarts `11,31–11,78 %` en `standard`
et `11,08–11,54 %` en `flipped`). Le rapport conserve les fractions
exactes pour les décisions. L’option `--lot2-results` exige trois répétitions
identiques par orientation sur la grille 36 × 27 et compare les réactions
publiées. Elle ne certifie pas les déplacements ni le résidu du solveur.

## Réaction discrète idéale

`residual_bound.py` traite le système discret idéal sur grille régulière.
`assemble_ideal(n, m, flip, values)` et `enclosure(n, m, flip, values)`
nécessitent les déplacements bruts pour reconstituer le système et encadrer
la réaction en tenant compte du résidu libre. `sensitivity_bounds(n, m)` et
`sqrt_upper(q, digits=12)` servent aux majorations. La commande `--summary`
donne la constante C arrondie vers le haut et les bornes de contrainte
élastique de l’acier en MPa, directe et par différence avec le champ affine,
pour 4 × 3, 12 × 9, 36 × 27, 36 × 9 et 12 × 27. Le contrôle
`regular_steel_stress_bound(n, m, fy=...)` concerne ces hypothèses discrètes.

Pour comparer un intervalle discret [p, q] à un intervalle continu positif
[L, H], appeler `compare_intervals(p, q, L, H)` avec des entiers ou des
`Fraction`. Ici L et H désignent les bornes de réaction.

- La condition nécessaire P ≥ R implique une contradiction si q < L.
  Si p < L ≤ q, le contrôle reste indécis. Si p ≥ L, cette seule objection
  est levée.
- La précision de 1 % est acquise si 100p ≥ 99H et 100q ≤ 101L. Elle est
  exclue si 100q < 99L ou 100p > 101H. Les autres cas restent indécis.
- Une contradiction prime sur la proximité à 1 %, notamment à 14 550 N.
  Seul le double succès donne `conditional_pass`. Il ne prouve pas à lui
  seul la conformité du modèle.

Sans déplacements bruts, aucun résultat publié des lots 2 ou 3 ne reçoit
de certification algébrique. Ces calculs ne valident ni la stabilisation
entre maillages, ni la plasticité du continuum, ni une expérience physique.

## Exécution

Depuis la racine du dépôt sous Linux, réserver le verrou partagé de campagne
et exécuter les contrôles successivement. Remplacer la valeur de `lock`
par le chemin commun convenu avec les autres calculs. Utiliser un répertoire
de sortie accessible en écriture.

```sh
dir=reinforced/validation/tie2d_reference/linear_bounds
lock=/tmp/tie2d-campaign.lock
flock -n "$lock" python3 -I -B -m unittest discover -s "$dir" -p 'test_bracket_verifier.py' -v
flock -n "$lock" python3 -I -B -m unittest discover -s "$dir" -p 'test_residual_bound.py' -v
flock -n "$lock" python3 -I -B "$dir/residual_bound.py" --summary
python3 -I -B "$dir/bracket_verifier.py" --lock "$lock" --min-mem-gib 4 \
  --lot2-results reinforced/validation/tie2d_nested/results.json \
  --out /tmp/tie2d-bracket.json
```

En cas d’échec, interrompre la séquence. Le vérificateur prend lui-même le
verrou exclusif sans attente si `--lock` est fourni. Il vérifie au démarrage
`MemAvailable` dans `/proc/meminfo` avec un seuil par défaut de 4 Gio.
Ce contrôle ponctuel ne réserve pas de mémoire. Les tests du vérificateur
utilisent des champs de petite taille et contrôlent les empreintes des
fichiers. Seule la dernière commande intègre les deux témoins complets.
