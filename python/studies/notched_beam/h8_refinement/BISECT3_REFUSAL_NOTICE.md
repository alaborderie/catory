# Avis séparé : refus unique de bisect-3 sur `f7ee418`

Cet avis est séparé du `README.md` intégré et ne modifie ni les critères
congelés, ni `plan.json`, ni `bisect2_plan.json`, ni `bisect3_plan.json`, ni
les preuves historiques, ni l'enregistreur des succès. La tentative unique de
`bisect-3` sur le commit `f7ee418ee4b1df643881b89224a44e43bd04569e` a été
refusée. **Aucune relance n'est autorisée ni impliquée.** Ce refus est consigné
séparément de toute preuve de succès (`h8_bisect3_refusal_v1`, `outcome:
refused`) ; aucun `bisect3_proof.json` de succès n'est produit.

## Bilan des trois niveaux acceptés

- **Baseline accepté** : niveau direct committé, 20 pas, 4 755 nœuds et
  9 144 triangles ; entrée `3dadf506…c90f72`, stdout `e5b06472…a02b3d0d`, fichier
  `4d5e7afd…e76aac08`, canonique `f49c4ff6…e42776`.
- **Bisect-1 accepté** : code 0, 21 pas, entrée `23e4ee2c…8ffcadf`, simulation
  `79aac941…8cdad154`, preuve épinglée `2dd3757a…f7dfb5f`.
- **Bisect-2 accepté** : code 0, 23 pas, entrée `09010e74…fe232e`, simulation
  `c02f7675…125c87c`, preuve épinglée `158bacac…7ac7643`.
- **Préfixes ≤ 0,90** : uniquement pour les niveaux acceptés `baseline`,
  `bisect-1` et `bisect-2` ; 18 fractions exactement identiques, différences
  maximales nulles, égalité directe locale exacte `bisect-2` vs `bisect-1`.
  Aucun préfixe `bisect-3` n'est évalué : la tentative refusée n'a produit
  aucun pas accepté.
- **Dernier intervalle accepté** : il reste celui de `bisect-2`,
  0,9125 → 0,925, saut 1 134,4620748 N (47,4557 %), résolution 0,0125,
  dans la fenêtre et sans ambiguïté. La cible 0,00625 n'est pas atteinte et
  aucune localisation à 0,00625 n'est inventée.
- **Échec global maintenu** : la paire `baseline -> bisect-1` échoue
  définitivement (`work_gap_J` 25,236 % > 5 %, amplitude 2,006 % > 1 % en
  convergence, `work_trapezoid_J` et `work_gap_J` > 1 %) ;
  `bisect-1 -> bisect-2` échoue encore sur `work_gap_J` (14,170 % > 5 %
  et > 1 %). Avec `bisect-3` manquant, les quatre niveaux ne sont pas
  présents et le verdict global reste faux.

## Tentative bisect-3 unique refusée

- **Attestation et provenance** : schéma `h8_launch_attestation_v1`, opérateur
  explicite, commit pilote déclaré et attendu `f7ee418ee4b1df643881b89224a44e43bd04569e`,
  arbre propre, répertoire de travail neuf absent avant lancement, attestation
  externe et exclusive. SHA-256 : attestation `e8c04463…8b90b51`, plan de
  lancement `eadf6a1d…a357c12`, plan congelé `15830c8d…8e6d990`, source pilote
  `8fd70606…14a5e52`, modèle/entrée `e578f8d0…c7b871af`, archive `842e7d8e…516f859`,
  binaire `505ba9a6…ce54d38`, baseline `4d5e7afd…e76aac08`, `run.json`
  `569ad47c…93a4ec`. Délai demandé 7 200 s, délai dur 7 320 s, préflight
  mémoire et `RLIMIT_AS` 4 Gio, verrou acquis et transmis à l'enfant.
  Aucun chemin privé n'est recopié dans la preuve.
- **Code et sortie** : `run.json` porte `status: solver_failed`, erreur
  « compute process ended with code 1 » et code processus solveur **1**.
  Le code de refus du pilote est **2** (`h8_refinement.main` renvoie 2 sur
  `RunRefused`), obtenu du chemin de code et non d'un fichier de lancement.
  `timed_out: false`, groupe réapé, durée 3 831,5979 s, RSS maximal 41 948 Kio.
  `stdout.txt` est **vide** (0 octet, SHA `e3b0c442…52b855`), sans
  `simulation.json`, sans validation et sans aucun pas ou champ accepté.
- **Diagnostic stderr** : SHA `63f5109d…3b72ac5` ; échec à la fraction 1,0,
  itération 50, compteur Newton 50 : Newton à dommage fixé non convergé.
  Résidus sans dimension : après tolérance déplacements,
  `1,1690266600430535e-10` dépasse le seuil admissible `1e-10` de **16,9 %**
  (cible Newton `1e-11`, facteur ≈ 11,69). Après tolérance déplacements, ce
  résidu peut inclure une sonde ×10 (`at2_spectral.blood:760-766`) et ne
  constitue pas nécessairement un défaut de force brut. Avant tolérance
  déplacements, `3,4741692433809243e-10` conserve celle des déformations ; les
  deux maxima peuvent porter sur des DDL différents. Le compteur d'alternance
  50/500 est distinct du plafond de 50 corrections Newton.
- **Portée** : 27 fractions étaient planifiées ; l'échec survient à la dernière
  fraction 1,0. Les 26 fractions antérieures sont déduites du seul chemin de
  code ; aucune sortie vérifiable n'existe pour ces pas. Aucune cause
  d'arrondi, instabilité physique, absence d'équilibre ni localisation n'est
  inférée. Aucune synthèse complète, aucun champ ou pas accepté pour `bisect-3`
  et aucune localisation à 0,00625 ne sont fabriqués.

## Preuve compacte et générateur hors ligne

`bisect3_refusal.json` est produit uniquement par validation hors ligne des
artefacts du refus et des preuves historiques épinglées ; le générateur ne
lance aucun solveur et écrit la sortie exclusivement (`O_CREAT|O_EXCL`) :

```sh
python3 -I -B python/studies/notched_beam/h8_refinement/bisect3_refusal_generator.py generate \
  --attestation <WORK>.attestation.json \
  --run <WORK>/run.json --stderr <WORK>/stderr.txt \
  --stdout <WORK>/stdout.txt --model <WORK>/model.txt \
  --expected-pilot-commit f7ee418ee4b1df643881b89224a44e43bd04569e \
  --output python/studies/notched_beam/h8_refinement/bisect3_refusal.json
```

Les tests synthétiques positifs et les mutations refusées couvrent
l'attestation, les SHA, le code solveur 1 distinct du code pilote 2, stderr,
stdout vide, le modèle, la provenance, les préfixes des seuls niveaux acceptés,
le dernier intervalle `bisect-2`, l'échec global et les preuves historiques.
