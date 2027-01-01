# Avis séparé : relance de bisect-3 avec un solveur plus récent

Autorisée explicitement le 2026-12-31. Cet avis **ne remplace pas**
`BISECT3_REFUSAL_NOTICE.md` : le refus du lancement unique sur `f7ee418` et
son solveur épinglé `505ba9a6…` reste tel quel, avec `bisect3_refusal.json`.
Aucun plan, seuil ou preuve historique n'est modifié.

## Ce qui a été lancé

- Même entrée figée de 27 pas (SHA-256 `e578f8d0…c7b871af`).
- Solveur de la publication `3a97c5ab`, binaire `5167b37e…0ee58b3`, `plane --direct`
  appelé directement : `h8_refinement.py run` épingle l'ancien binaire et ne
  s'applique pas.
- Code 0, stderr vide, stdout `f125e8ba…4ad92c7e`, 27 pas acceptés.

Ce résultat montre que ce solveur passe cette entrée. Il n'identifie pas
lequel des changements intervenus depuis `f7ee418` en est la cause.

## Critères figés, appliqués tels quels

| Critère | Résultat |
|---|---|
| Préfixes jusqu'à 0,90 | **PASS** |
| Localisation : chute entre 0,91875 et 0,925, résolution 0,00625 | **PASS** |
| Stabilité `bisect-2 -> bisect-3` | **FAIL** : `work_gap_J` 6,35 % > 5 % |
| Convergence `bisect-2 -> bisect-3` | **FAIL** : `work_gap_J` 6,35 % > 1 %, chute 1,81 % > 1 % |
| Verdict global | **FAIL** |

La chute dominante vaut 1 113,884 N (46,997 %). La paire `baseline ->
bisect-1` avait déjà échoué : le verdict global ne pouvait pas devenir
favorable. Les quatre niveaux mélangent deux versions du solveur. Jusqu'à
0,90, les écarts avec `bisect-2` restent sous les tolérances de préfixe
(force : 4,3e-8 N au plus, dommage nodal : 4,3e-11).

Aucune affirmation de convergence, spatiale ou expérimentale n'en découle.

## Reproduction hors ligne

Le générateur ne lance aucun solveur et écrit sa sortie en mode exclusif. Il
exige le répertoire du calcul (`model.txt`, `stdout.txt`, `stderr.txt`,
`provenance.txt`) et la sortie brute historique de `bisect-2`, non publiés :

```sh
python3 -B python/studies/notched_beam/h8_refinement/bisect3_rerun_proof.py \
  --run-dir <RUN> --bisect2-stdout <BISECT2_STDOUT> --output <RECORD.json>
```

La sortie brute de `bisect-1` n'est pas utilisée : les verdicts des deux
premières paires viennent de `bisect2_proof.json`.
