# Comparateur EF — tirant 2D béton armé (`tie2d_compare`)

Le [calcul couplé](../tie2d_coupled/README.md) couvre le béton élastique et l’acier élastoplastique. La branche Mazars reste une référence analytique.

Ce dossier fournit un comparateur Python **bibliothèque standard uniquement** (sans import de solveur ni de l'oracle) destiné à vérifier les résultats éléments finis du tirant 2D couplé face à la référence analytique [`../tie2d_reference/reference.json`](../tie2d_reference/reference.json).

> **Portée.** Aucun calcul éléments finis n'est exécuté ici. Les tests unitaires de `test_comparator.py` utilisent exclusivement des jeux synthétiques en mémoire pour vérifier les règles d'acceptation et de rejet du comparateur.

Pour vérifier une formulation, utiliser l’historique complet et activer
`--require-right-nodal-reactions-all-steps`. Un pas isolé sans partage nodal
ne distingue pas les deux formulations. L’option `--reference` accepte une
copie des données canoniques. En Python, passer le résultat de
`load_reference()` sans le modifier. Les champs inconnus sont ignorés.
Si le champ `converged` figure dans le résultat, il doit valoir `true`.

## 1. Utilisation rapide (API et CLI)

### API Python (par pas ou historique complet)

```python
from reinforced.validation.tie2d_compare import compare_history, compare_step, load_reference

ref = load_reference()

# Contrôle d'un pas isolé
step_report = compare_step(
    step_payload,
    law="elastic_concrete_ep_steel",      # ou "mazars_tension_concrete_ep_steel"
    formulation="local_net_volume",       # ou "uniform_smeared_net"
    step_index=3,
    tangent_mode="analytical",            # "analytical" | "fd_f64" | "secant"
    reference=ref,
)

# Contrôle d'un historique complet (pas 0..7 sans lacune ni réordonnancement)
history_report = compare_history(
    history_payload,
    reference=ref,
    require_right_nodal_reactions_all_steps=False,
)
```

### Ligne de commande

```sh
python3 -I reinforced/validation/tie2d_compare/comparator.py result_history.json
python3 -I reinforced/validation/tie2d_compare/comparator.py result_history.json --json
python3 -I reinforced/validation/tie2d_compare/comparator.py step3.json \
  --step 3 --law elastic_concrete_ep_steel --formulation local_net_volume
```

Codes de retour : `0` (succès), `1` (écart ou rejet), `2` (erreur d'entrée ou d'arguments).

## 2. Tolérances appliquées (strictement reprises de `reference.json`)

Toutes les tolérances sont lues directement dans `reference.json["tolerances"]` sans aucun élargissement, avec la règle combinée `|a - e| <= max(abs_tol, rel_tol * |e|)` :

| Grandeur | Tolérance relative | Tolérance absolue |
| --- | --- | --- |
| Déplacement nodal (`u_bar_m`, `ux_m`, `uy_m`), coordonnées, `kappa`, `damage`, `plastic_strain`, `alpha` | `1e-12` | `1e-15` (m ou sans dim.) |
| Réactions globales et nodales (`reaction_right_N`, `reaction_left_N`, `reaction_y_N`, `right_nodal_reactions_N`) | `1e-12` | `1e-9 N` |
| Contraintes (`concrete.stress_Pa`, `steel.stress_Pa`) | `1e-12` | `reaction_abs_N / Ac_net` (béton) ou `reaction_abs_N / As` (acier) |
| Tangente analytique / sécante (`tangent_N_per_m` en mode `analytical`, `secant_N_per_m`, `concrete.tangent_Pa`, `steel.tangent_Pa`) | `1e-11` | `0` |
| Tangente globale par différence finie `f64` (`tangent_N_per_m` uniquement, en mode `fd_f64`) | `1e-8` | `0` |
| Énergies, dissipations et bilan énergétique ($U + \Phi = W_{\text{ext}}$) | `1e-12` | `1e-12 J` |
| Résidu nodal libre normalisé (`max_free_residual_N / max(|R_x_ref(L)|, 1 N)`) | `<= 1e-12` | `max_free_residual_N >= 0` |

## 3. Rejets garantis

- **Valeurs non finies, entiers géants ou mal typés** : `NaN`, `+inf`, `-inf`, `null` explicite (y compris sur les champs optionnels tels que `right_nodal_reactions_N` ou `tangent_mode`), entiers hors plage `f64` (ex. `10**400`, sans `OverflowError`), booléens (`true`/`false`), chaînes.
- **Clés JSON doublées et métadonnées contradictoires** : toute clé JSON dupliquée est rejetée au chargement (exit code `2`) ; toute contradiction entre `law`/`formulation`/`tangent_mode` d'un pas et ceux de l'historique ou des arguments CLI (`--step`) est rejetée.
- **Référence relâchée** : tout fichier `--reference` qui diffère des données canoniques de `tie2d_reference/reference.json` est refusé (exit code `2`).
- **Lacunes et désordre** : champ requis absent, historique incomplet, pas dupliqué ou permuté, nombre de nœuds $\neq 20$, ordre des nœuds $\neq 0\dots 19$ (ligne par ligne `iy * 5 + ix`), coordonnées décalées, `max_free_residual_N` incohérent avec `max_free_residual_x_N`/`max_free_residual_y_N`.
- **Formulation incorrecte** : répartition nodale sur $x = L$ (`right_nodal_reactions_N` obligatoire au pas 3 élastique **et** au pas 2 Mazars, et vérifiée partout si présente) qui ne correspond pas à la formulation déclarée (`local_net_volume` vs `uniform_smeared_net`) ou crée un moment non nul autour de $y = H/2$.
- **Sortie `--json` stricte** : RFC 8259 sans `Infinity` ni `NaN`, même en cas de `FAIL`.
- **Branche localisée au pas 2 Mazars malgré résidu bas** : même si `max_free_residual_N` est sous seuil (`<= 1e-12 * max(|R_x|, 1)`), le contrôle obligatoire du champ nodal affine sur les 20 nœuds et de la réaction globale rejette toute bifurcation localisée.

## 4. Contrat minimal pour l’adaptateur Blood

L'adaptateur Blood devra convertir la sortie du solveur couplé en un objet JSON d'historique (ou en objets de pas unitaires) **sans jamais recopier les valeurs de `reference.json`** :

```json
{
  "schema_version": 1,
  "law": "elastic_concrete_ep_steel",
  "formulation": "local_net_volume",
  "tangent_mode": "analytical",
  "steps": [
    {
      "step": 3,
      "u_bar_m": 0.0024,
      "reaction_left_N": -1473367.924528302,
      "reaction_right_N": 1473367.924528302,
      "reaction_y_N": 0.0,
      "max_free_residual_N": 0.0,
      "tangent_N_per_m": 551992924.5283018,
      "nodes": [
        {"node": 0, "x_m": 0.0, "y_m": 0.0, "ux_m": 0.0, "uy_m": 0.0}
      ],
      "right_nodal_reactions_N": [
        {"node": 4, "y_m": 0.0, "Rx_N": 225000.0},
        {"node": 9, "y_m": 0.05, "Rx_N": 511683.96226415096},
        {"node": 14, "y_m": 0.10, "Rx_N": 511683.96226415096},
        {"node": 19, "y_m": 0.15, "Rx_N": 225000.0}
      ],
      "concrete": {
        "regime": "elastic",
        "kappa": 0.0,
        "damage": 0.0,
        "stress_Pa": 90000000.0,
        "stored_energy_J": 1587.6,
        "dissipation_cum_J": 0.0
      },
      "steel": {
        "regime": "plastic",
        "stress_Pa": 501226415.0943396,
        "plastic_strain": 0.0006132075471698114,
        "alpha": 0.0006132075471698114,
        "stored_energy_J": 143.64905660377357,
        "dissipation_cum_J": 73.58490566037736
      }
    }
  ]
}
```

### Règles impératives côté adaptateur Blood

1. **Ordre des 20 nœuds** : émettre tous les 20 nœuds dans l'ordre `0..19` (`node = iy * 5 + ix`, `x = ix * 0.20 m`, `y = iy * 0.05 m`), avec les coordonnées du maillage effectivement résolu et les déplacements `(ux_m, uy_m)` calculés par le solveur.
2. **Réactions sur $x = L$** : émettre `right_nodal_reactions_N` aux 4 nœuds `[4, 9, 14, 19]` (obligatoire au pas 3 élastique et au pas 2 Mazars, recommandé sur tous les pas) ; `Rx_concrete_N` et `Rx_steel_N` sont optionnels mais validés s'ils sont présents.
3. **Tangente vs sécante** : en mode `"analytical"` ou `"fd_f64"`, fournir `tangent_N_per_m` ($dR_x(L)/d\bar{u}$). La tolérance `1e-8` du mode `"fd_f64"` s'applique uniquement à la tangente globale `tangent_N_per_m` (les tangentes matériau `concrete.tangent_Pa` et `steel.tangent_Pa` restent contrôlées à `1e-11`). En mode `"secant"`, fournir `secant_N_per_m` ($K_S = (A_{c,\text{net}}(1-D)E_c + A_s E_s)/L$, distinct du rapport corde $R_x(L)/\bar{u}$ après plastification).
4. **Limites du contrôle d'uniformité côté comparateur** : le contrat minimal ne transporte qu'un résumé scalaire des états matériau (`concrete.*`, `steel.*`) par pas ; le comparateur vérifie l'uniformité cinématique via le champ nodal complet sur les 20 nœuds, mais ne reçoit pas les 24 tenseurs T3 ni les 8 segments acier individuellement. L'adaptateur Blood doit donc vérifier lui-même l'uniformité élémentaire (écart max-min sur les 24 T3 béton et 8 segments acier) avant d'émettre les états scalaires, ou reporter le pire écart, sans jamais moyenner silencieusement un champ hétérogène pour masquer une localisation.
5. **Champs optionnels validés s'ils sont émis** : `strain`, `secant_N_per_m`, `stored_energy_J`, `dissipation_step_J`, `dissipation_cum_J`, `external_work_step_J`, `external_work_cum_J`, `max_free_residual_x_N`, `max_free_residual_y_N`, `concrete.{force_N,dissipation_step_J,tangent_Pa,secant_Pa}`, `steel.{yield_Pa,force_N,dissipation_step_J,tangent_Pa}`.

## 5. Exécution des tests unitaires

```sh
python3 -I -m unittest discover -s reinforced/validation/tie2d_compare -v
```
