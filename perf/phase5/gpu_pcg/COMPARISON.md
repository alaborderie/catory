# Comparaison archivée `ny=8` / `ny=16` — aucun speedup revendiqué

Ce dossier ne compare que deux rapports immuables :

- `results/ny8-hybrid.json` (303 DDL libres), SHA-256
  `cc082155e823cea92d339bf160e5f3e904a95ea25330f2f51da824af83b5c122` ;
- `results/ny16-hybrid.json` (1119 DDL libres), SHA-256
  `f49e4362e11026e1443b446c7c0d8c3570d47528f838be0a8a39eb8ea4326253`.

```sh
python3 -B perf/phase5/gpu_pcg/compare_archives.py
python3 -B -m unittest perf/phase5/gpu_pcg/test_compare_archives.py -v
```

`compare_archives.py` vérifie d'abord le SHA-256 des octets exacts de chaque
emplacement (y compris un chemin alternatif) avant tout parsing ou analyse :
aucune API publique ne renvoie PASS sans cette vérification. Il ne lance ni
solveur, ni GPU, ni build, ni verrou, ni réseau, ni campagne, et n'écrit rien.
Les tests restent légers, en mémoire, sans fichier temporaire, et sont
découverts par `unittest discover` (`make -C perf/phase5/gpu_pcg test-light`).

## Périmètres exclus

| Archive | Raison |
| --- | --- |
| `perf/phase5/operator/results/ny128.json`, `perf/phase5/gpu/results/ny128.json` | Opérateur `P K x` seul à `ny=128`, pas une résolution PCG. |
| `perf/phase5/parallel/results/ny512-parallel-traced.json` | Solveur Blood CPU parallèle `ny=512`, campagne unique partielle en échec. |

## Contrôles communs aux seules archives `ny=8/16`

1. **Cas commun** : schéma et architecture hybrides réels (`simulated_only =
   false`), un seul cas, `ny` attendu, comptes exacts (dont `nnz`) issus de
   `gpu_pcg_preflight` et identiques côté CPU, hybride et préflights.
2. **Géométrie et références** : compte `f64` déclaré (`shaderFloat64`,
   architecture hybride `f64`), cinq témoins vérifiés contre les formules
   `bending` importées (coordonnées, nœud, valeurs exactes) et égaux des deux
   côtés ; norme RHS libre comparée au modèle de charges d'origine.
3. **Seuils et résidus** : cibles/acceptations `5e-11`/`1e-10` importées du
   harnais, résidus finis `<= accept`, quotient
   `norme_vraie_indépendante / rhs_free_norm_N` recalculé, écart solveur/indépendant
   `<= 1e-3`, contrôles de vérification vrais et dernier passage cohérent.
4. **Écarts et témoins** : `comparison.passed`, contrôles vrais ;
   `u_relative_l2` et `u_max_over_scale <= 1e-9` ; écarts énergie, travail et
   réaction recalculés depuis les champs de vérification archivés ; écarts
   absolus des témoins recalculés ; `rel_gap` des témoins et pire écart
   recalculés selon la formule originale (échelle reconstruite depuis
   `u_max_abs_m / u_max_over_scale`).
5. **Itérations** : nombre identique CPU/hybride, `operator_calls = iterations
   + 1`, compteurs du dernier passage cohérents (redémarrages PCG, pas essais).
6. **Chronos imbriqués** : `total_ns` inclut `init_ns` (côté hybride),
   `setup_ns`, `solve_total_ns` et `verify_ns` ; `operator_ns` inclut
   `upload_ns + submit_wall_ns + readback_ns` ; coûts processus et RSS séparés
   et cohérents. Aucune comparaison de vitesse n'en est déduite.
7. **Copies et VRAM** : côté hybride seulement, `h2d = d2h = dispatches =
   operator_calls`, octets `2 × 8 × dofs × operator_calls`, type
   `host_mapped_memory_copy_not_pcie_dma`, timings de transfert finis et
   positifs ; côté CPU `transfers = null`. Seuls **deux tampons applicatifs**
   sont déclarés, tous deux mémoire hôte visible/cohérente, **non
   `device_local`**. La **VRAM globale est inconnue** (`vram_global_bytes =
   null`, `vram_global_measured = false`) : aucune déduction sur le pilote ou
   les allocations globales n'est faite. Le RSS n'est pas de la VRAM.
8. **Pas de speedup** : toute clé contenant `speedup` dans une archive est
   refusée ; le rapport fixe `speedup_claimed = false`,
   `timing_verdict = not_a_speedup_comparison_single_run_per_archive` et
   `repetitions.recorded = false`.

## Archivé lu versus recalcul possible sans vecteurs

Les archives n'embarquent ni `u`, ni connectivité, ni charges par DDL. Ne sont
donc **pas** recalculés physiquement `K u`, le résidu vrai, les forces, les
réactions, l'énergie ou le travail : les valeurs archivées sont lues et leur
cohérence scalaire est contrôlée. En particulier `u_relative_l2`,
`u_max_abs_m`, `u_max_over_scale` et les SHA `u_raw_sha256` restent des lectures
archivées (seul le format hexadécimal minuscule est contrôlé) ;
`u_raw_sha256` ne peut pas être rehaché sans vecteur.
Sont recalculés sans vecteurs : quotient norme/RHS, identité travail = 2 ×
énergie, rapport énergie/exacte, écarts énergie/travail/réaction, écarts absolus
et relatifs des témoins, et norme RHS du modèle de charges d'origine.

| Grandeur archivée | `ny=8` | `ny=16` |
| --- | ---: | ---: |
| DDL / libres / nnz | 306 / 303 / 3876 | 1122 / 1119 / 14916 |
| Itérations (appels opérateur) | 173 (174) | 369 (370) |
| Résidu vrai indépendant CPU / hybride | `3.8195e-11` / `3.7429e-11` | `4.6480e-11` / `4.8086e-11` |
| `u_relative_l2` | `2.9290e-14` | `4.0705e-14` |
| Écarts énergie / travail / réaction | `4.33e-15` / `1.32e-15` / `1.34e-13` | `4.97e-14` / `2.45e-14` / `3.73e-13` |
| Tampons applicatifs (`2 × 8 × dofs`) | 4896 o | 17952 o |
| Octets copiés H2D+D2H (hôte mappé) | 851904 | 6642240 |
| `total_ns` CPU / hybride (essai unique) | 107162125 / 151626155 | 881927222 / 547061543 |

Chaque niveau est un essai unique sur machine partagée, sans répétition ni
médiane ; les périmètres chrono restent distincts et aucune accélération,
aucun gain causal ni extrapolation au-delà de `ny=8/16` n'est revendiqué.
La référence CPU et le candidat hybride partagent `reference_cpu.py` : l'accord
mesure la cohérence de l'opérateur, pas une validation indépendante du modèle.
