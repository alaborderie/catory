# Protocole de diagnostic `ny=1024` (prototype seul vs témoin archivé)

Préparation **bornée sans calcul** : seuls les nouveaux fichiers
`perf/phase5/precision/diagnostic_1024.py`,
`perf/phase5/precision/test_diagnostic_1024.py` et ce protocole sont ajoutés.
Aucun harnais, plafond, README, test ou résultat existant n'est modifié ; les
critères et la porte de PAUSE historiques de `perf/phase5/scale` restent
intacts. Aucun solveur, build, réseau, push, publication, dépense, VM ni
délégation n'est exécuté par cette préparation.

## Référence archivée et absence de rejeu

Le témoin est uniquement le rapport archivé
`perf/phase5/scale/results/ny1024-trial-traced.json`, SHA-256 des octets
`a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10`
(15 065 octets). En CLI, ce SHA archivé est **obligatoire et figé dans le
code** : aucun fichier témoin différent n'est accepté, même sans option.
`--require-sha256` n'est qu'une confirmation facultative ; si elle est fournie
avec une autre valeur, la CLI refuse (code 2) sans jamais remplacer le SHA
archivé. Les octets du témoin sont lus **une seule fois**, leur SHA-256 est
vérifié, puis ces mêmes octets sont décodés en JSON. En API pure,
`evaluate_diagnostic` impose en plus le contenu exact du témoin par son
empreinte canonique JSON figée
`f0e3b3d3bd0a5bb466da2af706ca5661cac3c77d2cd33cf2dde63c7f25057cc1`
(`json.dumps` trié, séparateurs compacts, ASCII, sans NaN/Infinity) ; un test
vérifie la cohérence entre l'archive chargée, son SHA d'octets et cette
empreinte canonique. Le témoin n'est **jamais rejoué** : le diagnostic compare
le bloc prototype seul à ce témoin figé. Le témoin archivé reste `scale`
cinq vecteurs (`ny=1024`, `2 100 225` nœuds, `4 194 304` T3, `4 200 450` DDL
dont `4 200 447` libres) ; son garde archivé est `RLIMIT_AS=940 507 456` o et
délai `9918,674 s`.

## API explicite (sans effet de bord)

```python
import json
from bench_precision import prototype_report_block
from diagnostic_1024 import evaluate_diagnostic

witness = json.load(open(
    "perf/phase5/scale/results/ny1024-trial-traced.json",
    encoding="utf-8",
))
result = evaluate_diagnostic(witness, prototype_report_block(run))
```

`evaluate_diagnostic(witness_report, prototype_block)` est une fonction pure
de signature inchangée : elle ne lit aucun fichier, ne lance aucun processus,
n'écrit rien et ne mute pas ses arguments. Elle accepte le bloc produit par
`bench_precision.prototype_report_block(run)` (clés `completed`, `preflight`,
`build_preflight`, `sample`, `parsed_last`, `passes_last`, `validation_last`).
Un rapport partiel, interrompu ou en échec est refusé, et tout témoin dont
l'empreinte canonique JSON diffère de l'archive est refusé.

Ligne de commande en lecture seule, sortie JSON sur stdout uniquement :

```bash
python3 -I perf/phase5/precision/diagnostic_1024.py \
  --witness perf/phase5/scale/results/ny1024-trial-traced.json \
  --prototype-block bloc-prototype.json
```

`--require-sha256 a4e8f0c9b4534a2a9f10e4331ba1ba73e212a0ee89b88f38904d6f6dad3d7a10`
reste accepté comme simple confirmation, mais ne peut jamais remplacer le SHA
archivé obligatoire. `--prototype-block -` lit le bloc JSON sur stdin. Code de
sortie `0` seulement si aucune défaillance ni aucun critère de PAUSE n'est
déclenché (revue humaine seule, aucune autorisation 10M) ; `1` si `PAUSE` ou
`FAILED` ; `2` si une entrée est illisible, hors borne, si le SHA d'octets du
témoin diffère de l'archive ou si l'option `--require-sha256` diffère.

## Conditions d'acceptation (échec fermé sinon)

- **Structure finie et DDL** : tous les champs requis sont présents et finis
  (aucun `NaN`/`Infinity`, booléens refusés comme nombres), géométrie exacte
  `ny=1024`, `nx=2048`, `nodes=2 100 225`, `elements=4 194 304`,
  `dofs=4 200 450`, `free=4 200 447`, mode prototype `pair`, header/sample/
  parsed cohérents, `passes_last` identique à `samples[0].passes` (prototype
  et témoin), cinq points témoins exacts (nœuds et coordonnées), SHA de
  sortie non nul, préflights valides avec besoins exacts recalculés depuis
  les formules de `precision_preflight.py` et `scale/scale_preflight.py`
  (`required_bytes > 0`, `estimated_peak_bytes`, `safety_factor` et
  `reserve_bytes` exacts ; résolution prototype
  `estimated_peak_bytes=235 176 032` et
  `required_bytes=1 544 093 888`, build
  `estimated_peak_bytes=67 108 864` et `required_bytes=1 207 959 552`,
  résolution témoin `estimated_peak_bytes=201 572 432` et
  `required_bytes=1 476 886 688`) et marge recalculée
  (`margin_bytes == effective_available_bytes - required_bytes`, marge non
  négative, `margin_ok=true`, swap exclu, aucun refus), pas de trace
  partielle, interrompue ou en erreur. `allocated_vector_bytes` est
  obligatoire et exact dans le préflight de résolution
  (`201 621 600` pour le prototype, `168 018 000` pour le témoin) et dans
  `sample.hard_guard` (`vector_count=6`, `required_bytes` et
  `estimated_peak_bytes` exacts pour le prototype), mais **pas** exigé dans
  `build_preflight` ; un booléen n'est jamais accepté comme nombre.
- **Validation complète réelle** : `validation_last.passed is True`,
  `failures == []`, aucun `error`/`refus`, et **toutes** les clés de contrôle
  attendues du harnais sont présentes et strictement vraies (19 contrôles
  prototype, dont `paired_residual_within_accept`,
  `rounded_residual_within_accept`, `witness_analytic_within_tolerance` ; 17
  contrôles témoin), avec cohérence des champs `witness_analytic`,
  `paired_over_rounded_ratio` et `sqrt_square_difference_indicator`. Les
  valeurs sont aussi revérifiées indépendamment du dictionnaire de contrôles.
- **Résidus vrais** : résidus vrais **apparié** et **arrondi f64**
  `<= 1e-10` (et résidu récursif rapporté `<= 1e-10`), différence relative
  finie non négative ; sinon `passed=false`, décision `FAILED`.
- **Analytique** : écart relatif maximal aux cinq points analytiques
  `<= 5e-3` (inclusif), fini, pour le prototype **et** le témoin, recalculé
  depuis les déplacements et confronté aux champs de validation.
- **Bilans et réactions** : valeurs absolues normalisées par la traction
  (`TRACTION=250 000 N`) pour les réactions et `fx`/`fy`, et moment divisé par
  `bending.MOMENT = T·E·K·H³/12 = 166 666,666… N·m` (`166666,67` arrondi)
  pour `mz`, avec la même opération `abs(total_mz_Nm) / bending.MOMENT` et les
  mêmes unités que le harnais (et non `TRACTION × LENGTH = 500 000 N·m`),
  toutes `<= 1e-8` (inclusif), finies, pour le prototype et le témoin.
  Énergie/travail cohérents (`work ≈ 2 × energy`, ratio cohérent et dans
  `(0, 1+1e-8]`).
- **Points vs témoin final (informatif)** : écarts relatifs aux cinq points
  sont exposés (`abs_max`, `relative`) mais ne bloquent pas hors critère
  analytique ; tout point absent ou non fini est **refusé**.
- **Itérations vs témoin (informatif)** : `26 187` itérations prototype contre
  `41 363` témoin final, soit `15 169 + 7 = 15 176` itérations supplémentaires
  exposées (`witness_remaining_passes_iterations = [15169, 7]`).

## Critères de diagnostic PAUSE

`decision = "PAUSE"` (avec `pause_triggers` ordonnés) si au moins un critère
est vrai ; les seuils sont stricts (`>`), les bornes égales ne déclenchent pas :

1. résidu vrai apparié **ou** arrondi `> 8e-11` ;
2. **pas exactement une passe** `accept` à **26 187 itérations** (index 1,
   `pass_iterations = total_iterations = 26 187`, `iterations` parsed/sample
   égaux) **ou** résidu récursif de cette passe différent du résidu récursif
   de la passe 1 du témoin archivé (`4.97905163475753e-11`), égalité exacte
   exigée ;
3. pic RSS `peak_rss_kib > 256 000` Kio (cohérence `peak_rss_MiB` exigée) ;
4. temps `> 3 200 s`, pris comme maximum de `wall_s`, `guarded_monotonic_s`,
   `solve_ns / 1e9` et `total_ns / 1e9`.

Une défaillance structurelle ou d'acceptation produit `passed=false`,
`decision="FAILED"`, `pause_required=true` et aucune sortie n'autorise quoi
que ce soit. **Toute sortie porte `authorizes_10m=false` et
`automatic_10m_authorization=false`**, y compris l'absence de déclencheur
(`NO_PAUSE_TRIGGERED_MANUAL_REVIEW_ONLY`, revue humaine seule).

## Garde prévue pour l'intégration ultérieure

Sans modifier le harnais maintenant, le diagnostic fige et vérifie les
valeurs attendues pour le futur bloc prototype `ny=1024` à six vecteurs :
`allocated_vector_bytes = 6 × 8 × 4 200 450 = 201 621 600` o,
`RLIMIT_AS = max(256 Mio, 4 × 201 621 600 + 256 Mio) = 1 074 921 856` o et
délai `9918,674 s` (`vector_count = 6` dans `hard_guard`, champs `sample`
cohérents, `preflight.allocated_vector_bytes` et
`sample.hard_guard.allocated_vector_bytes` obligatoires et égaux à
`201 621 600`, `build_preflight` sans `allocated_vector_bytes`). Les besoins
sont recalculés avec les formules réelles :
`estimate = 32 Mio + 6 × 8 × 4 200 450 = 235 176 032` o,
`required = ceil(estimate × 2) + 1 Gio = 1 544 093 888` o pour la
résolution, et `estimate = 64 Mio`, `required = 1 207 959 552` o pour le
build ; un `required_bytes = 0` est refusé même avec une marge cohérente.
Ces valeurs sont à vérifier lors de l'intégration ultérieure du palier
`ny=1024` dans le harnais `precision` ; tout écart est refusé par le
diagnostic.

La cohérence interne du bloc prototype (champs, préflights, validation,
empreintes) **ne prouve pas son authenticité** : un bloc synthétique ou
falsifié peut satisfaire toutes ces vérifications. Le diagnostic ne rejoue
ni le témoin ni le prototype et n'authentifie pas leur provenance ; la
comparaison reste une préparation bornée soumise à revue humaine, sans
aucune autorisation automatique.

## Tests légers

```bash
python3 -m unittest -v perf/phase5/precision/test_diagnostic_1024.py
```

Les tests utilisent des fixtures synthétiques et le rapport historique
(uniquement lecture, SHA vérifié et empreinte canonique vérifiée) : aucun
solveur ni build. Ils couvrent les frontières inclusives/exclusives (`8e-11`,
`1e-10`, `5e-3`, `1e-8`, `256 000` Kio, `3 200 s` y compris via `total_ns`,
`26 187` itérations), le moment normalisé par `bending.MOMENT` (limite et
`mz=4e-3` avec drapeaux de validation tous vrais), les besoins exacts des
préflights de résolution et de build, le rejet de `required_bytes = 0` même
avec marge cohérente, l'omission ou la valeur fausse de
`allocated_vector_bytes` (résolution et `sample.hard_guard`, jamais exigé au
build), les booléens, les bornes `effective_available_bytes =
required_bytes` (acceptée, marge nulle) et un octet en dessous (refusé), la
fixture conforme au schéma réel, la cohérence
`passes_last`/`samples[0].passes`, les faux positifs
de validation, les contradictions de champs, les NaN/Inf, les champs absents,
la falsification simultanée du résidu récursif à `4.9e-11` dans les deux
rapports en API et en CLI (rejetée par l'archive figée), l'identité exacte du
résidu récursif, les points absents/non finis et l'absence de tout
`authorizes_10m` vrai.
