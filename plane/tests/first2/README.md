# Témoin Blood first2 — préparation publique autonome

Ce dossier public est autonome : il fonctionne depuis une archive publique
extraite sans Git, sans `phase6` et sans aucune dépendance privée. Il prépare
deux copies isolées, `reference` et `mutated`, en injectant dans les deux le
témoin exact du commit `c2242838f0b03f11943cd336cff30a5c55bf067d`, puis en
appliquant uniquement dans `mutated` la mutation de la ligne 1162 de
`plane/src/at2_spectral.blood` :

```text
- let first2 = at2_spectral_polish_first_dir(cur.residual[d2])
+ let first2 = 0u64
```

La préparation seule ne lance aucun Blood, aucun solveur, aucun build, aucun
verrou, aucun sous-processus de calcul et ne supprime jamais rien. Les
commandes d'exécution Blood et de vérification des journaux sont séparées
ci-dessous.

## 1. Préparation (commande explicite, hors découverte automatique)

Depuis la racine de l'archive publique extraite, choisir un chemin utilisateur
absolu qui n'existe pas encore. Le script crée ce dossier racine exclusivement
et refuse un dossier déjà présent, relatif ou situé dans l'archive source. En
cas de refus, choisir un autre dossier neuf ; ne rien supprimer ni nettoyer.

```sh
archive=$PWD
root="$HOME/first2-witness-neuf"
test ! -e "$root"
python3 -I plane/tests/first2/prepare_witness_copies.py \
    --source "$archive" --root "$root"
```

Le script écrit `reference/`, `mutated/` et `manifest.json` dans `$root`, sans
écrasement ni suppression. Il vérifie avant écriture l'intégrité des sources
`plane/fem/workspace` selon `plane/validation/bending.py` (liste ordonnée
`workspace.blood`, `fem/*.blood`, `plane/src/*.blood` et empreinte
`chemin\0taille\0contenu`), l'isolement complet des deux copies et les
empreintes suivantes :

| Objet | SHA-256 attendu |
|---|---|
| `plane/src/at2_spectral_tests.blood` base historique | `7074eac6ee5d7b0d3f049ed3c8ef4b1730ed14f2cf2ec24ee5cc2f35c748aa12` |
| `plane/src/at2_spectral_tests.blood` final dans les deux copies | `d44f41858553e6da242ee65168ea5a4506136de6da5d3884563c5f7108fc019b` |
| `plane/src/at2_spectral.blood` copie référence | `095d1a8ec8178b04d07d63f255f16a85372fabf080d06bccd52f06da2b9bdf1a` |
| `plane/src/at2_spectral.blood` copie mutée, ligne 1162 | `d8cab25a053021ad8c45252214458981fc6250198d164faa8de16ea74809b83c` |
| Témoin exact du commit `c224283`, octets seuls | `818879b4937b462fc9b0caa23d4e246b7705aef44593058b0613f504bec1a1f3` |
| Sources `plane/fem/workspace` de l'archive de base | `c4380be4a5dc42bba34312e5e03b50e3b4e65d96869681d05cb44966a7962777` |
| Sources `plane/fem/workspace` après témoin, référence | `2c3e3451870428feb0803218a7ea298c43d6f495b08204b4e8dcc4d9bcc6baf3` |
| Sources `plane/fem/workspace` après témoin, mutant | `82f81f0d6148870fe76d56f515b47b26a5e46fcfb1560189102c994de8332827` |

Seule la ligne 1162 de `plane/src/at2_spectral.blood` diffère entre les deux
copies. Dans le fichier de tests final, la ligne 1975 est exactement
`        assert got_some == true` ; le témoin compte 60 extras et 63 candidats.
Les compteurs d'essais 510 pour le début de la paire, 512 pour le commit de
référence (`Some`) et 511 pour le dernier essai mutant (`None`) proviennent
uniquement de la simulation Python de l'étude, pas d'une sortie Blood ; ils
sont enregistrés dans `manifest.json` (`witness_counts`) avec l'attribution
`witness_counts_source: "python_simulation"`.

Contrôles purs en lecture seule, sans écriture ni Blood :

```sh
python3 -I plane/tests/first2/prepare_witness_copies.py --source . --self-check
python3 -I plane/tests/first2/test_prepare_witness_copies.py -v
```

## 2. Exécution Blood séparée (action utilisateur)

Prérequis : Blood `0.0.22`, moteur `native`, disponible via `BLOOD` ou
`$HOME/.local/bin/blood`. La version est contrôlée avant toute commande. Les
règles de ressources du dépôt ne sont pas contournées : un seul verrou
exclusif non bloquant `/tmp/catory-heavy.lock` est pris pour toute la séquence ;
avant chaque commande un préflight bloquant contrôle la mémoire disponible de
l'hôte et de tous les ancêtres cgroup v2, swap exclu, avec plancher
`6442450944` octets (6 Gio) avant chaque `blood check` et avant la compilation
de chaque test, puis plancher `4294967296` octets (4 Gio) avant chaque test ;
chaque commande est bornée par `timeout --kill-after=10s` à 240 s au plus, avec
une fin globale bornée à 1000 s. Le préflight utilise le parseur public
`perf/phase5/scale/scale_preflight.py` de l'archive et impose les planchers
explicitement. Les empreintes des copies sont vérifiées avant de lancer Blood.
Exécuter la référence avant le mutant, une seule fois chaque commande, et
s'arrêter au premier refus ou écart sans relance : les codes retour et les
sorties attendues sont contrôlés immédiatement après chaque commande. Les
empreintes SHA-256 des copies sont vérifiées avant de lancer Blood, puis de
nouveau au §3. Les journaux et codes de retour restent dans le dossier
utilisateur préparé.

```sh
set -eu
archive=$PWD
root="$HOME/first2-witness-neuf"
blood="${BLOOD:-$HOME/.local/bin/blood}"
mkdir "$root/logs"

blood_version=$("$blood" --version)
case "$blood_version" in
    'blood 0.0.22'|'blood 0.0.22 '*) ;;
    *) printf 'Blood 0.0.22 requis: %s\n' "$blood_version" >&2; exit 1 ;;
esac

check_sha() {
    got=$(sha256sum -- "$2")
    got=${got%% *}
    if [ "$got" != "$1" ]; then
        printf 'ecart sha %s: %s attendu=%s\n' "$2" "$got" "$1" >&2
        exit 1
    fi
}

check_sha d44f41858553e6da242ee65168ea5a4506136de6da5d3884563c5f7108fc019b \
    "$root/reference/plane/src/at2_spectral_tests.blood"
check_sha 095d1a8ec8178b04d07d63f255f16a85372fabf080d06bccd52f06da2b9bdf1a \
    "$root/reference/plane/src/at2_spectral.blood"
check_sha d44f41858553e6da242ee65168ea5a4506136de6da5d3884563c5f7108fc019b \
    "$root/mutated/plane/src/at2_spectral_tests.blood"
check_sha d8cab25a053021ad8c45252214458981fc6250198d164faa8de16ea74809b83c \
    "$root/mutated/plane/src/at2_spectral.blood"

preflight() {
    python3 -I -c 'import sys
sys.path.insert(0, sys.argv[1])
import scale_preflight as p
c = p.preflight_build()
floor = int(sys.argv[2])
avail = c["effective_available_bytes"]
assert avail >= floor, f"preflight refuse: {avail} < {floor}"
print(f"preflight ok: {avail} >= {floor}")' \
        "$archive/perf/phase5/scale" "$1"
}

run_logged() {
    name=$1
    dir=$2
    shift 2
    remaining=$(( deadline - $(date +%s) - 10 ))
    if [ "$remaining" -le 0 ]; then
        printf 'fin globale depassee\n' >&2
        exit 1
    fi
    cap=$remaining
    if [ "$cap" -gt 240 ]; then
        cap=240
    fi
    if (cd "$dir" && timeout --kill-after=10s "$cap" "$@") \
        >"$root/logs/$name.log" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    printf '%s\n' "$rc" >"$root/logs/$name.rc"
    printf '%s rc=%s\n' "$name" "$rc"
}

expect_rc() {
    got=$(cat "$root/logs/$1.rc")
    if [ "$got" != "$2" ]; then
        printf 'ecart %s: rc=%s attendu=%s\n' "$1" "$got" "$2" >&2
        exit 1
    fi
}

expect_log_line() {
    grep -Fqx -- "$2" "$root/logs/$1.log" >/dev/null
}

expect_log_text() {
    grep -Fq -- "$2" "$root/logs/$1.log" >/dev/null
}

deadline=$(( $(date +%s) + 1000 ))
exec 9>/tmp/catory-heavy.lock
flock -n -x 9

preflight 6442450944
run_logged reference-check "$root/reference/plane/src" "$blood" check
expect_rc reference-check 0
expect_log_line reference-check 'ok: check'
preflight 6442450944
preflight 4294967296
run_logged reference-test "$root/reference/plane/src" "$blood" test \
    'plane.at2 spectral polish first2 mechanical witness 60 extras' \
    --engine native
expect_rc reference-test 0
expect_log_line reference-test \
    'ok listed=0 picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0'

preflight 6442450944
run_logged mutated-check "$root/mutated/plane/src" "$blood" check
expect_rc mutated-check 0
expect_log_line mutated-check 'ok: check'
preflight 6442450944
preflight 4294967296
run_logged mutated-test "$root/mutated/plane/src" "$blood" test \
    'plane.at2 spectral polish first2 mechanical witness 60 extras' \
    --engine native
expect_rc mutated-test 1
expect_log_text mutated-test 'at2_spectral_tests.blood:1975'
expect_log_text mutated-test 'false != true'
expect_log_text mutated-test \
    'listed=0 picked=1 executed=1 passed=0 failed=1 skipped=0 refused=0'

exec 9>&-
```

## 3. Vérification des journaux et des copies

Attendu :

| Commande | Code | Sortie vérifiée |
|---|---:|---|
| `blood check` dans `reference/plane/src` | 0 | `ok: check` |
| test filtré dans `reference/plane/src` | 0 | `ok listed=0 picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0` |
| `blood check` dans `mutated/plane/src` | 0 | `ok: check` |
| test filtré dans `mutated/plane/src` | 1 | `at2_spectral_tests.blood:1975`, `false != true`, `listed=0 picked=1 executed=1 passed=0 failed=1 skipped=0 refused=0` sur `assert got_some == true` |

Vérification explicite des journaux, des codes et des empreintes SHA-256
(empreintes vérifiées avant Blood puis de nouveau ici ; conserver le dossier
et les journaux en cas d'écart, ne rien supprimer) :

```sh
set -eu
root="$HOME/first2-witness-neuf"
test "$(cat "$root/logs/reference-check.rc")" = 0
grep -Fqx 'ok: check' "$root/logs/reference-check.log"
test "$(cat "$root/logs/reference-test.rc")" = 0
grep -Fqx \
    'ok listed=0 picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0' \
    "$root/logs/reference-test.log"
test "$(cat "$root/logs/mutated-check.rc")" = 0
grep -Fqx 'ok: check' "$root/logs/mutated-check.log"
test "$(cat "$root/logs/mutated-test.rc")" = 1
grep -Fq 'at2_spectral_tests.blood:1975' "$root/logs/mutated-test.log"
grep -Fq 'false != true' "$root/logs/mutated-test.log"
grep -Fq 'listed=0 picked=1 executed=1 passed=0 failed=1 skipped=0 refused=0' \
    "$root/logs/mutated-test.log"

check_sha() {
    got=$(sha256sum -- "$2")
    got=${got%% *}
    if [ "$got" != "$1" ]; then
        printf 'ecart sha %s: %s attendu=%s\n' "$2" "$got" "$1" >&2
        exit 1
    fi
}

check_sha d44f41858553e6da242ee65168ea5a4506136de6da5d3884563c5f7108fc019b \
    "$root/reference/plane/src/at2_spectral_tests.blood"
check_sha 095d1a8ec8178b04d07d63f255f16a85372fabf080d06bccd52f06da2b9bdf1a \
    "$root/reference/plane/src/at2_spectral.blood"
check_sha d44f41858553e6da242ee65168ea5a4506136de6da5d3884563c5f7108fc019b \
    "$root/mutated/plane/src/at2_spectral_tests.blood"
check_sha d8cab25a053021ad8c45252214458981fc6250198d164faa8de16ea74809b83c \
    "$root/mutated/plane/src/at2_spectral.blood"
```

## 4. Portée après le correctif J2

Les constantes et preuves historiques ci-dessus restent inchangées : elles
décrivent l'archive pré-J2 et la preuve Blood historique. Le préparateur
reconnaît aussi la génération J2 courante des sources `plane/fem/workspace`
(empreinte `55fed97d6ec05722ccea1dca3efb6b1a609ff8ce3568ab1cdf427db5b2fca1c1`)
et vérifie intégralement son inventaire, en particulier les deux seules
sources remplacées :

| Source | J2 courante | Fixture historique `c4380be4` |
|---|---|---|
| `plane/src/nonlinear.blood` | `5b9c4e4fcb81d5ee9fbe144570878ef16c922a1d98c5a5f67a38529bf5c5c55b` | `a4048a79976acb0d7b4b3e29e22d941563cf57ec5be1e3269761654112d84844` |
| `plane/src/plastic_tests.blood` | `75bdb3276eb209161ead076975de38723b7d24f05f44fa06ece6fd1b495294ac` | `4872f75ec15d0f69533cde900dc63093641f0143268040c86d9704608036170f` |

Les deux fixtures exactes de `e181908` sont des fichiers publiés distincts,
conservés physiquement sous `plane/tests/first2/history/c4380be4/plane/src/`.
Ils ne servent qu'à rétablir en mémoire les octets historiques des deux fichiers
`plane/src/nonlinear.blood` et `plane/src/plastic_tests.blood` dans la vue
historique de preuve, après vérification complète de l'identité J2. Ces octets
rétablis dans `plane/src` ne sont jamais injectés dans `reference/` ni dans
`mutated/`, qui conservent les octets J2 courants. Lorsqu'une archive entière
contient aussi les fichiers publiés sous `history/`, ils sont explicitement
exclus des deux copies `reference/` et `mutated/` sans modifier la vue
historique reconstruite.

Une archive distincte passée à `--source` doit vérifier ses propres deux
fixtures sous `plane/tests/first2/history/` avant toute copie : le script ne se
contente pas de ses fixtures locales. Toute altération, absence ou surplus
sous `plane/tests/first2/history/` dans l'archive source est refusé avant la
moindre écriture, y compris en `--self-check`. L'API interne de planification
conserve son usage sur un inventaire de sources seuls, qui utilise alors les
fixtures publiques du dossier du script. `validate_source_snapshot` reste
strictement historique. La préparation n'accepte que l'identité J2 courante :
une archive dont les deux sources sont remplacées, même par les octets
historiques, est refusée. Sont aussi refusés une génération mixte, toute
mutation même d'une des deux sources remplacées, un fichier manquant ou en
surplus, une troncature, une substitution, tout lien symbolique dans les
sources ou les fixtures, y compris un parent `history/` symbolique du dossier
des fixtures.
Le manifeste indique `source_generation`, l'empreinte J2 réelle des copies et
les empreintes historiques conservées pour la preuve. La préparation reste
sans Git, sans écriture dans l'archive et avec les mêmes commandes ci-dessus.
