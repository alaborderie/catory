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

## 4. Publication 40 et générations des sources

La préparation travaille toujours sur la génération `plane_strain` de la
publication 40, dont l'empreinte SHA-256 avant intégration du témoin est
`a5ae2b19745a2a3b8aac4e397843529c78ed90b020a8727875674de84dd61497`.
Les copies `reference/` et `mutated/` contiennent cette génération, et non les
sources actuelles de l'archive.

### Sources modifiées depuis la publication 40

En mémoire, chaque source ci-dessous est remplacée par sa fixture sous
`plane/tests/first2/history/a5ae2b19/`, quel que soit son contenu
actuel. Une évolution ultérieure de ces fichiers ne demande donc rien.

| Source | Fixture épinglée `a5ae2b19` |
|---|---|
| `fem/parallel.blood` | `00750f919b75f577d3099e09c227f681ff35c3711b1e52afaf8c6398e473d26a` |
| `fem/solve.blood` | `13bba37d333b04cd705df34ff1d83df98a01d3418bae9a88b404aebf81690eb7` |
| `fem/sparse.blood` | `409f31cf83c8f778152cc9ba1adde5e8cbb8e36b655dd947b010c12a0583fbb5` |
| `fem/wide.blood` | `404084adea2109cc846856e0f774010b457bbaedba287955e6a67dba22a31f75` |
| `plane/src/at2_spectral.blood` | `095d1a8ec8178b04d07d63f255f16a85372fabf080d06bccd52f06da2b9bdf1a` |
| `plane/src/at2_spectral_tests.blood` | `7074eac6ee5d7b0d3f049ed3c8ef4b1730ed14f2cf2ec24ee5cc2f35c748aa12` |
| `plane/src/input.blood` | `3c90bb07401be0c0f829e6ec8e02e1b71861e76dce6ce3aee9c74f3a0ce8ff3b` |
| `plane/src/main.blood` | `5c7c1ea8a49b8584381c17c6b53798f4614057f3c1e4ea87c209ce2410ad591c` |
| `plane/src/mechanism.blood` | `2e0a2cfd72941a01615628a87e1ae86c8fc86d999edac820de5f7ba624ab2ae9` |
| `plane/src/model.blood` | `aa462cebb6b9f557fc76c58eb4a8f4da1da5a2a63d7384d9cc30e1cf47ec965f` |
| `plane/src/nonlinear.blood` | `5b9c4e4fcb81d5ee9fbe144570878ef16c922a1d98c5a5f67a38529bf5c5c55b` |
| `plane/src/plastic_tests.blood` | `75bdb3276eb209161ead076975de38723b7d24f05f44fa06ece6fd1b495294ac` |

Quatre sources ajoutées depuis sont retirées de la vue :
`fem/solve_tests.blood`, `plane/src/at2_stability.blood`, `plane/src/axisymmetric.blood` et
`plane/src/axisymmetric_tests.blood`.
Le manifeste les liste dans `restored_to_pinned_sources` et
`removed_later_sources`. L'arbre obtenu doit avoir l'empreinte épinglée :
tout autre changement ou ajout est refusé. Deux contenus connus ne sont pas
remplacés et restent jugés par les contrôles suivants : les octets obsolètes
`c4380be4` et le fichier de tests avec le témoin intégré.

La première évolution d'une autre source demande d'ajouter sa fixture (les
octets de la publication 40) et son empreinte au préparateur ; un nouveau
fichier source demande de l'ajouter à la liste des ajouts.

Les constantes et les preuves Blood des sections 1 à 3 restent celles de
l'archive historique pré-J2. La préparation vérifie les trois générations en
mémoire, sans Git et sans écriture dans l'archive.

### Correctif J2

La génération J2 avait pour empreinte
`55fed97d6ec05722ccea1dca3efb6b1a609ff8ce3568ab1cdf427db5b2fca1c1`.
La publication 40 conserve les deux sources du correctif J2 et les deux
fixtures historiques dont les octets proviennent de `e181908`.

| Source | J2 et plane_strain | Fixture historique `c4380be4` |
|---|---|---|
| `plane/src/nonlinear.blood` | `5b9c4e4fcb81d5ee9fbe144570878ef16c922a1d98c5a5f67a38529bf5c5c55b` | `a4048a79976acb0d7b4b3e29e22d941563cf57ec5be1e3269761654112d84844` |
| `plane/src/plastic_tests.blood` | `75bdb3276eb209161ead076975de38723b7d24f05f44fa06ece6fd1b495294ac` | `4872f75ec15d0f69533cde900dc63093641f0143268040c86d9704608036170f` |

### Modifications de la publication 40

Les cinq sources suivantes ont changé depuis J2. Pour chacune, les octets de
J2 sont identiques à ceux de la fixture historique.

| Source | SHA-256 plane_strain | Fixture historique `c4380be4` |
|---|---|---|
| `plane/src/coupling.blood` | `b802464f6213b8bca28a62c911a1b87d630e70af86ba9261e7d1bac92652eb36` | `b071c1f3360905520ad7be270932cc83c510f8a6fcc045121bb4616faf7a1fc0` |
| `plane/src/element.blood` | `bfeede9fdd2e5e538b65c46d0ecc2e39ef6d4f2213cd8b1023e38d8e1ec2c834` | `6e53109b36061c98d8127c4f2e6fb566488cd05b90fd383ec4b9278d06731ccc` |
| `plane/src/input.blood` | `3c90bb07401be0c0f829e6ec8e02e1b71861e76dce6ce3aee9c74f3a0ce8ff3b` | `ea644e50722fdc05396b1bfd953c43fbf614b59cf9044374c2ef91d7a5e57f1a` |
| `plane/src/main.blood` | `5c7c1ea8a49b8584381c17c6b53798f4614057f3c1e4ea87c209ce2410ad591c` | `709b90f3e9ee48b10e9325f02b1e2ec3dccc1fd74b66fba14bc80732b69ec1ee` |
| `plane/src/model.blood` | `aa462cebb6b9f557fc76c58eb4a8f4da1da5a2a63d7384d9cc30e1cf47ec965f` | `424e747441566e055827c177b722e9be5e6f484bb7f9c70a6a6eedc5b5b11829` |

Les deux nouvelles sources n'ont pas de fixture historique.

| Source ajoutée | SHA-256 plane_strain |
|---|---|
| `plane/src/plane_strain.blood` | `a573202f4f028ce4699a7d6395cebb0cf4eee5a5d9b160a17d3ff23acd205a64` |
| `plane/src/plane_strain_tests.blood` | `9508f19ce000443b27c4edc4735ac627a270ecfd9b2da570eebd6362ff8ee987` |

### Vérification en mémoire

Après ce retour à la publication 40, la chaîne stricte
`plane_strain -> J2 -> historical` utilise exactement sept
fixtures sous `plane/tests/first2/history/c4380be4/plane/src/`, portant les
mêmes noms que les sept sources remplacées.

1. Le préparateur vérifie l'inventaire et l'empreinte complète de
   `plane_strain`. Il accepte le témoin déjà intégré uniquement si toutes
   les empreintes correspondent à la référence avec témoin.
2. Pour reconstruire J2, il rétablit les cinq fichiers modifiés par la
   publication 40 et retire les deux ajouts de la vue en mémoire. Il vérifie
   l'empreinte J2 avant de poursuivre.
3. Il rétablit ensuite `nonlinear.blood` et `plastic_tests.blood` pour
   retrouver la génération historique `c4380be4`. La fonction
   `validate_source_snapshot` reste strictement historique.

Les copies `reference/` et `mutated/` conservent les sept sources remplacées
et les deux ajouts de `plane_strain`. Les fixtures des deux dossiers en sont
exclues.
Le manifeste indique `source_generation` égal à `plane_strain`, les empreintes
des vues d'entrée `j2_sources_sha256` et `historical_sources_sha256`, puis les
empreintes des deux copies pour chaque génération.

| Champ du manifeste | Référence | Mutation |
|---|---|---|
| `solver_sources_sha256` | `e7e2e94b5939e8baa69ff451fac76b677fe133e4ebb5eae8be4ffb9d38509d94` | `df0f8408b4e91210cbdccc0f80f7829f2578a80ac7d0f0151eff287d62e11f77` |
| `j2_solver_sources_sha256` | `9abfa419d6e78e5726ca63b108d557172fe0ed33c4950a374d2384934e0ec7ea` | `8348d2b2b347a37a0669449a517dbc4cf4f0df5481cd71dd544ff57a013d37ad` |
| `historical_solver_sources_sha256` | `2c3e3451870428feb0803218a7ea298c43d6f495b08204b4e8dcc4d9bcc6baf3` | `82f81f0d6148870fe76d56f515b47b26a5e46fcfb1560189102c994de8332827` |

### Refus avant écriture

Une archive historique, une archive J2 obsolète ou une génération mixte est
refusée. Revenir à une seule ancienne source, ajouter les deux nouveaux
fichiers à J2 ou les retirer tous deux en gardant les cinq modifications
produit une génération mixte. Un seul ajout manquant rend l'inventaire
incomplet. Toute altération, troncature, substitution, absence ou présence
en surplus dans les sources vérifiées ou les fixtures entraîne un refus.
Cela vaut aussi si le témoin est déjà intégré. Les liens symboliques sont
interdits dans les sources et les fixtures, y compris sur les répertoires
et le parent `history/`.

Une archive distincte passée à `--source` doit fournir ses propres fixtures,
sept sous `history/c4380be4/` et douze sous `history/a5ae2b19/`, dans
`plane/tests/first2/`. Leur contrôle précède toute
écriture et s'applique aussi à `--self-check`. Aucun fichier ou répertoire
supplémentaire n'est admis dans cet inventaire. Seule l'API interne appelée
avec un inventaire de sources seules peut utiliser les fixtures du script.
