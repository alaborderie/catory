# Preuve reproductible du tirant 2D couplé

`check.py` construit les données du modèle et le chargement en entrée pour
`elastic_concrete_ep_steel` et `mazars_tension_concrete_ep_steel`, exécute le
binaire Blood pour `local_net_volume` et `uniform_smeared_net`, passe le
résultat par l'adaptateur (`reinforced/tie2d_adapter.py`) qui contrôle
l'uniformité des 24 T3 et des 8 segments et intègre le travail signé avec
découpe aux seuils béton (`K0`, historique) et acier, puis appelle le
comparateur canonique avec `require_right_nodal_reactions_all_steps=True` sans
élargir aucune tolérance.

Depuis la racine du dépôt :

```sh
python3 -I reinforced/validation/tie2d_coupled/check.py
# ou : make -C reinforced verify-tie2d
```

Sortie attendue : quatre lignes `PASS ... steps=8 failures=0` (deux lois,
deux formulations de volume) et code de retour 0. La référence
`../tie2d_reference/reference.json` et le comparateur `../tie2d_compare` ne
sont ni modifiés ni contournés. Le couplage Mazars traction 2D (`nu = 0`,
`K0 AT BT`) avec acier élastoplastique est implémenté ; au pas 2 sa tangente
indéfinie est résolue directement et la branche affine reste à 44 250 N. La
convention de maintien/recharge est un seuil relatif `1e-12` sur
`max(kappa, K0)` ; les dissipations utilisent la primitive stable ou une
quadrature de Gauss à 5 points pour les petits `BT*Delta kappa`. Pour Mazars,
l'adaptateur intègre directement `sigma d eps` avec découpe des seuils,
contrôle la dissipation indépendamment (y compris une dissipation falsifiée)
et refuse toute agrégation hétérogène ou non uniaxiale ; il reste limité au
chemin affine uniaxial `nu = 0` validé.
