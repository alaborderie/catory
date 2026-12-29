# Preuve reproductible du tirant 2D couplé

`check.py` construit les données du modèle et le chargement en entrée, exécute
le binaire Blood pour `local_net_volume` et `uniform_smeared_net`, passe le
résultat par l'adaptateur (`reinforced/tie2d_adapter.py`) qui contrôle
l'uniformité des 24 T3 et des 8 segments et intègre le travail avec découpe au
seuil d'acier, puis appelle le comparateur canonique avec
`require_right_nodal_reactions_all_steps=True` sans élargir aucune tolérance.

Depuis la racine du dépôt :

```sh
python3 -I reinforced/validation/tie2d_coupled/check.py
# ou : make -C reinforced verify-tie2d
```

Sortie attendue : deux lignes `PASS ... steps=8 failures=0` et code de retour 0.
La référence `../tie2d_reference/reference.json` et le comparateur
`../tie2d_compare` ne sont ni modifiés ni contournés. Le cas Mazars reste
préparé mais non implémenté dans cet incrément ; `concrete_mazars` est refusé
explicitement.
