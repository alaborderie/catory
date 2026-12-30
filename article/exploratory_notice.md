# Notice des études exploratoires

## Source publique et agrégats dérivés

La source Wu est une notice bibliographique publique ; son DOI est
10.26190/unsworks/23066. Aucune table tierce, aucune donnée brute, aucun
identifiant individuel de spécimen et aucune reproduction de tableau ou de données tierces ne sont publiés. Le fichier `article/exploratory_aggregates.json`
ne contient que des agrégats dérivés originaux calculés hors ligne. Le rapport
brut et les sorties de calcul ne sont pas publiés ; aucune reproductibilité publique de données absentes n'est revendiquée. Aucun chemin privé ni aucune empreinte privée n'est recopié.

## Portée et limites

La confrontation Wu est rétrospective, non aveugle et non indépendante ; elle
ne constitue aucune validation expérimentale ou structurelle et n'établit
aucune causalité. Le bilan énergie-travail du niveau h = 8 mm est conditionnel à H_R, H_D et à l'équilibre supposé ; H_D suppose une dissipation supplémentaire hors fissuration positive ou nulle. Il ne mesure pas de dissipation physique et ne prouve ni
stabilité, ni convergence spatiale ou temporelle, ni snap-back, ni validation
expérimentale, ni causalité. La décomposition travail quadrature/états est descriptive et ne sépare pas les erreurs internes non imprimées ; cette identité arithmétique sur les états imprimés ne déduit aucun statut ni refus, la cohérence conditionnelle portant sur les sous-pas. Les refus historiques et le refus unique de bisect-3 restent conservés.

## Limites Wu

La jauge LVDT de 900 mm est supposée centrée par déduction géométrique dans un prisme de 1 100 mm ; sous cette hypothèse, 100 mm restent hors jauge à chaque extrémité. La longueur de transfert de 120–140 mm n'est pas entièrement hors jauge et l'hypothèse de déformation uniforme sur 900 mm reste une approximation. Un seul spécimen par condition, aucune répétition, incertitudes non documentées, valeurs arrondies, zéro et résolution LVDT non documentés ; origine à P = 0 calculée par Eq A.1 et non lecture LVDT confirmée. La durée de la série à retrait élevé présente un écart non tranché entre 3½ semaines et 4 semaines.

## Vérification numérique T3-NONAFF-PLAST

La campagne T3-NONAFF-PLAST (6/6 cas complets en 80 pas cumulés) constitue une vérification numérique uniquement dans les tolérances préenregistrées ; aucun essai expérimental n'est comparé, et son statut PASS ne valide ni le béton armé, ni Mazars, ni l'adhérence, ni un ouvrage, et ne démontre aucun ordre de convergence.

1. Béton élastique sans fissuration et acier élastoplastique en adhérence parfaite sur une seule barre droite : pas d'endommagement, localisation, glissement, refermeture, retrait, fluage, compression endommageable, 3D ni cycles ; les contraintes béton ne sont ni vérifiées ni bornées dans le rapport compact.
2. Discrétisation spatiale limitée à trois maillages emboîtés L0/L1/L2 : accord dans la tolérance sans asymptotique ni ordre général, p_obs restant purement descriptif ; maillage non tensoriel, concentrations aux extrémités de barre et bords inclinés non résolues.
3. À 3,0 mm sous plastification totale monotone, la famille plastique {eps_p_avg, D_steel_cum} est un invariant exact exclu de la preuve spatiale et les écarts de E_total et R_x vérifient la dépendance ΔE_total = ½ U ΔR_x ; la preuve spatiale décisive porte sur 2,25 mm sous plastification partielle vérifiée.
4. Discrétisation en pas limitée à trois grilles G1/G2/G4 : l'invariance au pas sous charge monotone sans décharge et la borne de quadrature ne démontrent jamais une convergence de pas, et gap_J n'est pas une dissipation physique ; un seuil plastique dans un pas ou un échec Newton pourrait produire FAIL ou NON_CONCLUANT sans prouver l'absence d'équilibre.
5. Portée des contrôles : les valeurs publiées sont des agrégats dérivés du rapport compact hors ligne sans nouvelle exécution du solveur ni publication du rapport brut, et ne valent pas validation générale du solveur.
6. Plafond du solveur à 256 nœuds en dense direct : aucun raffinement au-delà de L2, aucune variante supplémentaire et aucun seuil modifié après essai.
7. Séparation des problèmes ouverts : cette vérification ne résout ni les refus et chutes Ep121/h8/first2, ni les refus Mazars gxy, les branches multiples ou l'absence de courbe N–ε moyenne et de loi d'adhérence.
