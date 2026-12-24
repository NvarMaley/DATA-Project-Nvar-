# Contrôles techniques SPX 2010–2023

## Couverture du brief

- BR01 → A01 et Y01
- BR02 → D01 à D03
- BR03 → D04 à T06
- BR04 → D13 à D15
- BR05 → E01 à E03
- BR06 → D08 à E06
- BR07 → D05 à D07
- BR08 → B01 à B03
- BR09 → C01 C05 T04
- BR10 → T02 T05 H03 R02
- BR11 → B09 à B11
- BR12 → B12 à B14
- BR13 → S01 à S04
- BR14 → N01 à N05
- BR15 → GPR01 à GPR04
- BR16 → GPR03
- BR17 → R04
- BR18 → H01 à H04
- BR19 → R01 à R03
- BR20 → H05 à H06
- BR21 → H07 à H08
- BR22 → A11 à A13
- BR23 → E01 à E03
- BR24 → E04 à E05
- BR25 → E06 à E07
- BR26 → Y01 à Y04
- BR27 → T03 à Q05
- BR28 → F01 à F12

## V01 • Reproductibilité

Vérifier les sorties depuis un environnement vierge, conserver les empreintes et rapprocher chaque exigence de la cellule correspondante. Expliquer les écarts par les entrées, versions, tolérances ou corrections.

### V02 • Population et indépendance

- D01–D07. Réconcilier 168 mois et 15 556 477 lignes doubles avant filtres. Tracer chaque côté avec fichier, ligne et motif principal exclusif, conserver aussi tous les indicateurs simultanés. Vérifier manuellement cas limites et doublons de règlement inconnu. Conserver les bids nuls dans l’audit. Base proposée bid positif, ask ≥ bid, spread/mid ≤ 30 %, 7–365 jours ACT/365 et K/S dans [0,7 ; 1,3]. Varier séparément ces seuils. Comparer Parquet relu et reconstruction en noyau vierge.
- D08–D15. Vérifier GSW un an contre série publiée à 0,0000006 près en décimal, unités et interpolation. Documenter les révisions possibles des séries et le décalage VIX/SKEW. Par échéance, contrôler 3 à 5 paires synchrones de fit les plus proches du spot à ±3 %, unicité et parité. Signaler le portage hors [−5 %, 10 %] et les forwards indisponibles. Garder le score hors estimation du portage. Contrôler l’heure des quotes et du sous-jacent. Pour les 127 dates étiquetées, publier la confusion SPX/SPXW et les ambiguïtés par échéance. Limiter les conclusions à la fenêtre couverte.
- C02, N05, T04. Attendus calendrier/observé à revérifier par période 2 516/2 498, 756/752, 250/249. Conserver 12 dates hors calendrier à expliquer séparément. Pour 3 522 dates × 3 méthodes, obtenir 10 566 statuts dont 105 absences attendues. Sur 3 487 séances observées, 10 461 lignes potentielles et 31 383 départs si toutes sont admissibles. Justifier chaque écart. En 2023 distinguer le 3 janvier absent, 19 séances connues et 230 de février à décembre. Journaliser tout accès antérieur et conditionner la qualification confirmatoire à ce journal.
- C01–C05. Seuil proposé de 50 contrats de fit sur 5 échéances avant ajustement, puis 25 observations sur 3 échéances pour qualifier le score. Conserver les petits échantillons en diagnostic séparé. Le score ne commande jamais le fit. Comparer toutes les cotations admissibles sans plafond, puis en sensibilité la sélection restreinte de 3 clés fit et 2 score par échéance et tranche de moneyness. Même partition par paire pour les trois méthodes. Distinguer interpolation le jour même, transfert des paramètres de la veille et prévision avec informations disponibles à la veille. Purger les labels futurs chevauchant une frontière, consigner les contrats répétés et les horizons concernés.

### V03 • Isolation

Tester les modules partagés sur des cas indépendants. Vérifier les dates, plafonds et graines de la configuration. Interrompre puis reprendre un pilote sans double comptage. Exclure les fichiers hors manifeste.

### V04 • Avant le gel

1. Préparer les données autorisées, les solveurs et les validations 00–13. Former les GP de prix et de delta séparément du GP de perte. Comparer recherche active et recherche témoin avec même budget de vrais appels, initialisations et validation indépendante.
2. Sur développement et validation seulement, préparer 16–17, ajuster 18a/18b, 19–20 et ANN01. Pour le panier, fixer les dix actifs, corrélations, gradients et rang avant l’évaluation. Pour SPY, isoler les labels ambigus et les dividendes connus à la décision. Pour le GMM, geler les critères de sélection et l’ordre des régimes. Pour les politiques, isoler trajectoires et graines de test. Vérifier sur pilote les 16 configurations de 21.
3. T01 scelle tous les choix. Exécuter ensuite 14–15 puis les volets réservés de 16–21 et ANN01, enfin 22–26. Chaque phase possède son propre point d’entrée et ses sorties. Toute modification après ouverture exige une version datée et une qualification explicite des résultats exposés.

### V05 • Contrôles numériques et statistiques

- B05–B08, Q04. Vérifier la fonction caractéristique par résolution indépendante de Riccati et limite déterministe. Rejouer les 352 cas de contrôle et 243 coins, le cas proche du forward avec test de stabilité et les panneaux 64–128 puis 128–256 en cas d’alerte. Comparer 256/400, 512/800 et quadrature stricte 1 024/1 600 à échelle de queue 0,1. Tester les variations relatives du spot 1e−4, 5e−5, 1e−5 et 2e−6. Documenter les dépassements de 1e−4 en prix et 1e−6 en delta sur toute la population. Quantifier les écarts synthétiques et de couverture et leur effet sur l’ES. Garder les valeurs brutes.
- C01–C05. Reprendre les bornes et trois départs chiffrés de la configuration gelée, 100 appels réels par départ, sondes du Jacobien incluses, TRF en boîte normalisée. Pondération inverse du carré du spread avec plancher de 0,5 point avant inversion. Signaler proximité de borne à 1 %, conditionnement ≥ 10 000 et dispersion normalisée > 0,20 entre solutions proches à max(0,005 ; 0,5 % de l’optimum). Conserver échecs et budgets épuisés. Ajouter demi-échantillon déterministe, spread ≤ 20 %, poids égaux et bornes élargies. Garder les mêmes contrats de score. Présenter résultats par jour et par cotation, bootstrap par blocs de séances consécutives sans franchir les lacunes.
- B01–B03. Distinguer succès, violations des bornes et portage absent. Revaloriser à 1e−7 près et réconcilier chaque statut sur les 168 mois.
- S01–S04. Spot 2 500, hypercube latin, 2 800/600/600 groupes entiers × 16 paires couvrant 4 × 4 strates, puis 1 024 paires de stress indépendantes. Contrôler les 130 048 côtés, parité, bornes, zones hors domaine et violations de Feller.  Comparer aux deux Heston, prix et delta, erreurs moyennes et extrêmes par strate.
- N01–N05. Reconstituer les 13 essais directs et 6 résiduels. Huit combinaisons Softplus de largeurs 64/128, profondeurs 3/4 et taux 0,001/0,0003, puis SiLU, deux répétitions et fractions 25/50 %. Résiduel 128 × 4 SiLU sur ancre Black–Scholes avec deux taux, deux répétitions et deux fractions. Adam, lots 512, plafond 100 époques, patience 12, restaurer le meilleur état de validation. Comparer régression linéaire et ancre seule. Vérifier dérivée complète par différences finies, export et relecture sur 256 observations.
- T03. Prix seul puis prix et delta, surfaces fixes et hétérogènes, lots 1, 64, 1 024 et 4 096, CPU float64, cinq échauffements et vingt répétitions en ordre tournant. Mesurer séparément préparation, compilation, inférence, calibration et coût total avec génération et apprentissage. Comparer fonction scalaire Python et callback compilé. Donner temps muraux et CPU, dispersion et seuil de rentabilité.
- H01–H04. Répliquer le call vendu ATM spot 2 500, 30 jours, multiplicateur 100, coûts 0/1 pb, rebalancement 1/5 jours. Euler à troncature complète et spot logarithmique sous Q. Vérifier martingale, financement et liquidation à la main. Trois graines de 10 000 chemins, 930 000 états dont 900 000 avant échéance et 870 003 évaluations distinctes par moteur si seul le départ est mutualisé par graine. Réconcilier 360 000 P&L. Tester 2 500/5 000/10 000 chemins par graine et 2 000 réplications bootstrap appariées stratifiées. 
- R01–R04, Y01–Y04. Séparer H4 à échéance (ES 95 %, quotidien, 1 pb) du risque principal imbriqué à h < T (ES 97,5 %, soit 750 pertes sur 30 000 à poids égaux). Comparer chaque moteur sur les mêmes états externes et tirages internes. Conserver une référence interne complète indépendante des acquisitions actives. Répliquer les tirages internes pour mesurer le biais de classement en queue. Pour Shapley, proposer deux séries de 16 coalitions, une par référence Heston. C fournit les paramètres, P calcule la prime avec ces paramètres, H fixe les positions et R revalorise le solde à h. Garder les scénarios communs, tester chaque substitution seule et les 24 permutations. Une prime commune appartient à la comparaison des deltas. Une prime dépendant de P permet d’identifier son effet dans l’attribution. Documenter les interactions et vérifier la somme dans chaque réplication.
