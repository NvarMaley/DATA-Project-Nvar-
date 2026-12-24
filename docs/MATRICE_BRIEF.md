# Recoupement du brief, de la proposition et du cours

**Document de cadrage V2, 24 décembre 2026.** Cette matrice vérifie la présence de chaque demande dans le plan. « Prévu » signifie inscrit dans le périmètre, sans préjuger de sa réalisation ni de son résultat.

## Sources à distinguer

- **B** — `SPX_Heston_Project_Brief.pdf`, discussion de projet, une page, conservée localement dans `docs/original_brief.pdf`. Source du périmètre SPX et du découpage temporel demandé.
- **P** — `ADA2026_Proposal_Maley_Nvar.pdf`, 9 novembre 2026, 190 mots, dossier privé DATA. Source de la décomposition de Shapley, des variantes d’apprentissage et des trois tests de robustesse. L’ancienne formulation commence par SPY. Le brief ultérieur place SPX européen au centre et réserve SPY à l’exercice américain.
- **U** — Décisions de l’auteur : totalité de la période, trois implémentations principales, aucune réduction silencieuse, PINN en annexe, contrôle du plan avant reprise des calculs.
- **C** — [Exigences officielles ADA 2026](https://unil-ada.github.io/materials/project/project-requirements.pdf), vérifiées le 24 décembre. Elles imposent la forme du rendu et la reproductibilité. Elles ne prescrivent pas une méthode financière particulière.
- **A** — Courriel de validation et retour de l’assistante à rapprocher des documents. Le journal antérieur mentionne le PINN en annexe. Ne pas déduire de cette mention une autorisation de réduire les autres expériences.
- **D** — Catalogues, notices de biais et fichiers `integrity.json` des archives privées. Le catalogue préalable donne les comptes attendus. Ils devront être réconciliés à partir des données brutes.

## Ce qui doit apparaître dans la V2

| ID | Source | Élément à couvrir | Place proposée et preuve attendue | Étapes |
|---|---|---|---|---|
| BR01 | B, P, U | Question financière et effet des erreurs sur les pertes extrêmes | Trois hypothèses séparées sur précision, coût et risque ; possibilité de résultat nul ou négatif | 00, 22 |
| BR02 | B, U | OptionsDX, SPX européen, toutes les périodes 2010–2023 | Les 168 mois, chaîne complète, bilan par année et par date, dates absentes explicites | 01–03 |
| BR03 | B | 2010–2019 développement ; 2020–2022 validation ; 2023 test | Séparation chronologique, test complet des 249 séances observées et analyse distincte des dates déjà consultées | 00, 03, 14–15 |
| BR04 | B | HistoricalData.net SPX et SPXW, juillet–décembre 2022 | Rapprochement sur 127 séances attendues, distinction AM/PM, séries ambiguës et sensibilité des échéances ; aucun double comptage | 04 |
| BR05 | B, P | SPY de Dubach, 2008–12 décembre 2025, cours et dividendes | Jeu américain séparé ; vérifier distributions, ajustements, exercice et couverture réelle | 19 |
| BR06 | B | Cboe VIX et courbe zéro-coupon Fed GSW | Volatilité, taux interpolés par maturité, dates disponibles et conventions. SKEW conservé comme diagnostic complémentaire | 02, 20 |
| BR07 | B | Python, DuckDB, nettoyage, liquidité et maturité | Comptes avant/après chaque filtre, doublons, bid/ask, midpoint, spread relatif, cotations incohérentes | 02 |
| BR08 | B | Black–Scholes, volatilité implicite et sourire | Inversion, statut d’échec, parité, bornes, smile par échéance et régime | 05 |
| BR09 | B | Ajustement des cinq paramètres de Heston | Objectif, contraintes, identification, départs multiples, budgets identiques et test sur contrats disjoints | 06, 09, 13, 15 |
| BR10 | U | Heston classique, Heston optimisé et MLP | Les trois sont comparés sur prix, delta, calibration, temps, couverture, risque. Deux solveurs du même modèle Heston et un substitut neuronal | 06, 11, 14–17 |
| BR11 | B, P | Différences finies pour la PDE de Heston | Solveur indépendant à deux dimensions, traitement des frontières et du terme mixte, convergence en espace, temps et domaine | 07 |
| BR12 | B, P | Monte-Carlo à réduction de variance | Simulation de Heston, prix et delta, contrôle de variance, antithétiques, erreurs de pas et intervalles | 08 |
| BR13 | B, P | Données synthétiques de Heston | Surfaces et trajectoires disjointes, prix et deltas indépendants, cas extrêmes et audit de couverture | 10 |
| BR14 | B | MLP, entraînement supervisé et dérivation du prix | Réseau direct et résiduel, baseline linéaire, sensibilité architecture, gradient complet en spot, contrôles économiques et benchmarks | 11, 14 |
| BR15 | B, P | Processus gaussien, prix, sensibilités et incertitude | GP régressif, noyaux et calibration des intervalles de prédiction ; prix et delta hors apprentissage | 12, 14 |
| BR16 | B, P | Recherche active des paramètres de Heston | Optimisation bayésienne de la perte, comparaison au solveur classique au même coût en évaluations | 13 |
| BR17 | B, P | Apprentissage actif pour le risque | Choix des scénarios à revaloriser, comparaison aléatoire et complète, contrôle du biais de sélection | 17 |
| BR18 | B, P, U | Delta-hedging, P&L, frais | Portefeuille et chemins identiques pour les trois méthodes ; livre de trésorerie, couverture quotidienne et tous les cinq jours, frais et rotations | 16 |
| BR19 | B, P | Monte-Carlo imbriqué et Expected Shortfall | Scénarios externes, simulations internes distinctes à horizon strictement avant l’échéance, VaR/ES 95 %, 97,5 % et 99 %, bruit des deux niveaux | 17 |
| BR20 | B, P | LSTM de couverture | Politique séquentielle, état disponible au temps de décision, entraînement/test de trajectoires séparés, comparaison à coûts identiques | 18a |
| BR21 | B, P | Reinforcement learning de couverture | Vraie politique à gradient de politique avec récompense tenant compte des coûts, référence delta et LSTM, graines et stress | 18b |
| BR22 | B, P, U | PINN | **Annexe dédiée maintenue** : résidu PDE de Heston, terminal et frontières, entraînement, prix, delta, coût et comparaison au MLP | ANN01 |
| BR23 | B, P | Exercice anticipé SPY | Extension incluse : arbre ou PDE américaine, dividendes, arbre boosté et GP de classification, étiquettes théoriques distinguées des observations | 19 |
| BR24 | B, P | Panier à dix actifs et sous-espaces actifs | Extension incluse : sensibilités, directions actives, spectre, dimension retenue sur validation, comparaison au modèle sans réduction | 20a |
| BR25 | B, P | Régimes de volatilité par mélange gaussien | Extension incluse : GMM, sélection de K, probabilités et incertitude, mesure des écarts de chaque méthode en période de stress | 20b |
| BR26 | B, P | Attribution Shapley sur quatre modules | 16 configurations complètes si les quatre substitutions sont définies indépendamment, vérification de la somme, intervalles et interactions | 21 |
| BR27 | B, U | Évaluation appariée des résultats et du calcul | Même contrat, même état, même cible, mêmes chocs ; erreurs, dispersion, ES, temps de mise en place et d’entraînement, coûts complets | 14–22 |
| BR28 | C | Publication, reproduction, licences et déclaration IA | Notebooks indépendants, figures et tableaux générés, rapport SIAM, dépôt identifiable et public, vidéo et notification | 23–26 |

**Aucune expérience du brief n’est supprimée.** Les trois stress tests sont facultatifs dans le document d’origine, mais figurent dans la version demandée. Le PINN est placé en annexe. Shapley reste soumis à un vrai test d’indépendance des modules. Une impossibilité doit produire un constat argumenté et une décision, jamais un remplacement par des résultats inventés.

## Liens avec les supports du cours

Répertoire local privé consulté : `Desktop/Advenced Data  copie/`, diapositives et notes explicatives. Numéros = pages PDF. Vérifier l’édition effectivement citée dans le manuscrit ; certains noms de fichiers comportent 2025. Les diapositives illustrent les méthodes ; elles ne rendent pas obligatoire l’emploi de chaque algorithme du cours.

| Cours | Ancrage dans le projet | Contrôle à montrer |
|---|---|---|
| 1a, 1b, 3a, 3b | Projet individuel, environnement, Python, Git/GitHub | Exécution de chaque étape depuis un noyau neuf et historique de dépôt |
| 4, régression, pp. 18–29, 49, 80–88 | Perte, modèle linéaire, séparation, surapprentissage | Baseline, courbes de validation, coefficients estimés uniquement sur train |
| 6, classification, pp. 111–129 | Boosting et classification d’exercice | Matrice de confusion, précision-rappel, coût des erreurs |
| 7, pp. 48–54, 65–78, 83–95, 100–108 ; 8, pp. 3–9 | MLP, rétropropagation, régularisation, Keras | Dimensions, activation, normalisation, graines, arrêt anticipé et courbes d’apprentissage |
| 8, pp. 20–22, 42–50 | Séquences et LSTM | États passés seulement, horizons et masquage |
| 9, pp. 11–12 | Résidu de PDE, terminal et conditions aux limites | Extension de l’exemple Black–Scholes à Heston ; convention de temps explicitée |
| 10, pp. 32, 60–63 | GP et application Heston, grille 30×30 / test 40×40 | Incertitude calibrée et contrôle hors grille, apport propre face au cours |
| 11, pp. 16–28 | Apprentissage actif et sous-espaces actifs | Nombre d’appels, gradients, stabilité du spectre et erreur hors échantillon |
| 12, pp. 41–43 et 77 | Mélanges gaussiens et clustering | BIC, stabilité, probabilités, absence de labels futurs |
| 13 | Apprentissage par renforcement | Environnement, états, actions, récompense, politique et coût de transaction |
| 14, pp. 10–16 | Processus de recherche, transparence, communication | Résultats négatifs, figures, conclusions et présentation honnête |

## Conventions de recherche


- Les deux calculateurs de Fourier restent dans l’étude. Le solveur PDE et le Monte-Carlo sont des validations numériques indépendantes supplémentaires.
- Une calibration sur les contrats d’une même journée et une évaluation sur des dates futures sont deux expériences distinctes.
- Une couverture jusqu’à l’échéance et une simulation imbriquée à horizon résiduel sont deux expériences distinctes.
- Les rôles du GP en calibration et dans la queue de perte sont tous deux inscrits, ainsi que les politiques séquentielles et les stress tests.
- La matrice est exhaustive pour le périmètre demandé. Chaque résultat, délai et droit d’utilisation reste à vérifier individuellement.
