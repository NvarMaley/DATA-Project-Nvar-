# Checklist maître • SPX–Heston 2010–2023

**Cadrage à valider • STOP G0 • 24 décembre 2026**

Cette liste couvre les 168 mois du projet. Elle n’atteste pas une exécution. Elle accompagne le [brief](docs/MATRICE_BRIEF.md), le [protocole de recherche](docs/PROTOCOLE.md) et les [décisions ouvertes](docs/DECISIONS.md). Une case cochée signifie que la preuve du contrôle existe. « Prévu » ou « déjà tenté en développement exploratoire » ne permet pas de cocher une expérience.

**Règle de clôture.** Les [contrôles détaillés](docs/CONTROLES.md) font partie intégrante des cases ci-dessous. Les références BR désignent la [matrice](docs/MATRICE_BRIEF.md). Les numéros des notebooks indiquent le thème. L’ordre d’exécution suit les verrous ci-dessous.

- [ ] **V01** Rapprocher chaque exigence du protocole de sa preuve et documenter les écarts.
- [ ] **V02** Vérifier les 28 correspondances BR et le retour pédagogique avant validation du périmètre.
- [ ] **V03** Lever les écarts des scripts provisoires listés dans l’audit avant toute production scientifique.
- [ ] **V04** Avant G1, exécuter uniquement les parties de développement et validation, y compris les politiques, extensions, PINN et pilotes de risque. Séparer les fichiers de préparation et de test.
- [ ] **V05** Après G1, réconcilier le registre exhaustif à trois méthodes, les échecs et les coûts. Vérifier séparément reproductibilité et confirmation.

## 0. Prérequis de cadrage

- [x] **G00** Isoler le dossier de recherche et les données privées.
- [x] **G01** Relire le brief de discussion et la proposition du 9 novembre. Enregistrer leurs différences dans la matrice, y compris les extensions et la condition d’attribution.
- [x] **G02** Relire les exigences officielles 2026 et rapprocher les méthodes des supports ADA locaux. Conserver les sources et les pages dans la matrice.
- [x] **G03** Identifier les archives privées couvrant 2010–2023 et les jeux auxiliaires. Distinguer couverture annoncée et observations réellement utilisables.
- [x] **G04** Consigner l’exposition antérieure à janvier 2023, aux données synthétiques et aux anciens scénarios ; conserver les résultats antérieurs à part.
- [x] **G05** Mettre en pause les calculs anticipés. Le journal préliminaire signale une préparation 2010–2022, des labels synthétiques, deux calibrations partielles et un entraînement interrompu. Ces éléments ne sont pas homologués.
- [ ] **G06** Retrouver la preuve de l’accord pédagogique et vérifier l’interprétation du passage de SPY à SPX, du PINN et des extensions.
- [ ] **G07** Valider avec l’auteur le périmètre, les méthodes, le statut du test déjà consulté, les moyens disponibles et la répartition manuscrit/annexes.
- [ ] **G08** Confirmer la faisabilité avant la date limite, la place disque et les exigences Nuvolos ; consigner l’éventuel arbitrage de l’auteur. Une difficulté n’autorise aucun retrait automatique.

- [x] **G09** Isoler les essais préliminaires, préparer la configuration, les contrats par notebook et la structure du rapport. Preuve dans [DEPART](docs/DEPART.md).
- [x] **G10** Tester le démarrage des cellules de préparation en noyaux indépendants, contrôler les versions et la présence des fichiers locaux. Le contrôle des contenus relève de D01–D15.

**POINT G0 BLOQUANT.** Le cadrage ne lance aucun calcul. Attendre une instruction explicite de démarrage après revue des décisions. Les expériences restent ouvertes.

## 1. Principes communs à toutes les étapes futures

- [ ] **P01** Chaque notebook correspond à une étape, avec but, données et méthodes, hypothèses, unités, sorties persistées, contrôles, limites et conclusion. Chaque bloc de code utile doit être expliqué.
- [ ] **P02** Déclarer les prérequis de chaque notebook depuis le disque, exécuter intégralement dans un nouveau noyau et vérifier les copies exécutées contre leurs sources. Prévoir un accès local direct aux copies avec sorties visibles.
- [ ] **P03** Importer le code partagé depuis des modules Python. Documenter chaque réutilisation de code, les sources de cours, le code extérieur et l’assistance générative, y compris les fonctions portées en C.
- [ ] **P04** Manifeste par étape : dates et version du code, tables d’entrée, SHA-256, versions Python, compilateur et bibliothèques, graines, paramètres, nombre de lignes, coût total et motifs d’échecs.
- [ ] **P05** Prévoir une reprise sur empreintes uniquement, un journal par lancement, une commande intégrale et une commande par étape. Aucun plafond de calcul ou changement de population non déclaré.
- [ ] **P06** Marquer les données brutes, secrets, environnements, caches et résultats privés comme exclus de la publication. Vérifier les licences applicables aux données et au code. Publier le protocole de reconstruction.

## 2. Carte des notebooks et contrôles à produire

Les numéros sont des identifiants prévisionnels. Ils ne désignent pas des notebooks déjà terminés. Un sous-numéro donne un notebook séparé et reproductible.

### 00 — Protocole, sources, environnement

- [ ] **A01** Définir les hypothèses testables, les comparaisons principales et secondaires, les seuils, tous les stress tests et l’ordre de lecture des résultats. Documenter les limites liées aux données déjà consultées.
- [ ] **A02** Inventorier Python, GPU/CPU, RAM, espace libre, dépendances compilées, versions, paramètres des threads, temps et profils. Vérifier que le calcul complet reste réalisable sur le périmètre autorisé.
- [ ] **A03** Produire le catalogue de provenance et les instructions d’acquisition conformes aux droits. Vérifier les deux archives OptionsDX, le calendrier, le VIX, le SKEW, les taux, la référence indépendante de règlement, SPY et les distributions.

### 01 — Inventaire, couverture et période

- [ ] **D01** Vérifier les 22 archives internes et les 168 fichiers mensuels, noms, tailles, empreintes, années et présence de toutes les chaînes. Réconcilier chaque ligne brute et chaque côté.
- [ ] **D02** Comparer le calendrier Cboe avec les enregistrements par date. Vérifier les 3 522 séances attendues, 3 487 observées, 35 manquantes et 12 hors séance. Enregistrer toute divergence avec l’inventaire initial.
- [ ] **D03** Reconstituer le bilan par mois, année et période, y compris les séances sans aucun contrat utilisable. Vérifier les 249 dates OptionsDX en 2023 et isoler le 3 janvier manquant.
- [ ] **D04** Préserver les données de test de prix et les labels réservés jusqu’au verrou de sélection. Le catalogue d’archives et le contrôle des dates ne constituent pas une sélection empirique du modèle.

### 02 — Nettoyage et conventions financières

- [ ] **D05** Extraire calls et puts, standardiser date, échéance, spot, strike, côté, bid, ask, volume, identifiant et unités. Gérer les valeurs invalides, dates hors séance, doubles cotations, spreads croisés et bids nuls. Vérifier que entrées = retenues + rejets.
- [ ] **D06** Calculer midpoint, spread relatif, jours à échéance, maturité et moneyness ; contrôles manuels de cas acceptés et rejetés. Ne jamais imputer une cotation absente.
- [ ] **D07** Appliquer les fenêtres de liquidité, maturité et strike validées ; mesurer couverture et effets des exclusions sans plafond de nombre de contrats par strate.
- [ ] **D08** Ajuster la courbe GSW en taux décimaux continus selon T ; rapprocher les maturités publiées, tracer la date antérieure utilisée et ses limites de disponibilité. Aligner VIX et SKEW par date strictement antérieure.

### 03 — Séparation, forward et absence de fuite

- [ ] **D09** Séparer toutes les paires call/put de façon déterministe avant estimation du carry. Contrôler qu’aucune paire ni aucun doublon économique ne traverse fit et score.
- [ ] **D10** Estimer le forward par parité sur les paires fit compatibles et synchronisées ; contrôler l’intervalle bid–ask, la dispersion et les expirations sans estimation. Tracer l’effet du rendement implicite et des exceptions.
- [ ] **D11** Enregistrer les trois périodes complètes et les dates déjà consultées. Prouver que les règles, transformations et normalisations n’utilisent pas le nouveau score réservé.
- [ ] **D12** Produire les univers de fit, de score compatible, de score intégral et de données non valorisables. Contrôler les dénominateurs communs et la couverture des deux côtés par date, échéance et moneyness.

### 04 — Contrôles des contrats SPX et SPXW

- [ ] **D13** Contrôler les 127 séances annoncées de juillet à décembre 2022 et les racines SPX et SPXW. Séparer règlement AM et PM, conventions de clôture et heure d’expiration.
- [ ] **D14** Apparier les deux fournisseurs et quantifier correspondances, conflits, écarts de prix, entrées non appariées, côtés ambigus et dates divergentes. Ne jamais ajouter deux fois la même option.
- [ ] **D15** Construire l’analyse de sensibilité des contrats ambigus : échéances, temps restant, carry, IV et impact sur la calibration. Justifier la limite d’extrapolation aux autres années.

### 05 — Black–Scholes et volatilité implicite

- [ ] **B01** Valider prix et delta des calls et puts, bornes, parité, maturité nulle, taux négatifs, variance constante, cas limites et tests analytiques.
- [ ] **B02** Inverser toutes les cotations admissibles après validation de la convention d’échéance. Vérifier le repricing et conserver les statuts des échecs d’inversion.
- [ ] **B03** Générer les sourires, surfaces de volatilité implicite et écarts par maturité/régime. Distinguer l’IV propriétaire du calcul reconstruit.

### 06 — Heston classique et optimisé

- [ ] **B04** Écrire la dynamique risque-neutre, les cinq paramètres, la condition de Feller, la fonction caractéristique, la convention de drift, le changement de numéraire et le contrôle Black–Scholes.
- [ ] **B05** Valider l’intégration scalaire indépendante par contrat avec quadrature adaptative et sa dérivée. Garder les avertissements, le test de queue et la mesure séparée du coût compilé et du coût Python.
- [ ] **B06** Vérifier l’optimisation vectorisée et par échéance. Qualifier la précision en prix et delta sur le domaine complet, avec contrôle de queue aux unités du contrat, coûts de préparation et repli tracés.
- [ ] **B07** Vérifier la convergence de quadrature, la parité, les bornes, les cas critiques, le delta par dérivée et par plusieurs bumps. Retenir les 352 cas numériques comme régressions et ajouter des contrôles indépendants.
- [ ] **B08** Documenter la précision et les écarts entre solveurs sur la population synthétique et de couverture complète. Conserver les queues, le détail des replis et les échecs explicites.

### 07 — PDE de Heston par différences finies

- [ ] **B09** Établir la PDE en deux dimensions, le temps restant, la condition terminale, les frontières en spot et variance et le terme croisé. Déclarer le schéma, le maillage et la méthode de résolution.
- [ ] **B10** Implémenter un solveur PDE distinct de l’intégrale de Fourier. Extraire prix et delta de la grille. Contrôler les cas analytiques et les frontières.
- [ ] **B11** Raffiner indépendamment les deux dimensions, le pas temporel et le domaine tronqué ; publier erreur, ordre empirique, coût et stabilité pour les cas réguliers et extrêmes. Comparer avec les deux Heston et le MLP sur des coordonnées communes.

### 08 — Monte-Carlo indépendant à réduction de variance

- [ ] **B12** Déclarer le schéma de discrétisation Heston sous Q, variance non négative, chocs corrélés, graines et règles de couplage. Contrôler moments analytiques, corrélation et martingale actualisée.
- [ ] **B13** Calculer prix et delta par MC indépendant avec et sans antithétiques et variable de contrôle à espérance connue. Estimer les coefficients sur pilote séparé ; utiliser la bonne unité statistique.
- [ ] **B14** Mesurer l’effet du pas et du nombre de scénarios, les intervalles de prix et de delta, le facteur de réduction de variance et le temps. Confronter aux deux solveurs Heston, à la PDE et au MLP.

### 09 — Calibration développement et validation

- [ ] **C01** Exposer les cinq paramètres et leurs bornes, les trois vecteurs initiaux, la pondération des spreads, la normalisation et le budget réel. Les contrats, poids et critères d’arrêt sont communs.
- [ ] **C02** Calibrer séparément toutes les séances de 2010 à 2022 avec les deux moteurs Heston. N05 complète exactement le même registre avec le MLP avant G1.
- [ ] **C03** Archiver tous les départs et les évaluations réellement effectuées. Distinguer convergence, budget épuisé, non-identification, paramètres aux bornes, erreurs numériques et échantillon insuffisant.
- [ ] **C04** Ajouter les sensibilités de pondération, initialisation, filtrage, maturité, OTM, bornes de ξ et règlement. Comparer à paramètres identiques puis après calibration indépendante, sans choisir sur le score.
- [ ] **C05** Vérifier les observations de score à travers toute la période et les dates de transfert temporel. Restituer erreurs par côté, échéance, moneyness, régime et séance.

### 10 — Génération synthétique

- [ ] **S01** Définir les domaines de paramètres, les bornes économiques, les graines et la distribution des surfaces sur le développement. Vérifier la couverture de la validation et signaler les extrapolations.
- [ ] **S02** Fixer les groupes d’apprentissage, de validation, de test et de stress ; tenir les deux côtés d’une paire ensemble et empêcher les entrées identiques entre groupes. Garder les anciens groupes à part du nouveau test indépendant.
- [ ] **S03** Générer au moins le dispositif complet, 4 000 surfaces ordinaires × 32 côtés et 2 048 côtés extrêmes. Vérifier les véritables prix et deltas de chaque côté, les bornes et la parité. Les états simulés pour la couverture ont des graines distinctes.
- [ ] **S04** Archiver les contrôles d’intégrité et les manifestes. Réserver les prédictions de test et de stress. Auditer toutes les dates de marché hors domaine.

### 11 — Apprentissage du MLP et gradients

- [ ] **N01** Établir les entrées et les cibles, la normalisation fit sur train uniquement, la baseline linéaire et le comparateur analytique.
- [ ] **N02** Réentraîner le MLP direct et le MLP résiduel, grille complète largeur/profondeur/taux, activation alternative, répétitions de graines et courbes 25/50/100 % de groupes. Prévoir au moins les 19 essais prévus ; aucun choix rétrospectif de graine.
- [ ] **N03** Montrer rétropropagation, loss, optimisation Adam, taille des lots, patience, époque retenue, courbes train/validation, nombre de paramètres, temps et traces de reprise. Restaurer les poids et vérifier les prédictions en processus neuf.
- [ ] **N04** Différencier le prix en incluant prétraitement, moneyness et ancre ; confronter l’autodifférentiation aux bumps. Contrôler call/put, bornes de prix et delta, monotonicité, convexité et violations brutes.
- [ ] **N05** Réaliser les calibrations neuronales développement/validation sur les mêmes contrats et contraintes. Justifier la sélection sur validation ; conserver les candidats perdants et le diagnostic des extrêmes.

### 12–13 — Processus gaussien et apprentissage actif

- [ ] **GPR01** Modéliser prix et delta par GP ; spécifier les variables, la moyenne, le noyau, le bruit, le traitement des dérivées et la stabilisation des matrices. Documenter le coût exact et le choix éventuel d’approximation à soumettre à validation.
- [ ] **GPR02** Rapprocher l’exemple Heston du cours puis évaluer sur groupes indépendants à paramètres variables. Mesurer MAE, RMSE, incertitude, couverture des intervalles et temps, sur les mêmes observations.
- [ ] **GPR03** Appliquer le GP à la fonction de perte de calibration. Fixer points initiaux, budget, acquisition et règles d’arrêt. Comparer à une recherche aléatoire et à l’optimiseur classique à même nombre d’appels coûteux.
- [ ] **GPR04** Vérifier la mesure de l’incertitude GP sur points réservés, le meilleur objectif selon le budget et l’écart de score réellement obtenu. Archiver tous les appels, même ceux infructueux.

### 14–15 — Gel, test synthétique et test de marché complet

- [ ] **T01 — G1** Vérifier les empreintes des fichiers, dates, groupes et modèles, le journal des accès antérieurs, les graines, les coûts et les seuils. Sceller une version exacte du code et de la configuration avant le nouveau test confirmatoire. Interdire tout choix de modèle sur le test.
- [ ] **T02** Évaluer les deux Heston et le MLP sur les mêmes entrées test/stress. Ajouter la référence GP, la baseline régressive, la référence analytique et les validations indépendantes prévues. Prix et deltas, RMSE, MAE, quantiles, maxima, violations, intervalles par groupe et erreurs dans les queues.
- [ ] **T03** Refaire les benchmarks isolés, mêlant contrats hétérogènes et surfaces réutilisables, prix seuls puis prix et delta, mises en place et entraînement séparés. Mesurer également le temps de calibration réel de chacun des trois sur toutes les séances.
- [ ] **T04** Rejouer les 12 mois de 2023, registre complet des séances Cboe, 249 séances réellement observées à vérifier. Afficher la séance absente, les couvertures et les échecs. Ne pas confondre contrats du jour tenus à l’écart et performance sur dates ultérieures.
- [ ] **T05** Publier les deux lectures du marché définies dans le protocole : fit/score du jour puis transfert des paramètres de la séance précédente. Contrôler les données disponibles à chaque date et les séances manquantes.
- [ ] **T06** Comparer 2023 complet, janvier déjà vu et février–décembre. Établir MAE par séance et par contrat, RMSE, écarts de spread, part dans la fourchette, incertitude appariée sans franchir de trou calendaire. Synthèse des séances non identifiées et sous-populations de score intégrales.

### 16 — Couverture et P&L

- [ ] **H01** Déclarer les portefeuilles, le multiplicateur, la fréquence, la mesure, les conditions de taux/portage, le prix initial et les coûts. Définir précisément l’exposition et les limites des données non exécutables.
- [ ] **H02** Générer des chemins indépendants de l’entraînement sur les graines annoncées. Conserver la population de 30 000 chemins au minimum, la variance brute, les états hors domaine et le cas de variance négative. Tester convergence et cohérence du processus.
- [ ] **H03** Calculer les trois sources de delta sur les mêmes décisions, sans réutiliser les deltas d’une méthode sous un autre nom. Tenir un livre de cash autofinancé, y compris dividendes, frais initiaux, intermédiaires et liquidation finale.
- [ ] **H04** Comparer stratégies quotidiennes et tous les cinq jours, avec et sans frais, P&L brut/net, dispersion, turnover, quantiles et queues. Comparer le call ATM et le portefeuille annoncé, même prime pour isoler le delta puis sensibilité à la prime.

### 17 — Monte-Carlo imbriqué, risque de portefeuille et apprentissage actif

- [ ] **R01** Fixer avant test les positions, l’horizon de risque strictement avant expiration, la convention de scénario externe et le protocole conditionnel interne. Distinguer simulation de P&L à échéance et MC imbriqué.
- [ ] **R02** Fournir un calcul de référence à deux niveaux : scénarios externes puis chemins internes conditionnels par état. Mesurer convergence interne et externe, biais de queue, bruit de valorisation et réduction de variance. Vérifier par revalorisation numérique directe.
- [ ] **R03** Mesurer VaR et Expected Shortfall à 95 %, 97,5 % et 99 %, montants en USD, nombre exact d’observations dans la queue, règles des ex æquo, incertitude entre graines et P&L apparié.
- [ ] **R04** Évaluer la sélection active des scénarios GP contre tirage aléatoire et référence intégrale. Conserver les probabilités d’inclusion ou une correction de biais indépendante ; réserver une évaluation complètement revalorisée. Présenter appels réels et coût de l’incertitude.

### 18a–18b — Deep hedging

- [ ] **H05** Définir les observations séquentielles du LSTM, les positions précédentes, le traitement de la mémoire, l’objectif net de coûts et la séparation des chemins train/validation/test. Interdire toute variable future.
- [ ] **H06** Entraîner et évaluer la politique LSTM à plusieurs graines, avec courbes et comparaison hors apprentissage aux trois deltas, à une couverture statique et à l’absence de couverture.
- [ ] **H07** Définir l’environnement de RL, la dynamique des actions, les limites de position, la fonction de récompense nette et la méthode de gradient de politique. Vérifier le bilan comptable épisode par épisode sur les cas de contrôle.
- [ ] **H08** Entraîner l’agent RL et comparer exactement les mêmes trajectoires, contrats, échéances, fréquences et coûts que les autres politiques. Mesurer sensibilité aux coûts inattendus, stabilité et incertitude des différences d’ES.

### 19–20 — Trois extensions de robustesse incluses

- [ ] **E01** SPY 2008–12 décembre 2025. Vérifier style américain, échéances, quotes, prix, splits, dividendes et calendrier. Distinguer contrats standard et ajustés ; dates d’extension séparées du test SPX.
- [ ] **E02** Construire une référence américaine avec dividendes, tester convergence, valeur de continuation et exercice théorique. Justifier les étiquettes et signaler qu’il ne s’agit pas de décisions de clients observées.
- [ ] **E03** Comparer arbres boostés et GP de classification, probabilités calibrées, coûts des deux types d’erreur, déséquilibre des classes et impact sur le prix.
- [ ] **E04** Panier de dix actifs. Fixer les dix dimensions, la loi jointe, les corrélations, les pondérations et les graines. Estimer les sensibilités et les sous-espaces actifs sur train, avec incertitude sur le spectre.
- [ ] **E05** Comparer le panier complet, les directions actives et une projection témoin sur des scénarios hors apprentissage, mêmes budgets. Mesurer stabilité, coût et sensibilité de la conclusion aux poids.
- [ ] **E06** Ajuster un GMM à des variables de volatilité disponibles avant la date d’observation. Choisir la complexité sur développement/validation, geler les étiquettes et vérifier la stabilité entre graines.
- [ ] **E07** Comparer erreurs de prix, couverture et risque entre régimes calmes et tendus, en indiquant effectifs et incertitudes. Interdire la reclassification rétrospective opportuniste.

### 21 — Attribution de Shapley

- [ ] **Y01** Définir les quatre modules, la référence, les substitutions, la fonction de perte et les flux communs. Vérifier qu’un seul changement de module ne force pas le remplacement d’un autre.
- [ ] **Y02** Établir les 16 configurations pour quatre interrupteurs binaires sur les mêmes scénarios. Déclarer explicitement l’implémentation numérique retenue comme référence et répéter avec l’autre en sensibilité.
- [ ] **Y03** Calculer les quatre contributions exactes sur les 24 permutations ; réconcilier la somme avec l’écart global, conserver signes, interactions, intervalles et stabilité du classement.
- [ ] **Y04** Si l’indépendance échoue, bloquer l’attribution et présenter la cause à l’auteur. Ne pas supprimer le module, ne pas produire 16 lignes fictives.

### ANN01 — PINN en annexe

- [ ] **A11** Écrire le résidu de l’équation de Heston en temps restant, le terminal, les frontières et la distribution des points de collocation. Vérifier les dérivées sur un cas contrôlé.
- [ ] **A12** Entraîner le PINN avec toutes les composantes de perte conservées. Choisir les pondérations sur validation exclusivement et contrôler la stabilité par graine.
- [ ] **A13** Comparer prix, deltas, erreur de PDE, violations, temps, capacité et coût au MLP supervisé sur le même test. Présenter en annexe, y compris en cas de résultat défavorable.

### 22–23 — Audit des biais et production des résultats

- [ ] **Q01** Vérifier les fuites date/contrat, le contrôle des paires, l’absence d’information de test dans le carry et le scaler, la concordance des groupes et des chemins, les dates hors calendrier et les doublons.
- [ ] **Q02** Auditer la sensibilité des résultats aux dates déjà vues, aux valeurs extrêmes, aux réglages numériques, au règlement, au coût de transaction, au choix des poids et au traitement des non-convergences.
- [ ] **Q03** Vérifier l’équité des mesures : population identique, même budget effectif, dénominateurs complets, coûts de paramétrage et de prédiction séparés, chronométrage isolé et ordre alterné.
- [ ] **Q04** Réconcilier tous les prix et deltas numériques aux seuils fixés, et leur transmission aux résultats de couverture. Vérifier le respect des contraintes économiques de chaque réseau, sans effacer ses erreurs.
- [ ] **Q05** Quantifier l’incertitude appariée, les effets de dépendance, les tests multiples, les cas où la significativité disparaît et la différence entre simulation, fit de marché et prévision.
- [ ] **Q06 — G2** Réconcilier les sorties de chaque méthode et chaque effectif. Chaque chiffre destiné au texte et chaque illustration doit être traçable à sa population et à son code. Vérifier les unités et la concordance des résultats négatifs.
- [ ] **Q07** Créer par code toutes les figures et tables, CSV pleine précision, versions LaTeX et PDF/PNG. Contrôler chaque source, axe, légende, format et largeur. Relier les numéros de figures aux expériences et au rapport.

### 24–26 — Livraison officielle et contrôle final

- [ ] **F01** Conserver la preuve d’approbation et du périmètre réel, et documenter les décisions postérieures sans modifier rétroactivement la proposition. Travail individuel. Exigences ADA §§1–3.
- [ ] **F02** Rapport anglais au format SIAM, environ dix pages et huit au minimum hors références. Contrôler la lisibilité du document compilé et les annexes. §§4.2–4.6.
- [ ] **F03** Respecter l’ordre obligatoire : Abstract ; Introduction ; The research question and the relevant literature ; The methodology applied ; The data set: its source, and how it was cleaned ; The implementation ; Results ; Conclusion ; Appendix: declaration of tools used. Garder le PINN dans l’annexe scientifique additionnelle et la déclaration des outils identifiable.
- [ ] **F04** Citer les articles, les données, les supports du cours réutilisés, le code externe et ses licences. Déclarer chaque IA, y compris ChatGPT et Codex, et son usage réel. Vérifier que l’auteur peut expliquer les équations, le code et les limites. §§5–6.
- [ ] **F05** Notebooks par étape, modules partagés, fichier de dépendances, exécution indépendante en noyau neuf et dans l’ordre intégral. Conserver les copies exécutées privées accessibles. Chaque figure et tableau scientifique doit provenir du dépôt. §§4.7–4.12.
- [ ] **F06** README avec acquisition et droits d’usage, chemins, versions, matériel, temps complet et redémarrage. Code et procédure d’obtention des données privées, empreintes et licence ; confirmer le droit de publier chaque fichier. §§4.15, 4.21–4.26.
- [ ] **F07** Vérifier la reproduction depuis un clone public vide en environnement neuf, avec les seules sources nécessaires. Tester dans l’environnement Nuvolos disponible. En cas de limite réelle du workspace, documenter calcul, environnement et sorties selon §4.25 ; aucun raccourci non signalé.
- [ ] **F08** Vérifier l’identité GitHub avec nom universitaire complet, l’accès public déconnecté, le poids et les secrets du dépôt. Aucun jeu propriétaire, archive privée, cache, environnement ni checkpoint de travail dans Git. §§4.12–4.16.
- [ ] **F09** Préparer et enregistrer une présentation d’environ 15 minutes, interprétation des résultats, limites et contribution personnelle. Tester l’accès au fichier ou au lien sans connexion, y compris le son et la lisibilité. §4.2.
- [ ] **F10 — G3** Vérifier le PDF, les sources, les données ou leurs instructions et le lien vidéo sur le **commit exact** du dépôt public. Archiver le SHA intégral de 40 caractères. Ne pas réécrire l’historique avant la note.
- [ ] **F11** Préparer un seul courriel de notification à Anna Smirnova, objet « ADA 2026 submission — Maley Nvar », URL du dépôt et SHA complet. Vérifier identité et destinataire, laisser à l’auteur la décision de consentement éventuel à la publication. Aucun envoi automatique. §§4.17–4.20, 8–9.
- [ ] **F12** Envoyer après autorisation de l’auteur avant le **dimanche 27 décembre 2026 à 23 h 59, heure de Zurich** ; vérifier la preuve d’envoi et maintenir le dépôt accessible jusqu’à la fin de la notation.

## Clôture de la revue de périmètre

| Point de contrôle | Passage autorisé si | État actuel |
|---|---|---|
| G0 — cadrage | Auteur d’accord, consignes et périmètre pédagogique rapprochés, coût et faisabilité discutés, aucune coupe cachée | **Bloqué en attente de validation** |
| G1 — ouverture du test | Sources, modèles, budget, graines, populations, pertes, priorités et limitations d’accès antérieur verrouillés et horodatés | Ouvert |
| G2 — rédaction des résultats | Toutes les méthodes convenues documentées, preuves et incertitudes réconciliées ; tout écart explicitement décidé | Ouvert |
| G3 — remise | Rendu conforme, papier et vidéo vérifiés, droits et identité contrôlés, version publique reproductible et SHA exact | Ouvert |

Norme de preuve : une case future ne passe à « validée » qu’avec une référence à un fichier existant, un contrôle reproductible et le statut d’exécution correspondant. Les premières sorties partielles de la V2 ne remplissent aucune case scientifique.
