# Protocole scientifique proposé | En attente d’accord

Objectif : permettre de réfuter les conclusions, distinguer les erreurs de calcul, d’approximation et de modèle, puis mesurer leur effet financier. Les réglages ci-dessous sont des propositions traçables. Ils devront être approuvés et enregistrés **avant** la nouvelle évaluation. Un seuil repris de l’étude antérieure est déjà connu et doit être présenté comme tel.

## 1. Question, hypothèses et critères de décision

**Question.** Sur les options européennes SPX, quand le remplacement d’une valorisation Heston par un réseau supervisé accélère-t-il les calculs, et quelles erreurs se transmettent au prix, au delta, à la calibration, au P&L de couverture et à l’Expected Shortfall ?

| Hypothèse à tester | Mesure et population | Interprétation autorisée |
|---|---|---|
| H1. Le MLP satisfait les cibles d’approximation convenues. | MAE prix < 1 point d’indice à S = 2 500 et MAE delta < 0,01, test synthétique hors groupes d’entraînement. Vérification secondaire par domaine et stress. | Les deux critères doivent être examinés. Publier max, quantiles et violations même avec une moyenne faible. |
| H2. Le coût dépend du contexte d’évaluation. | Médiane du coût de 1 024 contrats hétérogènes ; contre-épreuve sur une même surface, calibration de toutes les dates et calcul du delta. | Les trois méthodes ont chacune leurs temps. Ne pas extrapoler d’un lot à une autre tâche. |
| H3. Un faible écart de prix numérique préserve la qualité du fit de marché. | Différence appariée d’erreur absolue moyenne par séance sur les contrats de score en 2023, simultanément aux résultats à paramètres communs. | Une amélioration face aux cours observés ne prouve pas une meilleure approximation de la formule. |
| H4. Le choix du delta modifie le risque du portefeuille. | Différence d’ES 95 % pour la couverture quotidienne avec 1 pb, puis autres niveaux, coûts et fréquences. Comparer aussi distribution complète et P&L moyen. | Estimation bilatérale avec intervalle. Une conclusion d’équivalence économique exige une marge d’équivalence justifiée et gelée au préalable. |
| H5. Les gains par module peuvent interagir. | Décomposition exacte du changement de la métrique définie en 21 ; comparaison des effets marginaux et du coût. | Aucun ordre des quatre contributions supposé d’avance. |

L’étude à deux références Heston et un MLP est centrale. Les GP, politiques et autres extensions répondent à des questions complémentaires. Les critères H1–H4, les contrastes, les marges, les niveaux et la hiérarchie statistique sont à verrouiller avant la nouvelle évaluation. Le choix doit reposer sur le développement et la validation. Un résultat vu antérieurement est identifié comme tel.

## 2. Population et convention temporelle

| Rôle | Période de marché | Utilisation autorisée |
|---|---|---|
| Développement | Tous les mois de 2010 à 2019, inclus | Nettoyage, choix de la convention économique, domaine de simulation, estimation historique et diagnostics initiaux |
| Validation | Tous les mois de 2020 à 2022, inclus | Hyperparamètres, méthodes, convergence, sensibilités et choix des modèles selon les règles documentées |
| Test de calendrier complet | De janvier à décembre 2023 | Rapporter toutes les séances disponibles et les exclusions, sans choisir après lecture les dates favorables |
| Sous-période connue | Janvier 2023 | 19 séances déjà consultées ; sous-résultat explicitement rétrospectif |
| Évaluation de confirmation proposée | Février–décembre 2023 | Vérifier la provenance et les accès antérieurs avant de qualifier ces 230 séances de réservées. Aucune révision des choix à partir de leurs résultats |
| Référence de règlement | Juillet–décembre 2022 | Contrôle AM/PM indépendant, pas de double comptage de quotes |
| Extension américaine | 2008–12 décembre 2025 inclus | SPY, exercice anticipé seulement ; tests 2024–2025 isolés de l’expérience principale SPX |

Le calendrier Cboe fixe le dénominateur. Le catalogue annonce 3 522 séances attendues, 3 487 retrouvées et 35 absences. La chaîne de production devra le démontrer par date et résoudre chaque désaccord. Les 12 dates hors marché sont auditées séparément. Le 3 janvier 2023 reste au registre. Aucun cours, delta ou contrat manquant n’est fabriqué.

**Discipline de test.** Janvier 2023 a déjà été consulté. Le journal recense les données déjà touchées, y compris les contrôles préalables au présent cadrage. Le nouveau test synthétique et les nouvelles trajectoires de confirmation utiliseront des graines indépendantes consignées avant exécution. Les anciens groupes et trajectoires servent de reproduction séparée. Ne pas calculer de résultat sur le nouveau test avant le verrou G1. Ne pas réutiliser les stress tests pour choisir un réseau.

**Échantillon exhaustif.** Aucune sélection de mois représentatifs. Chaque ligne brute a une destination. Aucune limitation automatique du nombre de contrats par tranche pour les expériences principales. Les dates trop pauvres pour un ajustement à cinq paramètres sont conservées avec leur statut ; une estimation de sensibilité à couverture faible ne devient pas silencieusement admissible. Déclarations séparées des effectifs observés, éligibles, retenus, calculables, convergés et appariés. Indiquer le nombre d’échecs par méthode, y compris les journées où aucun modèle n’aboutit.

## 3. Préparation des données et identification

1. **Nettoyage.** Clé économique par date, sous-jacent, échéance, strike, règlement, côté. Calls et puts d’une même paire reçoivent le même rôle. Vérifier doublons, horodatage, cohérence du spot, calendrier, validité du bid et de l’ask et valeur du spread. Documenter la non-identification de la racine SPX/SPXW dans OptionsDX.
2. **Filtres proposés.** Bid positif, ask ≥ bid, prix milieu défini, maturité 7 à 365 jours, K/S entre 0,70 et 1,30, spread relatif ≤ 30 %. Enregistrer les autres lignes et répéter les diagnostics sur l’univers élargi. Aucun filtre fondé sur le résultat d’un modèle.
3. **Conventions.** ACT/365, prix en points SPX, taux annuels décimaux continus, multiplicateur 100 pour le P&L contractuel. Reconstituer la courbe zéro par maturité et vérifier les unités. La date de la courbe GSW doit précéder l’observation ; les révisions historiques empêchent de garantir une disponibilité en temps réel. VIX/SKEW antérieurs, sans information future.
4. **Carry.** Affectation déterministe des paires 70 % estimation et 30 % évaluation. Parité call–put sur paires synchronisées du groupe d’estimation seulement, au minimum trois et au maximum cinq proches de la monnaie par échéance, selon la règle à valider. Ces cinq paires servent à estimer le forward, pas à plafonner les contrats calibrés. Contrôler les cas sans carry et les taux atypiques.
5. **Règlement.** Rapprocher SPX/SPXW par jour, date d’expiration, strike et côté ; vérifier séries AM/PM, conventions de dernière négociation, ambiguïtés et incohérences de timestamps. Produire des résultats avec et sans groupes ambigus. Ne pas attribuer un règlement certain aux autres années à partir d’un semestre.
6. **Séparation.** Le prix du contrat évalué ne peut participer ni à l’estimation du carry, ni au fit, ni au choix du meilleur départ. Une date peut fournir des données de marché contemporaines pour la comparaison de surface. Les tests portant sur un délai futur explicitent toutes les informations autorisées à la date d’origine.

## 4. Comparaison des méthodes et références indépendantes

Le vecteur Heston est (v₀, κ, θ, ξ, ρ). Sous Q, le drift du spot vaut r−q, la variance revient vers θ à vitesse κ, sa diffusion est ξ√v et les deux chocs ont corrélation ρ. Le delta est la dérivée au spot à strike et paramètres fixés. Le protocole devra préciser la convention pour les dividendes, le schéma de variance et l’origine de chaque valeur numérique.

| Implémentation | Fonction | Expérience indispensable |
|---|---|---|
| Heston classique | Intégration adaptative indépendante de chaque contrat, domaine infini, tolérances et erreurs QUADPACK conservées | Véritable recalibration quotidienne, prix et delta, temps isolé ; distinguer le callback compilé de sa version Python |
| Heston optimisé | Même modèle, quadrature vectorisée, réutilisation des noyaux et prolongement contrôlé des queues, repli explicite | Résultats à paramètres identiques, calibration indépendante, chronométrage de la préparation et de la réutilisation |
| MLP | Régression sur prix Heston, modèle direct et résiduel en concurrence sur validation ; dérivation par chaîne complète | Sélection validée une seule fois, prédictions brutes, dérivées contrôlées et coût de formation |
| PDE de Heston | Solveur indépendant par différences finies en log-spot et variance | Dérivée croisée, frontière en variance nulle, condition terminale, grille et pas affinés, prix et delta |
| Monte-Carlo | Simulation indépendante sous Q, trajectoires antithétiques et variable de contrôle d’espérance connue | Coefficient appris sur pilote indépendant, convergence en pas et en nombre de chemins, erreur-type au niveau des paires, delta avec nombres communs |
| Black–Scholes | Bornes, parité, inversion de volatilité et cas limite | Sourire observé et prix/delta analytiques pour variance déterministe |

**Validation numérique.** Réutiliser les 352 cas de contrôle de rapprochement, les cas à faible variance, corrélation extrême, terme très court, grande moneyness et les régressions des intégrales proches du forward. Proposer une erreur entre solveurs de 10⁻⁴ point et 10⁻⁶ en delta pour les méthodes de Fourier. Contrôler sur toute la population synthétique et tous les états de couverture. Pour la PDE et le MC, définir des critères distincts fondés sur la convergence de grille et les intervalles de simulation. Les différences finies du delta ne remplacent pas la résolution complète de la PDE. Les écarts hors tolérance sont tracés et soumis à une règle de raffinement prédéfinie, avec coût mesuré.

**Calibration.** Toutes les séances observées, trois méthodes indépendantes, cinq paramètres, trois initialisations communes, 100 appels de modèle par départ au maximum y compris sondes du Jacobien. Moindres carrés pondérés par l’inverse du carré du spread avec plancher de 0,5 point, mêmes bornes et tolérances. Séparer les prix calculés aux mêmes paramètres et les prix après optimisation propre à chaque méthode. Mesurer convergence, identification faible, dispersion des solutions, contacts aux bornes, performance dans et hors fourchette. Sensibilités : poids uniformes, OTM, seuil de spread, plage de ξ, conventions de règlement et maturité. Ne pas confondre épuisement du budget et convergence.

**Deux lectures du marché.** (i) Estimation du jour sur les contrats fit et évaluation sur les contrats score du même jour. (ii) Estimation datée de la séance précédente et revalorisation sur la séance suivante, sans calibration Heston/MLP sur cette dernière ; préciser si spot, taux et carry sont contemporains. Distinguer un transfert de paramètres d’une véritable prévision à J+1. Aucun paramètre transporté au travers d’une date manquante sans trace de l’écart. Inclure les contrats incompatibles et motifs de non-pricing dans une seconde population d’audit.

## 5. Apprentissage et coût

- Couverture stratifiée des paramètres et de la moneyness, surfaces disjointes et paires call/put indivisibles. La taille de 130 048 côtés reste un plancher de conception, avec contrôle d’adéquation à la plage de 2010–2022 et groupes de confirmation neufs. Les entrées incluent log(K/S), T, r, q, les cinq paramètres et le côté. Vérifier l’homogénéité au changement d’échelle et la couverture hors domaine.
- Entraîner une référence linéaire, un MLP direct et un MLP ancré sur Black–Scholes avec résidu. Maintenir la grille initiale, les graines répétées, les courbes de taille, la normalisation sur train uniquement, l’arrêt sur validation et la sélection sur validation. Le delta inclut l’effet du spot sur le prix normalisé et sur l’ancre. Rapporter erreurs signées, MAE, RMSE, quantiles, maxima, violations économiques brutes et résultats en stress.
- GP de régression avec moyenne, noyau, bruit, standardisation et dérivée documentés ; comparer intervalles prédictifs à la fréquence de couverture empirique. Reproduire le contrôle pédagogique en surface et étendre l’évaluation aux groupes variables. Expliciter les coûts mémoire. Toute approximation du GP ou réduction du domaine appelle une décision écrite avant lancement.
- Optimisation active de la calibration : même boîte et même population fit, même nombre réel d’appels coûteux, acquisition par amélioration espérée ou borne de confiance choisie à l’avance. Comparer aussi aux points non adaptatifs. Risque : acquisition ciblant la perte et l’incertitude de part et d’autre du quantile ; comparer au hasard avec mêmes graines, budget et protocole de correction de sélection.
- Chronométrer les trois méthodes en float64 sur les mêmes entrées de tailles 1, 64, 1 024 et 4 096. Cinq passages de chauffe, vingt répétitions à ordre alterné ou tournant ; surface commune avec et sans préparation, requêtes hétérogènes, delta et calibration complète. Temps CPU et muraux, mémoire, erreurs et coût d’entraînement séparés. Éviter toute charge concurrente parasite lors du benchmark isolé. Distinguer un temps de reprise et le premier calcul complet.

## 6. Couverture, risque imbriqué et attribution

**Couverture primaire.** Minimum proposé : trois graines indépendantes de 10 000 trajectoires chacune, horizon 30 jours, rééquilibrage 1 et 5 jours, frais 0 et 1 pb, call ATM européen vendu et multiplicateur 100. Évaluer aussi un portefeuille multi-strikes et multi-maturités à poids gelés. Exposer la variance négative brute et sa troncature de calcul. Sensibilité au pas de simulation et au nombre de trajectoires. Conserver le même prix initial de référence pour isoler la source de delta, avec courbes et coûts communs. Ajouter une seconde expérience d’écart de prime. Tracer intérêts, dividendes, changements de position, liquidation et règlement final. Aucun chevauchement entre trajectoires d’apprentissage des politiques et scénarios de test.

**Politiques.** Le LSTM apprend des positions à partir de l’historique disponible. L’agent RL apprend par gradient de politique sur un objectif annoncé, avec coûts et revenu terminal. Comparer à la position statique, à l’absence de couverture et aux trois deltas sur les mêmes états. Retenir plusieurs graines, un benchmark économique, des tests de sensibilité au turnover et des coûts hors apprentissage. Présenter le résultat simulé sous la mesure choisie, sans l’assimiler à une performance historique.

**MC imbriqué.** Fixer le portefeuille, les paramètres de scénario, le risque étudié, l’horizon h strictement inférieur aux échéances et la règle de transaction. Chaque état externe simulé à h possède une valorisation conditionnelle par chemins internes indépendants de l’échantillon externe. Utiliser les mêmes chocs internes entre méthodes quand le couplage est valide. Mesurer le bruit de valorisation interne et le biais sur les quantiles par convergence conjointe des nombres de chemins. Comparer les prix complets aux deux Heston, au MLP et à l’accélération GP active à états identiques. Ne pas présenter la revalorisation analytique seule comme un MC imbriqué.

**Risque.** Perte = −P&L net par contrat, en USD. VaR par quantile empirique et ES par moyenne des pires pertes, règle explicite pour les ex æquo et effectifs de queue. Niveaux 95 %, 97,5 % et 99 %. Rapporter variation entre graines, distribution du P&L net/brut, turnover et frais ; bootstrap apparié par chemin et incertitude interne. Estimations conditionnelles au modèle de scénario, sans assimilation automatique à la mesure historique.

**Shapley.** Définir une seule grandeur terminale comparable pour tous les systèmes, par exemple ES 97,5 % d’une perte nette à h. P : estimation du prix initial ; C : moteur de calibration des paramètres ; H : source des positions de couverture ; R : revalorisation résiduelle des scénarios pour le risque. Scénarios externes communs et indépendants des substitutions, mêmes contrats, primes et flux explicités, même fonction de risque. Préciser comment chaque interrupteur agit et traiter le cas du prix initial exogène qui annulerait P. Comparer les 16 coalitions à la même référence, calcul exact sur les 24 ordres des quatre modules, vérifier l’égalité entre la somme des attributions et l’écart total. Répéter par bootstrap apparié. Isoler la sensibilité au choix du solveur Heston. Aucun facteur n’est attribué à un module qui n'a pas été réellement remplacé.

## 7. Extensions conservées et biais propres

- SPY : séparer exercice américain et contrats européens. Étiquettes d’exercice modélisées par un solveur américain avec flux de dividendes et contrôle de convergence. Ne pas présenter un exercice théorique ou une cotation comme une décision réellement observée. Comparer arbres boostés et classifieur GP avec probabilités, coûts des erreurs et diagnostics de déséquilibre.
- Panier : dix actifs, structure de corrélation positive semi-définie, pondérations, mesure, gradients et erreur de référence. Estimer les sous-espaces actifs sur train, contrôler par bootstrap, comparer au modèle à dix dimensions et à une projection témoin, tester la sensibilité aux corrélations et aux poids.
- GMM : variables connues à la date pertinente, estimation et standardisation sur développement. Choisir les régimes sur validation, maîtriser les permutations d’étiquettes, éviter le regard vers le futur. Publier la distribution des erreurs et la taille des queues par régime.
- PINN en annexe : variables Heston, équation de valorisation, données de collocation, terminal et frontières. Vérifier le cas limite Black–Scholes et les signes des dérivées, comparer réseau supervisé et PINN à capacité et budget explicités.

## 8. Contrôles transversaux

- Définir les hypothèses et budgets avant l’exécution confirmatoire. Les changements ultérieurs sont datés, motivés et rapportés comme tels, sans effacer les résultats antérieurs.
- Les poids par séance et par contrat répondent à des questions différentes. Publier les deux. Bootstrap apparié des écarts sur groupes synthétiques, blocs de séances à l’intérieur de chaque mois et trajectoires par graine ; 2 000 réplications proposées, blocs de 1, 3 et 5 séances. Compléter par une sensibilité aux blocs plus longs et à l’incertitude interannuelle lorsque les données le permettent.
- Comparer aussi les coûts de précision équivalente. Distinguer le coût initial de préparation, l’évaluation sur une surface, le réemploi du noyau, l’inférence hétérogène et l’amortissement de l’entraînement.
- Taux corrigés rétrospectivement, cotations de fin de journée, saisonnalité, changement de structure de marché, disponibilité des entrées, régime de volatilité, erreurs d’identification et scénarios sous Q sont des limites à exposer. La couverture sur chemins Heston est conditionnelle à ce modèle générateur.
- Afficher les prédictions brutes du MLP et leurs violations de bornes. Toute projection correctrice éventuelle devient une sensibilité distincte, sans retoucher la sélection après test.
- Pour chaque résultat : numérateur, dénominateur, unités, méthode, population, date de calcul, clé d’appariement, incertitude et empreinte du code. Reproduire les expériences négatives et les échecs, y compris les périodes de faible liquidité.
