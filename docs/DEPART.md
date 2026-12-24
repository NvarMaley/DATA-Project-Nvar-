# Démarrer depuis zéro

## Contrôle préparatoire du 24 décembre

Le contrôle local a validé les versions épinglées, pip check, le format et la syntaxe de 31 notebooks. Les cellules de préparation ont été exécutées avec nbclient dans 31 noyaux séparés, en mémoire. Neuf fichiers ont une taille positive. Les observations, les droits et le contenu des archives restent à vérifier. Les sources des notebooks sont vierges de résultats.

Depuis le dossier du projet, exécuter ./check.sh. Le script utilise en priorité SPX_PYTHON, puis .venv ou l’environnement existant sur ce Mac. Pour un poste neuf avec Python 3.12.6, utiliser les commandes suivantes après vérification de la place disponible.

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    ./check.sh
    .venv/bin/python -m ipykernel install --user --name spx-v2 --display-name "SPX V2"

Choisir le noyau SPX V2 dans Jupyter. Pour refaire le contrôle initial sur les gabarits uniquement, utiliser SPX_PYTHON="$PWD/.venv/bin/python" ./python.sh tests/test_setup.py. Le test devra évoluer avec les cellules scientifiques. SPX_ARCHIVES désigne le répertoire privé des ZIP, par défaut ~/Desktop/DATA. Les fichiers auxiliaires sont attendus sous data, voir config/scope.json. Les épingles actuelles couvrent le socle. Valider les dépendances supplémentaires lors de chaque implémentation.

## Conditions de départ

1. G06. Rapprocher la réponse d’approbation de la proposition du 9 novembre, du brief SPX et du retour sur le PINN. Garder les preuves hors Git.
2. G07. Confirmer l’exposition à janvier 2023, les marges et seuils proposés, le calendrier et le périmètre. Le PINN figure en annexe et son entraînement intervient avant le gel.
3. G08. Relever le quota et les ressources Nuvolos. Sur le Mac, 14,9 Gio libres pour 15 556 477 lignes doubles correspondent à environ 514 octets par côté avant fichiers temporaires, modèles et trajectoires. Mesurer l’espace maximal de chaque étape. Prévoir des partitions mensuelles, une écriture atomique et un stockage externe si nécessaire. Vérifier aussi les ressources de reproduction selon §§4.21–4.26.
4. Après accord de démarrage, commencer par 00 puis 01. Chronométrer sur développement les trois calibrations complètes sur séances de tailles différentes et un lot de couverture et de MC imbriqué. Extrapoler séparément par strate, avec incertitude, temps d’entraînement et répétitions. Réserver la rédaction, la reproduction et la vidéo avant le 27 décembre à 23 h 59 à Zurich. Aucun budget mesuré ne permet encore de garantir ce délai.
5. Recréer les entrées auxiliaires à partir des archives et notices, tracer sources, empreintes et licences, confirmer l’accès SPXW et les dividendes SPY. Ne jamais lire les sorties du dossier privé comme entrées V2. Reprendre le code utile seulement après examen V03 et tests unitaires. En cas de reprise, exiger une concordance exacte des paramètres, du code et des empreintes d’entrée.
6. Exécuter les étapes de préparation ci-dessous dans l’ordre du tableau. Les notebooks 16–21 et ANN01 couvrent d’abord les pilotes et la validation. Le gel 14_freeze précède tous les tests réservés. Après 15, exécuter séparément les évaluations figées de 16–21 et ANN01 avant 22. L’ordre alphabétique ouvrirait le test trop tôt. Le drapeau de configuration documente la fermeture du test. La future couche d’accès doit refuser les lectures réservées sans preuve de gel et journaliser chaque accès.

## Carte des entrées et sorties

Chaque étape devra produire sous runs/<id>/<phase>/<étape>/ un manifeste, les résultats et les contrôles. Séparer development, validation, test et reproduction. Enregistrer versions, empreintes, graines, volumes, exclusions, temps, environnement, fichiers et verdict. Voir P01–P06 et V01–V05. Les numéros indiquent les thèmes.

| Étape | Prérequis | Preuve attendue |
|---|---|---|
| [00_protocol](../notebooks/00_protocol.ipynb) | Inventaire | Project scope and source inventory |
| [01_calendar](../notebooks/01_calendar.ipynb) | 00_protocol | Monthly coverage and session ledger |
| [02_quotes](../notebooks/02_quotes.ipynb) | 01_calendar | Quote exclusions and rate curves |
| [03_forward](../notebooks/03_forward.ipynb) | 02_quotes | Fit and score keys, implied forwards |
| [04_settlement](../notebooks/04_settlement.ipynb) | 03_forward | Settlement matching and ambiguity |
| [05_iv](../notebooks/05_iv.ipynb) | 04_settlement | Implied volatility and inversion failures |
| [06_heston](../notebooks/06_heston.ipynb) | 05_iv | Scalar and optimized price and delta fixtures |
| [07_pde](../notebooks/07_pde.ipynb) | 06_heston | Finite difference convergence |
| [08_mc](../notebooks/08_mc.ipynb) | 06_heston | Monte Carlo confidence intervals |
| [09_calibration](../notebooks/09_calibration.ipynb) | 07_pde, 08_mc | Session fits and identification |
| [10_synthetic](../notebooks/10_synthetic.ipynb) | 09_calibration | Independent parameter groups |
| [11_mlp](../notebooks/11_mlp.ipynb) | 10_synthetic | Validation selection and delta checks |
| [12_gp](../notebooks/12_gp.ipynb) | 10_synthetic | Predictive intervals for prices and Greeks |
| [13_search](../notebooks/13_search.ipynb) | 09_calibration, 12_gp | Calibration under equal evaluation budgets |
| [16_hedging](../notebooks/16_hedging.ipynb) | 11_mlp | Matched cash ledgers |
| [17_nested](../notebooks/17_nested.ipynb) | 16_hedging, 12_gp | Nested tail losses and selection costs |
| [18a_lstm](../notebooks/18a_lstm.ipynb) | 16_hedging | Sequential hedge positions |
| [18b_policy](../notebooks/18b_policy.ipynb) | 18a_lstm | Policy gradient returns |
| [19_spy](../notebooks/19_spy.ipynb) | 00_protocol | American exercise probabilities |
| [20a_basket](../notebooks/20a_basket.ipynb) | 08_mc | Ten asset sensitivity spectrum |
| [20b_regimes](../notebooks/20b_regimes.ipynb) | 09_calibration, 16_hedging, 17_nested | Lagged regime probabilities |
| [21_shapley](../notebooks/21_shapley.ipynb) | 13_search, 17_nested | Paired coalitions and attribution residual |
| [ANN01_pinn](../notebooks/ANN01_pinn.ipynb) | 07_pde, 11_mlp | Scientific appendix • Heston PDE residual, prices and deltas |
| [14_freeze](../notebooks/14_freeze.ipynb) | 13_search, 18b_policy, 19_spy, 20a_basket, 20b_regimes, 21_shapley, ANN01_pinn | Frozen inputs and access record |
| [14_synthetic](../notebooks/14_synthetic.ipynb) | 14_freeze | Reserved synthetic accuracy and timing |
| [15_market](../notebooks/15_market.ipynb) | 14_synthetic | Full market comparison and exposure split |
| [22_audit](../notebooks/22_audit.ipynb) | 15_market | Bias and numerical reconciliation |
| [23_exhibits](../notebooks/23_exhibits.ipynb) | 22_audit | Reproducible exhibits |
| [24_paper](../notebooks/24_paper.ipynb) | 23_exhibits | SIAM manuscript and tool disclosure |
| [25_reproduction](../notebooks/25_reproduction.ipynb) | 24_paper | Clean checkout verification |
| [26_delivery](../notebooks/26_delivery.ipynb) | 25_reproduction | Presentation and submission checks |
