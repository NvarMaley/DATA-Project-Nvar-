# Décisions de périmètre à valider avant le lancement

**Statut G0 : EN ATTENTE.** Ce fichier sépare l’intention scientifique, le protocole proposé et les preuves encore nécessaires. La V2 n’est pas autorisée à démarrer sur la seule base de ce document.

| Question | Proposition de cadrage | État |
|---|---|---|

| Période | SPX de janvier 2010 à décembre 2023, tous les mois. Développement 2010–2019, validation 2020–2022, test en 2023. | Demandé par l’auteur. |
| Données effectivement disponibles | Les inventaires des deux archives décrivent 3 487 séances observées sur 3 522, 35 séances manquantes, 12 dates hors calendrier, 15 556 477 lignes brutes regroupant chacune un call et un put. Test annoncé de 249 séances sur 250, dont le 3 janvier manque. Contrôler à nouveau les fichiers avant toute affirmation définitive. | Répertorié ; vérification finale ouverte. |
| Intégrité du test | Janvier 2023 déjà consulté. Publier l’année entière, janvier séparément et février–décembre séparément. Déclarer les accès antérieurs aux fichiers bruts. Les 230 séances attendues de février–décembre sont la population de confirmation proposée, à vérifier. | Décision statistique à valider. |
| Lecture des dates | Mesurer les écarts de calibration du jour sur contrats distincts et, séparément, le transfert temporel de paramètres sans recalibrage du jour. Étiqueter les facteurs de marché contemporains utilisés. | À valider ; aucune confusion entre comparaison de surface et prévision. |
| Comparaison principale | Heston indépendant scalaire, Heston optimisé et MLP sélectionné sur validation ; PDE et MC pour la vérification indépendante. Les deux premiers calculent le même modèle. | Demandé. |
| Expériences ML | GP, apprentissage actif en calibration et en risque, LSTM, RL, stress SPY, panier à dix actifs et régimes GMM. PINN à réaliser en annexe scientifique dédiée, confirmé par l’auteur le 24 décembre. | Inclus au plan, sans retrait implicite. |
| Attribution | Quatre interrupteurs indépendants, 16 combinaisons appariées par référence numérique ; pas d’attribution artificielle si l’un des modules n’est pas remplaçable. | Test d’indépendance obligatoire avant exécution. |
| Accord pédagogique | Identifier l’email d’approbation initial et vérifier que le passage de SPY à SPX et l’ampleur des extensions correspondent au périmètre accepté. La discussion antérieure mentionne un retour sur le PINN ; conserver la preuve exacte. | À confirmer. |
| Calcul et date limite | Estimer le coût réel des expériences avant validation du calendrier. Le délai officiel de remise est le 27 décembre 2026 à 23 h 59, heure de Zurich. Tout arbitrage de temps doit être soumis explicitement ; aucune réduction silencieuse. | Vérification de faisabilité et arbitrage ouverts. |



## Points qui ne peuvent pas être certifiés aujourd’hui

- Les droits de redistribution exacts des sources du compte fournisseur, la configuration Nuvolos et le dépôt de soumission final.
- L’absence absolue d’erreur ou de biais. Le projet doit montrer les contrôles, les écarts, les hypothèses et les résultats négatifs.
- L’existence d’un test entièrement inédit sur toute l’année 2023. Un nouveau dossier ne rétablit pas l’ignorance des résultats de janvier.
- Une durée d’exécution complète avant estimation sur la population effectivement éligible. Les durées préliminaires ne suffisent pas à établir la faisabilité de la V2.
- La réalisation de méthodes prévues, du rapport et de l’enregistrement tant que leurs preuves n’existent pas.

## Mise à jour du 24 décembre



L’auteur confirme les trois méthodes et le PINN en annexe. Conserver la preuve d’approbation pédagogique en privé.

Le contrôle local est décrit dans [DEPART](DEPART.md). La répartition scientifique proposée place la question, les trois méthodes, les résultats et les limites dans le corps. Ajouter les détails de robustesse et le PINN après la déclaration des outils. Confirmer les ressources et toute modification de périmètre avec l’auteur avant lancement.
