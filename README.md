# SPX–Heston 2010–2023 | Base de recherche

**État : base technique préparée. Exécution suspendue. Aucune conclusion empirique validée pour cette version.**

Question centrale : à quels endroits de la chaîne prix → calibration → couverture → risque les erreurs d’un modèle d’apprentissage changent-elles matériellement le P&L et l’Expected Shortfall d’un portefeuille d’options SPX ?

1. [Périmètre du brief et de la proposition, ligne par ligne](docs/MATRICE_BRIEF.md)
2. [Protocole scientifique proposé et contrôles des biais](docs/PROTOCOLE.md)
3. [Checklist détaillée avec critères d’acceptation](PROJECT_CHECKLIST.md)
4. [Décisions à valider avant de commencer](docs/DECISIONS.md)
5. [Contrôles techniques](docs/CONTROLES.md)

### Démarrage à vide

Depuis la racine, lancer ./check.sh pour contrôler les versions, la structure et la présence des entrées. Voir le [guide de départ](docs/DEPART.md) et le [plan SIAM](report/PLAN.md). Le notebook 00 est le premier point d’entrée. Les cellules scientifiques seront écrites et vérifiées par étape.



### Ressources et accès

Python 3.12.6, Apple M1, 8 cœurs, 16 Gio de mémoire, 14,9 Gio disponibles sur disque au contrôle initial. Durées et mémoire de pointe de la recherche à mesurer sur le pilote puis à mettre à jour pour Nuvolos. Consigner le coût des trois méthodes, des simulations imbriquées et de chaque extension. La durée du contrôle structurel ne permet pas de prévoir celle de la recherche.

La préparation technique est autorisée. Le passage à la recherche reste suspendu au point G0. Aucune publication ni notification automatique.
