# Phase 1 : compréhension métier

## Problème
Dire, à une heure donnée, si le signal du marché est un achat ou une vente, en comparant la tendance à court terme et à long terme du prix.

## Traduction en apprentissage automatique
- Type : classification binaire supervisée.
- Cible : 1 (achat) si la moyenne mobile 10 h dépasse la moyenne mobile 60 h, sinon 0 (vente).
- Variables : indicateurs techniques calculés avec le passé et l'heure courante.

## Critères de réussite
- Mesure principale : exactitude équilibrée, sur une période de test postérieure à l'apprentissage.
- Le modèle est comparé à deux règles simples : toujours « achat », et le signal de l'heure précédente.

## Limites connues
- Le signal décrit la tendance actuelle ; il ne garantit pas la hausse future du prix.
- Les données couvrent moins d'un an, en 2012, avec très peu de transactions.
- Les frais de transaction ne sont pas pris en compte.
