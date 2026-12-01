# Comparaison des modèles et des normalisations

## Résultats de la recherche d'hyperparamètres

| Modèle | StandardScaler | RobustScaler | MinMaxScaler |
|---|---:|---:|---:|
| Logreg | 0.390 | 0.390 | 0.390 |
| HGB | 0.430 | 0.430 | 0.430 |
| RF | 0.417 | 0.417 | 0.417 |
| KNN | 0.337 | 0.317 | 0.351 |

Les scores correspondent à la PR AUC obtenue en validation croisée.

## Meilleurs hyperparamètres

- Logreg : C = 1.0.
- HGB : learning_rate = 0.05, max_depth = None.
- RF : max_depth = None, min_samples_leaf = 5.
- KNN : n_neighbors = 100 en standard et minmax, 50 en robust.

## Questions

### 1. Influence de la normalisation

HGB et RF sont peu sensibles à la normalisation car les arbres utilisent des seuils de décision. KNN est le plus sensible car il repose sur les distances entre les observations. La normalisation peut également modifier les poids de la régression logistique.

### 2. Pourquoi KNN est moins performant avec RobustScaler ?

Les premier et troisième quartiles de pdays valent -1. L'écart interquartile est donc nul. RobustScaler ne réduit pas suffisamment les grandes valeurs de cette variable, qui peuvent alors dominer les distances calculées par KNN.

### 3. Le meilleur k est au bord de la grille

Il faudrait élargir la grille en testant des valeurs supérieures à 100, par exemple 150 et 200, pour vérifier si le score continue à augmenter.

### 4. Pourquoi chercher uniquement sur le train ?

La recherche des hyperparamètres doit être réalisée uniquement sur les données d'entraînement pour éviter de biaiser l'évaluation. La validation sert à choisir le seuil et le modèle final, tandis que le test sert à mesurer ses performances finales.

## Remarque

Un ConvergenceWarning est apparu pour Logreg avec RobustScaler. Les paramètres initiaux ont été conservés pour permettre la comparaison.