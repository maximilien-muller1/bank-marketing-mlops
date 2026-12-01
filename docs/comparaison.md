# Comparaison des modèles et des normalisations

> Nos chiffres diffèrent légèrement des contrôles du TP : notre séance 2 ajoute une 20e feature,
> `a_un_credit` (1 si le client a un prêt immobilier ou personnel), rangée dans les colonnes
> numériques. Le classement des modèles est le même.

## Partie 1 : recherche d'hyperparamètres

PR AUC en validation croisée (3 plis, sur le train seulement) :

| Modèle | StandardScaler | RobustScaler | MinMaxScaler |
|---|---:|---:|---:|
| logreg | 0.390 | 0.390 | 0.390 |
| hgb | 0.428 | 0.428 | 0.428 |
| rf | 0.418 | 0.417 | 0.418 |
| knn | 0.332 | 0.317 | 0.345 |

### Meilleur réglage de chaque modèle

- **logreg** : C = 1.0, pour les trois normalisations.
- **hgb** : learning_rate = 0.05, max_depth = None, pour les trois.
- **rf** : max_depth = None, min_samples_leaf = 5, pour les trois.
- **knn** : n_neighbors = 100, pour les trois.

### Questions

**1. Quel modèle la normalisation ne change-t-elle pas ? Lequel change-t-elle le plus ? Pourquoi ?**

La normalisation ne change pas les arbres (hgb, rf) : un arbre coupe une colonne sur un seuil
(« age < 30 ? »). Une normalisation garde l'ordre des valeurs, donc les mêmes coupures restent
possibles et l'arbre est le même (l'écart de 0.001 de rf vient d'arrondis). Elle ne change pas non
plus logreg : la régression multiplie chaque colonne par un poids, et si une colonne est divisée par
10, son poids est simplement multiplié par 10. knn est celui qu'elle change le plus (0.317 à 0.345) :
il compare les clients par distance, et la normalisation décide du poids de chaque colonne dans
cette distance.

**2. Pourquoi knn est-il le moins bon avec RobustScaler ?**

`pdays.describe()` montre que le 1er quartile, la médiane et le 3e quartile valent tous −1 : plus de
75 % des clients n'ont jamais été contactés. L'écart entre quartiles est donc nul, et RobustScaler
ne divise alors par rien : `pdays` garde des valeurs jusqu'à 871 (même chose pour `previous`, jusqu'à
275). Pendant ce temps, les autres colonnes sont ramenées autour de 0 à 1. Ces deux colonnes écrasent
les distances, et knn cherche ses voisins presque uniquement sur elles.

**3. Le meilleur k de knn est 100, le bord de la grille. Que faire ?**

Le meilleur réglage est peut-être au-delà de 100 : il faut élargir la grille (par exemple 150, 200,
300) et relancer, jusqu'à ce que le meilleur k soit à l'intérieur de la grille et non sur son bord.

**4. Pourquoi chercher sur le train seulement ?**

Chaque essai de la grille est un choix fait en regardant des données. Si on cherchait sur la
validation, les hyperparamètres seraient ajustés à elle, et elle ne pourrait plus servir à choisir
le seuil et le modèle sans biais. Si on cherchait sur le test, le score annoncé serait trop
optimiste : le test doit rester des données jamais vues, comme les futurs clients.

## Partie 3 : suivi dans MLflow

Runs en StandardScaler, triés par `cout_val` (coût de la campagne sur la validation, 9 042 clients) :

| Modèle | seuil | cv_pr_auc | cout_val | cout_test |
|---|---:|---:|---:|---:|
| **hgb** | 0.10 | 0.428 | **28 395 €** | 28 650 € |
| rf | 0.15 | 0.418 | 29 685 € | 29 890 € |
| logreg | 0.10 | 0.390 | 32 185 € | 31 330 € |
| knn | 0.10 | 0.332 | 32 620 € | 33 120 € |

**1. Quel modèle choisissez-vous, et pourquoi ?**

Nous choisissons **hgb** (gradient boosting, learning_rate = 0.05, max_depth = None, seuil 0.10).
C'est le modèle le moins cher en validation : 28 395 €, soit environ 1 300 € de moins que rf et
3 800 € de moins que logreg pour une campagne de 9 000 clients. Il a aussi la meilleure PR AUC en
validation croisée (0.428), donc il classe le mieux les clients intéressés, et son coût sur le test
(28 650 €) confirme le résultat sur des données jamais vues.

**2. Pourquoi choisir sur `cout_val` et pas sur `cout_test` ?**

Choisir, c'est utiliser les données pour décider. Si on choisissait le modèle sur le test, on
prendrait celui qui a eu de la chance sur ces 9 043 clients précis, et le coût annoncé serait trop
optimiste. La validation sert à choisir (le seuil et le modèle) ; le test, regardé une seule fois à
la fin, sert à annoncer un coût honnête pour les futurs clients.
