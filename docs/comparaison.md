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
| rf | 0.417 | 0.417 | 0.418 |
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
| rf | 0.15 | 0.417 | 29 560 € | 29 810 € |
| logreg | 0.10 | 0.390 | 32 185 € | 31 330 € |
| knn | 0.10 | 0.332 | 32 620 € | 33 120 € |

**1. Quel modèle choisissez-vous, et pourquoi ?**

Nous choisissons **hgb** (gradient boosting, learning_rate = 0.05, max_depth = None, seuil 0.10).
C'est le modèle le moins cher en validation : 28 395 €, soit environ 1 200 € de moins que rf et
3 800 € de moins que logreg pour une campagne de 9 000 clients. Il a aussi la meilleure PR AUC en
validation croisée (0.428), donc il classe le mieux les clients intéressés, et son coût sur le test
(28 650 €) confirme le résultat sur des données jamais vues.

**2. Pourquoi choisir sur `cout_val` et pas sur `cout_test` ?**

Choisir, c'est utiliser les données pour décider. Si on choisissait le modèle sur le test, on
prendrait celui qui a eu de la chance sur ces 9 043 clients précis, et le coût annoncé serait trop
optimiste. La validation sert à choisir (le seuil et le modèle) ; le test, regardé une seule fois à
la fin, sert à annoncer un coût honnête pour les futurs clients.

## Séance 4 : registre de modèles

Les 4 modèles (StandardScaler) sont inscrits avec `--register` sous le nom `bank-marketing`, dans
l'ordre de la boucle. `promote.py` pose ensuite les deux alias :

| Version | Modèle | cout_val | Alias |
|---:|---|---:|---|
| 1 | logreg | 32 185 € | |
| 2 | hgb | **28 395 €** | **@champion** |
| 3 | rf | 29 560 € | @challenger |
| 4 | knn | 32 620 € | |

```text
$ uv run python -m mlops_projet.models.promote
@champion : version 2, hgb (28395 €)
@challenger : version 3, rf (29560 €)
```

- Le modèle chargé par `models:/bank-marketing@champion` donne une probabilité de souscription de
  **0.033** pour le 1er client du fichier (0.034 dans le contrôle du TP : même écart dû à
  `a_un_credit`).
- Un `--register` lancé avec un fichier modifié mais pas commité est refusé :
  `Refusé : commitez d'abord avant --register.` Un modèle candidat à la production vient toujours
  d'un code commité, sinon on ne pourrait pas retrouver le code qui l'a produit.

**1. Pourquoi l'API de la séance 5 chargera-t-elle `@champion`, et non `version 2` ?**

Une version est figée : la version 2 sera toujours ce hgb-là. L'alias, lui, est une étiquette qu'on
déplace. Si l'API chargeait `models:/bank-marketing/2`, chaque changement de modèle (un hgb
réentraîné sur des données plus récentes, ou un retour au challenger si le champion pose problème)
obligerait à modifier le code de l'API, à refaire une PR et à la redéployer. Avec
`models:/bank-marketing@champion`, on change de modèle en déplaçant l'étiquette dans le registre
(`set_registered_model_alias`) : le code de l'API ne change jamais, il charge simplement la version
pointée par l'alias au prochain chargement. Revenir en arrière se fait aussi en une commande, et le
registre devient le seul endroit qui répond à « quel modèle est en production ? ».

**2. Pourquoi le challenger doit-il être un autre type de modèle ?**

Le challenger sert de solution de secours et de point de comparaison. S'il était du même type que
le champion, il aurait les mêmes faiblesses : si les données changent (dérive), les deux se
dégradent en même temps, et un bug propre à HistGradientBoosting les toucherait tous les deux. Chez
nous, ce serait même une copie : la normalisation ne change pas les arbres (séance 3), donc un hgb
en RobustScaler ou en MinMaxScaler donne les mêmes prédictions que le champion, et basculer dessus
ne servirait à rien. C'est pour ça que `promote.py` écarte tous les runs du même type que le
champion (`params.model`). rf fonctionne autrement (des arbres indépendants dont on fait la moyenne,
au lieu d'arbres qui corrigent les erreurs des précédents), donc ses erreurs sont différentes : c'est
une vraie alternative, pour 1 165 € de plus en validation (29 560 € contre 28 395 €).
