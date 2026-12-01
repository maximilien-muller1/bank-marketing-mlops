
import argparse

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from mlops_projet.models.pipeline import MODELES, SCALERS, build_pipeline

GRILLES = {
    "logreg": {
        "modele__C": [0.01, 0.1, 1.0],
    },
    "hgb": {
        "modele__learning_rate": [0.05, 0.1],
        "modele__max_depth": [3, None],
    },
    "rf": {
        "modele__max_depth": [10, None],
        "modele__min_samples_leaf": [1, 5],
    },
    "knn": {
        "modele__n_neighbors": [25, 50, 100],
    },
}


def rechercher(model, scaler, X, y):
    recherche = GridSearchCV(
        estimator=build_pipeline(model, scaler),
        param_grid=GRILLES[model],
        scoring="average_precision",
        cv=StratifiedKFold(3, shuffle=True, random_state=42),
        n_jobs=-1,
    )

    recherche.fit(X, y)

    return recherche


def main():
    from mlops_projet.data.split import charger_et_decouper

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="logreg", choices=MODELES)
    parser.add_argument("--scaler", default="standard", choices=list(SCALERS))
    args = parser.parse_args()

    X_train, _, _, y_train, _, _ = charger_et_decouper()

    recherche = rechercher(
        args.model, args.scaler, X_train, y_train
    )

    for params, score in zip(
        recherche.cv_results_["params"],
        recherche.cv_results_["mean_test_score"],
        strict=True,
    ):
        print(f"{params} : PR AUC = {score:.3f}")

    print("Meilleurs paramètres :", recherche.best_params_)
    print(f"PR AUC (CV) = {recherche.best_score_:.3f}")


if __name__ == "__main__":
    main()
