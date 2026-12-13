"""Entraîne un modèle, choisit son seuil et enregistre tout dans MLflow.

Usage : uv run python -m mlops_projet.models.train --model logreg
        uv run python -m mlops_projet.models.train --model hgb --register  (inscrit au registre)
"""

import argparse  # lit --model et --scaler dans le terminal
import hashlib  # pour l'empreinte md5 du fichier de données
import subprocess  # pour lancer « git status » depuis Python

import mlflow  # suivi des expériences
import numpy as np  # grille de seuils
from sklearn.metrics import average_precision_score  # la PR AUC

from mlops_projet.data.load import DATA_PATH  # chemin de bank-full.csv
from mlops_projet.data.split import SEED, charger_et_decouper  # partie 1 : découpage
from mlops_projet.models.evaluate import cout_metier, meilleur_seuil  # partie 1 : coût
from mlops_projet.models.pipeline import MODELES, SCALERS  # noms acceptés
from mlops_projet.models.tuning import rechercher  # partie 1 : GridSearchCV

MODEL_NAME = "bank-marketing"  # le nom du modèle dans le registre
SEUILS = np.round(np.arange(0.05, 0.55, 0.05), 2)  # 0.05, 0.10, …, 0.50
TRUSTED_TYPES = [  # types que MLflow doit accepter pour enregistrer nos modèles
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn.model_selection._split.StratifiedKFold",
    "sklearn.tree._tree.Tree",
]


def main() -> None:
    parser = argparse.ArgumentParser()  # lit --model et --scaler dans le terminal
    parser.add_argument("--model", default="logreg", choices=MODELES)  # le modèle
    parser.add_argument("--scaler", default="standard", choices=list(SCALERS))  # la normalisation
    parser.add_argument("--register", action="store_true")  # inscrire au registre ?
    args = parser.parse_args()  # récupère les valeurs tapées

    X_train, X_val, X_test, y_train, y_val, y_test = charger_et_decouper()  # 60/20/20
    with open(DATA_PATH, "rb") as f:  # ouvre le CSV en binaire (et le referme)
        md5 = hashlib.md5(f.read()).hexdigest()  # empreinte des données
    dirty = (
        subprocess.run(  # dépôt modifié ?
            ["git", "status", "--porcelain"], capture_output=True, text=True
        ).stdout
        != ""  # sortie non vide = des fichiers modifiés non commités
    )
    if args.register and dirty:  # un candidat à la prod vient d'un code commité
        raise SystemExit("Refusé : commitez d'abord avant --register.")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")  # où MLflow range les runs
    mlflow.set_experiment("bank-marketing")  # le dossier des runs du projet
    with mlflow.start_run(run_name=f"{args.model}-{args.scaler}"):  # 1 run
        recherche = rechercher(args.model, args.scaler, X_train, y_train)  # partie 1
        pipeline = recherche.best_estimator_  # le meilleur réglage, sur tout le train
        proba_val = pipeline.predict_proba(X_val)[:, 1]  # probas sur la validation
        seuil, cout_val = meilleur_seuil(y_val, proba_val, SEUILS)  # choisi en val.
        proba_test = pipeline.predict_proba(X_test)[:, 1]  # probas sur le test

        mlflow.log_params(  # COMMENT : paramètres
            {
                "model": args.model,  # nom du modèle
                "scaler": args.scaler,  # normalisation
                "seuil": seuil,  # seuil choisi en validation
                "seed": SEED,  # graine du découpage
                **recherche.best_params_,  # meilleurs hyperparamètres
            }
        )
        mlflow.log_metrics(  # CE QU'IL VAUT : métriques
            {
                "cv_pr_auc": recherche.best_score_,  # PR AUC en validation croisée
                "pr_auc": average_precision_score(y_test, proba_test),  # PR AUC test
                "cout_val": cout_val,  # pour CHOISIR le modèle
                "cout_test": cout_metier(y_test, proba_test, seuil),  # pour ANNONCER
            }
        )
        mlflow.set_tags(  # quelles données, quel code, candidat à la prod ?
            {"data_md5": md5, "git_dirty": dirty, "candidat": args.register}
        )
        mlflow.sklearn.log_model(  # le modèle lui-même
            pipeline,
            name="model",
            skops_trusted_types=TRUSTED_TYPES,
            registered_model_name=MODEL_NAME if args.register else None,  # inscrit si --register
        )
        print(f"{args.model}-{args.scaler} : seuil={seuil}, cout_val={cout_val:.0f} €")


if __name__ == "__main__":
    main()
