"""Choisit le champion et le challenger parmi les modèles inscrits au registre.

Usage : uv run python -m mlops_projet.models.promote
"""

import mlflow  # suivi des expériences et registre
from mlflow import MlflowClient  # client bas niveau : versions et alias du registre

from mlops_projet.models.train import MODEL_NAME  # "bank-marketing", le nom dans le registre


def main() -> None:
    mlflow.set_tracking_uri("sqlite:///mlflow.db")  # la même base que train.py
    client = MlflowClient()  # l'objet qui parle au registre (cours, slide 4)
    runs = mlflow.search_runs(  # les candidats, du moins cher au plus cher
        experiment_names=["bank-marketing"],  # l'expérience des runs du projet
        filter_string="tags.candidat = 'True'",  # seulement ceux inscrits (--register)
        order_by=["metrics.cout_val ASC", "attributes.start_time ASC"],  # à égalité : le 1er
    )
    champion = runs.iloc[0]  # le moins cher
    autres = runs[runs["params.model"] != champion["params.model"]]  # les autres types de modèle
    challenger = autres.iloc[0]  # le meilleur d'un AUTRE type de modèle
    for alias, run in [("champion", champion), ("challenger", challenger)]:  # les 2 alias
        version = client.search_model_versions(f"run_id = '{run.run_id}'")[0].version  # du run
        client.set_registered_model_alias(MODEL_NAME, alias, version)  # pose l'alias
        print(  # ex. : @champion : version 2, hgb (28395 €)
            f"@{alias} : version {version}, {run['params.model']} ({run['metrics.cout_val']:.0f} €)"
        )


if __name__ == "__main__":
    main()
