import pytest  # parametrize

from mlops_projet.models.pipeline import MODELES, build_pipeline  # les 4 modèles
from mlops_projet.models.tuning import GRILLES, rechercher  # ce qu'on teste


@pytest.mark.parametrize("model", MODELES)  # une fois par modèle
def test_grille_acceptee(model):
    # 1re valeur de chaque hyperparamètre de la grille
    params = {nom: valeurs[0] for nom, valeurs in GRILLES[model].items()}
    build_pipeline(model).set_params(**params)  # plante si un nom est faux (ex. oubli de modele__)


def test_recherche_logreg(jeu):
    X, y = jeu  # features et cible de l'échantillon
    recherche = rechercher("logreg", "standard", X, y)  # GridSearchCV entraîné
    assert recherche.best_params_["modele__C"] in GRILLES["logreg"]["modele__C"]  # C de la grille
