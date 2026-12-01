import numpy as np  # comparaison de tableaux de probabilités
import pytest  # parametrize et raises

from mlops_projet.models.pipeline import (  # ce qu'on teste
    CATEGORIELLES,
    MODELES,
    NUMERIQUES,
    SCALERS,
    TAUX_MOIS,
    build_pipeline,
)


def test_toutes_les_colonnes(jeu):
    X, _ = jeu  # on n'a besoin que des features
    # chaque colonne de X est dans exactement un groupe, et aucune n'est oubliée
    assert sorted(NUMERIQUES + CATEGORIELLES + TAUX_MOIS) == sorted(X.columns)


@pytest.mark.parametrize("model", MODELES)  # le test tourne une fois par modèle
def test_proba_entre_0_et_1(jeu, model):
    X, y = jeu  # features et cible de l'échantillon
    proba = build_pipeline(model).fit(X, y).predict_proba(X)[:, 1]  # proba de « oui »
    assert ((proba >= 0) & (proba <= 1)).all()  # une proba est toujours dans [0, 1]


@pytest.mark.parametrize("scaler", list(SCALERS))  # une fois par normalisation
def test_normalisation_choisie(scaler):
    pipe = build_pipeline("logreg", scaler)  # pipeline avec la normalisation demandée
    # le 1er transformateur (colonnes numériques) est bien de la bonne classe
    assert isinstance(pipe.named_steps["preparation"].transformers[0][1], SCALERS[scaler])


def test_deterministe(jeu):
    X, y = jeu  # features et cible
    # on entraîne deux fois hgb : avec random_state fixé, les probas doivent être identiques
    p1, p2 = (build_pipeline("hgb").fit(X, y).predict_proba(X) for _ in range(2))
    assert np.allclose(p1, p2)  # mêmes résultats aux arrondis près


def test_categorie_inconnue(jeu):
    X, y = jeu  # features et cible
    nouveau = X.head(1).assign(job="astronaut")  # un métier jamais vu à l'entraînement
    # handle_unknown="ignore" : pas de plantage, une prédiction (proba non / oui)
    assert build_pipeline("logreg").fit(X, y).predict_proba(nouveau).shape == (1, 2)


@pytest.mark.parametrize(("model", "scaler"), [("arbre", "standard"), ("logreg", "log")])
def test_noms_inconnus(model, scaler):
    with pytest.raises(ValueError):  # un nom inconnu doit lever une erreur claire
        build_pipeline(model, scaler)
