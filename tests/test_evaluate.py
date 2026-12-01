import numpy as np  # tableaux des 4 clients
import pytest  # parametrize et raises

from mlops_projet.models.evaluate import cout_metier, meilleur_seuil  # ce qu'on teste

Y = np.array([1, 0, 1, 0])  # le 1er et le 3e client ont souscrit
PROBA = np.array([0.9, 0.4, 0.2, 0.05])  # probas données par le modèle


@pytest.mark.parametrize(
    ("seuil", "attendu"),  # un cas = un seuil et le coût attendu en euros
    [
        (0.5, 55.0),  # 1 appel (5 €) + client 3 manqué (50 €)
        (0.3, 60.0),  # 2 appels (10 €) + client 3 manqué (50 €)
        (0.1, 15.0),  # 3 appels (15 €), aucun manqué
        (0.0, 20.0),  # on appelle tout le monde : 4 appels (20 €)
        (0.4, 60.0),  # proba == seuil : on appelle (>=) ; avec > ce serait 55 €
    ],
)
def test_cout_metier(seuil, attendu):
    assert cout_metier(Y, PROBA, seuil) == attendu  # le coût calculé est le bon


def test_seuil_hors_bornes():
    with pytest.raises(ValueError):  # un seuil hors de [0, 1] doit être refusé
        cout_metier(Y, PROBA, 1.5)


def test_meilleur_seuil():
    # parmi 0.5, 0.3 et 0.1, le moins cher est 0.1 pour 15 €
    assert meilleur_seuil(Y, PROBA, [0.5, 0.3, 0.1]) == (0.1, 15.0)
