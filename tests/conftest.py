from pathlib import Path  # chemins de fichiers indépendants du système

import pytest  # le framework de tests

from mlops_projet.data.load import load_bank_data  # séance 2 : lecture du CSV
from mlops_projet.features.build import build_features, build_target  # séance 2 : X et y

# 2 000 clients tirés de bank-full.csv : les tests ne dépendent pas du vrai fichier
SAMPLE = Path(__file__).parent / "data" / "bank_sample.csv"


@pytest.fixture(scope="session")  # calculée une seule fois pour toute la session de tests
def jeu():
    df = load_bank_data(SAMPLE)  # charge l'échantillon (et vérifie le contrat)
    return build_features(df), build_target(df)  # renvoie le couple (X, y)
