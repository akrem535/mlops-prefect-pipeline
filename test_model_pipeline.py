"""Tests unitaires de model_pipeline."""

from model_pipeline import load_model, save_model


def test_save_and_load(tmp_path):
    objet = {"nom": "test", "version": 1}
    chemin = str(tmp_path / "model.joblib")

    save_model(objet, chemin)

    assert load_model(chemin) == objet
