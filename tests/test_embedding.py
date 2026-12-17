"""Tests des embeddings (étape 4) : modèle all-MiniLM-L6-v2, phrases en anglais."""
import numpy as np
import pytest
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

PHRASES = {
    "A": "ICMP sends error messages",
    "B": "ICMP is used to report network errors",
    "C": "Nadia cooks in Rabat",
}


@pytest.fixture(scope="module")
def vecteurs():
    """Charge le modèle une seule fois pour tous les tests de ce fichier."""
    modele = SentenceTransformer(EMBEDDING_MODEL)
    return {nom: modele.encode(t, normalize_embeddings=True) for nom, t in PHRASES.items()}


def test_taille_du_vecteur(vecteurs):
    assert vecteurs["A"].shape == (384,)


def test_vecteur_normalise(vecteurs):
    assert np.linalg.norm(vecteurs["A"]) == pytest.approx(1.0, abs=1e-3)


def test_phrases_proches_plus_similaires_que_phrases_eloignees(vecteurs):
    sim_ab = float(np.dot(vecteurs["A"], vecteurs["B"]))   # même sens
    sim_ac = float(np.dot(vecteurs["A"], vecteurs["C"]))   # sans rapport
    assert sim_ab > sim_ac
    assert sim_ab > 0.5
    assert sim_ac < 0.3