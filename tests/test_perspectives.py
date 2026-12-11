"""Tests de src/perspectives_answer.py (M3). Aucun appel réseau : le LLM est simulé."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import perspectives_answer as pa

BON = {
    "Perspective A": ["Sub-question 1?", "Sub-question 2?"],
    "Perspective B": ["Sub-question 3?"],
}


def test_validation_accepte_un_bon_format():
    assert pa.valider_perspectives(BON) == BON


@pytest.mark.parametrize(
    "mauvais",
    [
        [],                                        # pas un dictionnaire
        {},                                        # dictionnaire vide
        {"Seule perspective": ["q?"]},             # moins de 2 perspectives
        {"A": [], "B": ["q?"]},                    # liste de sous-questions vide
        {"A": "pas une liste", "B": ["q?"]},       # valeur qui n'est pas une liste
        {"A": ["q?", 42], "B": ["q?"]},            # sous-question qui n'est pas du texte
        {"A": ["  "], "B": ["q?"]},                # sous-question vide
    ],
)
def test_validation_rejette_un_mauvais_format(mauvais):
    with pytest.raises(ValueError):
        pa.valider_perspectives(mauvais)


def test_charger_question_connue_et_inconnue():
    assert isinstance(pa.charger_question("q3"), str) and pa.charger_question("q3")
    with pytest.raises(KeyError):
        pa.charger_question("q99")


def test_generer_reessaie_apres_un_format_invalide(monkeypatch):
    reponses = iter([["pas", "un", "dict"], BON])   # 1er essai mauvais, 2e bon
    monkeypatch.setattr(pa, "llm", lambda prompt: next(reponses))
    assert pa.generer_perspectives("any question") == BON


def test_generer_abandonne_apres_trois_echecs(monkeypatch):
    monkeypatch.setattr(pa, "llm", lambda prompt: {})
    with pytest.raises(RuntimeError):
        pa.generer_perspectives("any question", essais=3)


def test_sauvegarder_puis_relire(tmp_path):
    chemin = tmp_path / "sous_dossier" / "p.json"   # le dossier n'existe pas encore
    pa.sauvegarder(BON, chemin)
    assert json.loads(chemin.read_text(encoding="utf-8")) == BON


# --- Erreurs temporaires de l'API (503, 429...) : on simule l'API, sans réseau ---
class FausseErreurApi(Exception):
    def __init__(self, code):
        super().__init__(f"erreur {code}")
        self.code = code


class FauxClient:
    """Lève les erreurs données dans l'ordre, puis renvoie une réponse JSON valide."""

    def __init__(self, erreurs):
        self.erreurs = list(erreurs)
        self.appels = 0
        self.models = self

    def generate_content(self, **kwargs):
        self.appels += 1
        if self.erreurs:
            raise FausseErreurApi(self.erreurs.pop(0))
        return type("R", (), {"text": json.dumps(BON)})()


def test_llm_reessaie_apres_un_503(monkeypatch):
    faux = FauxClient([503, 503])                   # 2 pannes, puis succès
    monkeypatch.setattr(pa, "_get_client", lambda: faux)
    monkeypatch.setattr(pa.time, "sleep", lambda s: None)   # pas d'attente réelle
    assert pa.llm("prompt") == BON
    assert faux.appels == 3


def test_llm_ne_reessaie_pas_une_erreur_definitive(monkeypatch):
    faux = FauxClient([400])                        # 400 = requête invalide : inutile de réessayer
    monkeypatch.setattr(pa, "_get_client", lambda: faux)
    monkeypatch.setattr(pa.time, "sleep", lambda s: None)
    with pytest.raises(FausseErreurApi):
        pa.llm("prompt")
    assert faux.appels == 1


def test_llm_abandonne_si_503_persistant(monkeypatch):
    faux = FauxClient([503] * 10)
    monkeypatch.setattr(pa, "_get_client", lambda: faux)
    monkeypatch.setattr(pa.time, "sleep", lambda s: None)
    with pytest.raises(FausseErreurApi):
        pa.llm("prompt")
    assert faux.appels == pa.MAX_TENTATIVES_API