"""Tests de src/perspectives_answer.py (M3). Aucun appel réseau : le LLM est simulé."""
import json
import sys
from pathlib import Path

import networkx as nx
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


# --- Des perspectives aux graphes (M2 est simulé : pas de modèle à charger) ---
def test_resumer_graphe_compte_ponts_et_composantes():
    g = nx.Graph()
    g.add_edge("a", "b", edge_type="original")
    g.add_edge("b", "c", edge_type="semantic_bridge")
    g.add_node("isole")                                  # une 2e composante connexe
    assert pa.resumer_graphe(g) == {
        "noeuds": 4,
        "aretes": 2,
        "aretes_originales": 1,
        "ponts_semantiques": 1,
        "composantes": 2,
    }


def test_charger_perspectives_relit_le_fichier_sans_appeler_le_llm(monkeypatch, tmp_path):
    pa.sauvegarder(BON, tmp_path / "perspectives_q7.json")
    monkeypatch.setattr(pa, "DOSSIER_PERSPECTIVES", tmp_path)
    monkeypatch.setattr(pa, "llm", lambda prompt: pytest.fail("le LLM ne doit pas être appelé"))
    assert pa.charger_perspectives("q7") == BON


def test_charger_perspectives_genere_puis_sauvegarde_si_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(pa, "DOSSIER_PERSPECTIVES", tmp_path)
    monkeypatch.setattr(pa, "charger_question", lambda qid: "any question")
    monkeypatch.setattr(pa, "llm", lambda prompt: BON)
    assert pa.charger_perspectives("q8") == BON
    assert (tmp_path / "perspectives_q8.json").exists()


def test_cle_absente_leve_une_erreur_sans_reessayer(monkeypatch):
    monkeypatch.setattr(pa, "_client", None)
    monkeypatch.setattr(pa, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        pa.generer_perspectives("any question")


# --- Des graphes aux triplets ---
def _petit_graphe():
    g = nx.Graph()
    g.add_node("icmp", name="ICMP")
    g.add_node("msg", name="Error messages")
    g.add_node("ndisc", name="NDISC")
    # Arête ajoutée dans l'ordre inverse du sens réel (msg, icmp) : networkx ne retient pas le sens
    g.add_edge("msg", "icmp", relation="sends", edge_type="original", source_ids=["d2"])
    g.add_edge("icmp", "ndisc", relation="semantically_related_to",
               edge_type="semantic_bridge", source_ids=[])
    return g


def test_triplet_original_remis_dans_le_bon_sens():
    sens = {frozenset(("icmp", "msg")): ("icmp", "msg")}      # sens réel : icmp -> msg
    triplets = pa.graphe_vers_triplets(_petit_graphe(), "P1", sens)
    fait = next(t for t in triplets if t["edge_type"] == "original")
    assert (fait["subject"], fait["predicate"], fait["object"]) == ("ICMP", "sends", "Error messages")
    assert fait["source_ids"] == ["d2"] and fait["perspective"] == "P1" and fait["score"] is None


def test_pont_semantique_garde_sans_provenance():
    triplets = pa.graphe_vers_triplets(_petit_graphe(), "P1", {})
    pont = next(t for t in triplets if t["edge_type"] == "semantic_bridge")
    assert pont["source_ids"] == [] and pont["predicate"] == "semantically_related_to"


def test_sens_des_triplets_identique_a_edges_json_sur_le_vrai_graphe():
    from src.corpus_graph import load_graph_and_embeddings
    G, _, _ = load_graph_and_embeddings()
    triplets = pa.graphe_vers_triplets(G, "tout")
    originaux = {(t["subject_id"], t["object_id"]) for t in triplets if t["edge_type"] == "original"}
    attendus = {(a["source"], a["target"]) for a in json.loads(pa.ARETES.read_text(encoding="utf-8"))}
    assert originaux <= attendus and len(originaux) == G.number_of_edges()