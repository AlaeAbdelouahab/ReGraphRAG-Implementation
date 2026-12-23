"""Tests de M3 (src/perspectives_answer.py).

Aucun appel réel : ni Gemini, ni sentence-transformers, ni M2.
Lancer depuis la racine du projet :
    python -m pytest tests/test_perspectives_answer.py -v
"""
import inspect
import json
import sys
import types
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.perspectives_answer as pa  # noqa: E402
from src.contracts import EDGE_ORIGINAL, EDGE_BRIDGE  # noqa: E402


# --------------------------------------------------------------------------
# Outils de test
# --------------------------------------------------------------------------
def fake_embed(textes):
    """Embedding factice en 2D : 'icmp' -> axe x, 'wifi' -> axe y, sinon diagonale."""
    vecteurs = []
    for t in textes:
        t = t.lower()
        if "icmp" in t:
            vecteurs.append([1.0, 0.0])
        elif "wifi" in t:
            vecteurs.append([0.0, 1.0])
        else:
            vecteurs.append([0.7, 0.7])
    return np.array(vecteurs, dtype=np.float32)


def perspectives_valides():
    return {f"P{i}": [f"sous-question {i}{j} ?" for j in range(3)] for i in range(4)}


def make_graph(avec_pont=True):
    """Petit graphe réorganisé : 1 arête originale (icmp-ipv4) + 1 pont (ipv4-wifi)."""
    g = nx.Graph()
    g.add_node("icmp", name="icmp", description="Control protocol")
    g.add_node("ipv4", name="ipv4", description="Internet protocol")
    g.add_node("wifi", name="wifi", description="Wireless network")
    g.add_edge("icmp", "ipv4", weight=1, edge_type=EDGE_ORIGINAL,
               relations=[{"source": "icmp", "relation": "runs_over",
                           "target": "ipv4", "source_ids": ["doc1"]}])
    if avec_pont:
        g.add_edge("ipv4", "wifi", relation="semantically_related_to",
                   edge_type=EDGE_BRIDGE, similarity=0.3,
                   description="Internet protocol Wireless network", source_ids=[])
    return g


def mk(sujet, predicat, objet, perspective="P1", edge_type=EDGE_ORIGINAL,
       sources=None, score=None, desc_s="", desc_o=""):
    """Fabrique un triplet au format de _creer_triplet."""
    return {
        "subject": sujet, "predicate": predicat, "object": objet,
        "subject_id": sujet, "object_id": objet,
        "subject_description": desc_s, "object_description": desc_o,
        "description": "", "perspective": perspective, "edge_type": edge_type,
        "source_ids": list(sources or []), "score": score,
    }


class ErreurAPI(Exception):
    def __init__(self, code):
        super().__init__(f"erreur {code}")
        self.code = code


# --------------------------------------------------------------------------
# 1. Hyperparamètres
# --------------------------------------------------------------------------
def test_hyperparametres_finaux():
    assert pa.M_PERSPECTIVES == 4
    assert pa.N_SOUS_QUESTIONS == 3
    assert pa.K_RECUPERATION == 15


def test_k_par_defaut_transmis_a_m2(monkeypatch):
    recu = {}
    faux_m2 = types.ModuleType("src.retrieval_reorg")

    def process_all_perspectives(perspectives, k=5):
        recu["k"] = k
        return {}

    faux_m2.process_all_perspectives = process_all_perspectives
    monkeypatch.setitem(sys.modules, "src.retrieval_reorg", faux_m2)

    pa.recuperer_graphes({"P": ["q"]})
    assert recu["k"] == 15            # et non le k=5 par défaut de M2

    pa.recuperer_graphes({"P": ["q"]}, k=7)
    assert recu["k"] == 7


def test_une_seule_implementation_sans_variantes():
    assert list(inspect.signature(pa.main).parameters) == ["question_id"]
    assert "avec_reranking" not in inspect.signature(pa.preparer_triplets).parameters


# --------------------------------------------------------------------------
# 2. Validation et génération des perspectives
# --------------------------------------------------------------------------
def test_valider_perspectives_ok():
    p = perspectives_valides()
    assert pa.valider_perspectives(p) == p


def test_valider_mauvais_nombre_de_perspectives():
    p = perspectives_valides()
    del p["P3"]
    with pytest.raises(ValueError, match="exactement 4"):
        pa.valider_perspectives(p)


def test_valider_mauvais_nombre_de_sous_questions():
    p = perspectives_valides()
    p["P0"] = p["P0"][:2]
    with pytest.raises(ValueError, match="exactement 3"):
        pa.valider_perspectives(p)


def test_valider_nom_reserve_across_all():
    p = perspectives_valides()
    p[pa.ACROSS_ALL] = p.pop("P0")
    with pytest.raises(ValueError, match="réservé"):
        pa.valider_perspectives(p)


def test_valider_sous_question_vide():
    p = perspectives_valides()
    p["P0"][1] = "   "
    with pytest.raises(ValueError):
        pa.valider_perspectives(p)


@pytest.mark.parametrize("mauvais", [None, [], "texte", {}])
def test_valider_type_invalide(mauvais):
    with pytest.raises(ValueError):
        pa.valider_perspectives(mauvais)


def test_generer_perspectives_ok(monkeypatch):
    p = perspectives_valides()
    monkeypatch.setattr(pa, "llm", lambda prompt, json_mode=True:
                        {"reasoning": "x", "perspectives": p})
    assert pa.generer_perspectives("Question ?") == p


def test_generer_perspectives_reessaie_apres_reponse_invalide(monkeypatch):
    p = perspectives_valides()
    reponses = iter([{"perspectives": {}}, {"reasoning": "pas de champ"},
                     {"reasoning": "x", "perspectives": p}])
    monkeypatch.setattr(pa, "llm", lambda *a, **k: next(reponses))
    assert pa.generer_perspectives("Question ?") == p


def test_generer_perspectives_echec_apres_essais(monkeypatch):
    monkeypatch.setattr(pa, "llm", lambda *a, **k: {"perspectives": {}})
    with pytest.raises(RuntimeError, match="invalides"):
        pa.generer_perspectives("Question ?", essais=2)


def test_prompt_perspectives_contient_m_et_n(monkeypatch):
    vus = []
    p = perspectives_valides()

    def faux_llm(prompt, json_mode=True):
        vus.append(prompt)
        return {"perspectives": p}

    monkeypatch.setattr(pa, "llm", faux_llm)
    pa.generer_perspectives("How does ICMP work?")
    assert "exactly 4 distinct PERSPECTIVES" in vus[0]
    assert "exactly 3" in vus[0]
    assert "How does ICMP work?" in vus[0]


def test_charger_perspectives_utilise_le_cache(tmp_path, monkeypatch):
    p = perspectives_valides()
    monkeypatch.setattr(pa, "DOSSIER_PERSPECTIVES", tmp_path)
    (tmp_path / "perspectives_q1.json").write_text(json.dumps(p), encoding="utf-8")
    monkeypatch.setattr(pa, "charger_question", lambda qid: "Q ?")
    monkeypatch.setattr(pa, "generer_perspectives",
                        lambda q: pytest.fail("ne doit pas régénérer"))
    assert pa.charger_perspectives("q1") == p


def test_charger_perspectives_regenere_si_obsolete(tmp_path, monkeypatch):
    p = perspectives_valides()
    monkeypatch.setattr(pa, "DOSSIER_PERSPECTIVES", tmp_path)
    obsolete = {k: v for k, v in list(p.items())[:3]}      # 3 perspectives au lieu de 4
    (tmp_path / "perspectives_q1.json").write_text(json.dumps(obsolete), encoding="utf-8")
    monkeypatch.setattr(pa, "charger_question", lambda qid: "Q ?")
    monkeypatch.setattr(pa, "generer_perspectives", lambda q: p)

    assert pa.charger_perspectives("q1") == p
    assert json.loads((tmp_path / "perspectives_q1.json").read_text(encoding="utf-8")) == p


# --------------------------------------------------------------------------
# 3. Graphes -> triplets
# --------------------------------------------------------------------------
def test_triplets_originaux_et_pont():
    triplets = pa.graphe_vers_triplets(make_graph(), "P1")
    assert len(triplets) == 2

    orig = next(t for t in triplets if t["edge_type"] == EDGE_ORIGINAL)
    assert (orig["subject"], orig["predicate"], orig["object"]) == ("icmp", "runs_over", "ipv4")
    assert orig["source_ids"] == ["doc1"]
    assert orig["perspective"] == "P1"
    assert orig["score"] is None
    assert orig["subject_description"] == "Control protocol"

    pont = next(t for t in triplets if t["edge_type"] == EDGE_BRIDGE)
    assert {pont["subject_id"], pont["object_id"]} == {"ipv4", "wifi"}
    assert pont["source_ids"] == []            # un pont n'a jamais de preuve documentaire
    assert pont["description"]


def test_arete_originale_avec_deux_relations_donne_deux_triplets():
    g = make_graph(avec_pont=False)
    g["icmp"]["ipv4"]["relations"].append(
        {"source": "ipv4", "relation": "carries", "target": "icmp", "source_ids": ["doc2"]})
    triplets = pa.graphe_vers_triplets(g, "P1")
    assert len(triplets) == 2
    assert {(t["subject"], t["object"]) for t in triplets} == {("icmp", "ipv4"), ("ipv4", "icmp")}


def test_arete_originale_sans_relations_leve_une_erreur():
    g = make_graph(avec_pont=False)
    g.add_edge("icmp", "wifi", edge_type=EDGE_ORIGINAL, weight=1)
    with pytest.raises(ValueError, match="relations"):
        pa.graphe_vers_triplets(g, "P1")


def test_edge_type_inconnu_leve_une_erreur():
    g = make_graph(avec_pont=False)
    g.add_edge("icmp", "wifi", edge_type="inconnu")
    with pytest.raises(ValueError, match="edge_type inconnu"):
        pa.graphe_vers_triplets(g, "P1")


def test_resumer_graphe():
    assert pa.resumer_graphe(make_graph()) == {
        "noeuds": 3, "aretes": 2, "aretes_originales": 1,
        "ponts_semantiques": 1, "composantes": 1,
    }


# --------------------------------------------------------------------------
# 4. Reranking
# --------------------------------------------------------------------------
def test_texte_triplet():
    t = mk("a_b", "runs_over", "c", desc_s="desc A")
    texte = pa.texte_triplet(t)
    assert texte == "a_b (desc A). Relation : runs over. c."


def test_scorer_triplets_cosinus():
    triplets = [mk("icmp", "uses", "ipv4"), mk("wifi", "uses", "mesh"),
                mk("autre", "uses", "chose")]
    scores = pa.scorer_triplets(triplets, "How does ICMP work?", embed_fn=fake_embed)
    assert scores[0]["score"] == pytest.approx(1.0)
    assert scores[1]["score"] == pytest.approx(0.0)
    assert scores[2]["score"] == pytest.approx(0.7071, abs=1e-3)
    assert all(t["score"] is None for t in triplets)     # entrée non modifiée


def test_scorer_triplets_liste_vide():
    assert pa.scorer_triplets([], "Q ?", embed_fn=fake_embed) == []


def test_scorer_triplets_dimensions_incompatibles():
    appels = []

    def mauvais_embed(textes):
        appels.append(1)
        return np.ones((len(textes), 3 if len(appels) == 1 else 2), dtype=np.float32)

    with pytest.raises(ValueError, match="incompatibles"):
        pa.scorer_triplets([mk("a", "r", "b")], "Q ?", embed_fn=mauvais_embed)


def test_scorer_triplets_embedding_non_2d():
    with pytest.raises(ValueError, match="2D"):
        pa.scorer_triplets([mk("a", "r", "b")], "Q ?",
                           embed_fn=lambda textes: np.ones(len(textes), dtype=np.float32))


# --------------------------------------------------------------------------
# 5. Déduplication [Across all]
# --------------------------------------------------------------------------
def test_dedup_triplet_commun_devient_across_all():
    a = mk("icmp", "uses", "ipv4", perspective="P1", sources=["d1"], score=0.2)
    b = mk("icmp", "uses", "ipv4", perspective="P2", sources=["d2", "d1"], score=0.9)
    res = pa.dedupliquer([a, b])
    assert len(res) == 1
    assert res[0]["perspective"] == pa.ACROSS_ALL
    assert res[0]["score"] == 0.9                       # meilleur score conservé
    assert res[0]["source_ids"] == ["d1", "d2"]         # sources fusionnées sans doublon


def test_dedup_meme_perspective_reste_dans_sa_perspective():
    a = mk("icmp", "uses", "ipv4", perspective="P1", score=0.2)
    b = mk("icmp", "uses", "ipv4", perspective="P1", score=0.5)
    res = pa.dedupliquer([a, b])
    assert len(res) == 1 and res[0]["perspective"] == "P1" and res[0]["score"] == 0.5


def test_dedup_ne_fusionne_pas_les_directions_opposees():
    a = mk("icmp", "uses", "ipv4", perspective="P1")
    b = mk("ipv4", "uses", "icmp", perspective="P2")
    assert len(pa.dedupliquer([a, b])) == 2


def test_dedup_ne_fusionne_pas_deux_entites_de_meme_nom():
    a = mk("packet", "uses", "ipv4", perspective="P1")
    b = mk("packet", "uses", "ipv4", perspective="P2")
    b["subject_id"] = "packet_2"                        # autre entité, même nom
    assert len(pa.dedupliquer([a, b])) == 2


def test_dedup_ne_fusionne_pas_fait_et_pont():
    a = mk("ipv4", "related", "wifi", perspective="P1", edge_type=EDGE_ORIGINAL)
    b = mk("ipv4", "related", "wifi", perspective="P2", edge_type=EDGE_BRIDGE)
    assert len(pa.dedupliquer([a, b])) == 2


def test_preparer_triplets_toujours_score_trie_et_sans_perte():
    triplets = [mk("wifi", "uses", "mesh"), mk("icmp", "uses", "ipv4"),
                mk("autre", "uses", "chose")]
    res = pa.preparer_triplets(triplets, "How does ICMP work?", embed_fn=fake_embed)
    assert len(res) == 3                                 # aucun triplet supprimé
    assert all(t["score"] is not None for t in res)     # reranking toujours appliqué
    scores = [t["score"] for t in res]
    assert scores == sorted(scores, reverse=True)
    assert res[0]["subject"] == "icmp"


# --------------------------------------------------------------------------
# 6. Prompt
# --------------------------------------------------------------------------
def test_prompt_contient_question_perspectives_et_hypotheses():
    retenus = [
        mk("icmp", "runs_over", "ipv4", perspective="P1", sources=["doc1", "doc2"]),
        mk("ipv4", "semantically_related_to", "wifi", perspective="P2",
           edge_type=EDGE_BRIDGE),
        mk("icmp", "uses", "ipv4", perspective=pa.ACROSS_ALL, sources=["doc3"]),
    ]
    prompt = pa.construire_prompt("Ma question ?", retenus)
    assert "Ma question ?" in prompt
    assert "[P1]:" in prompt and "[P2]:" in prompt and "[Across all]:" in prompt
    assert prompt.count("hypothesis, not document-verified") == 1   # seul le pont
    assert "[sources: doc1, doc2]" in prompt
    assert "[sources: doc3]" in prompt
    assert prompt.count("[sources:") == 2                           # jamais sur un pont


def test_prompt_sans_triplets():
    assert "(No relevant triplets retrieved.)" in pa.construire_prompt("Q ?", [])


# --------------------------------------------------------------------------
# 7. Appel au LLM
# --------------------------------------------------------------------------
def test_sans_balises():
    assert pa._sans_balises('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert pa._sans_balises('{"a": 1}') == '{"a": 1}'


def test_transitoire():
    assert pa._transitoire(ErreurAPI(429))
    assert pa._transitoire(ErreurAPI(503))
    assert pa._transitoire(TimeoutError())
    assert not pa._transitoire(ErreurAPI(400))
    assert not pa._transitoire(ValueError("autre"))


def faux_client(gestionnaire):
    return types.SimpleNamespace(
        models=types.SimpleNamespace(generate_content=gestionnaire))


def test_llm_json(monkeypatch):
    monkeypatch.setattr(pa, "_get_client", lambda: faux_client(
        lambda model, contents, config: types.SimpleNamespace(
            text='```json\n{"x": 1}\n```')))
    assert pa.llm("prompt") == {"x": 1}


def test_llm_texte_brut(monkeypatch):
    monkeypatch.setattr(pa, "_get_client", lambda: faux_client(
        lambda model, contents, config: types.SimpleNamespace(text="  réponse  ")))
    assert pa.llm("prompt", json_mode=False) == "réponse"


def test_llm_modele_suivant_si_erreur_non_transitoire(monkeypatch):
    monkeypatch.setattr(pa, "MODELES_LLM", ["mauvais", "bon"])

    def gestionnaire(model, contents, config):
        if model == "mauvais":
            raise ErreurAPI(404)
        return types.SimpleNamespace(text='{"ok": true}')

    monkeypatch.setattr(pa, "_get_client", lambda: faux_client(gestionnaire))
    assert pa.llm("prompt") == {"ok": True}


def test_llm_reessaie_si_erreur_transitoire(monkeypatch):
    monkeypatch.setattr(pa.time, "sleep", lambda s: None)
    appels = []

    def gestionnaire(model, contents, config):
        appels.append(1)
        if len(appels) < 3:
            raise ErreurAPI(503)
        return types.SimpleNamespace(text='{"ok": true}')

    monkeypatch.setattr(pa, "_get_client", lambda: faux_client(gestionnaire))
    assert pa.llm("prompt") == {"ok": True}
    assert len(appels) == 3


def test_llm_tous_les_modeles_echouent(monkeypatch):
    monkeypatch.setattr(pa, "MODELES_LLM", ["m1", "m2"])

    def gestionnaire(model, contents, config):
        raise ErreurAPI(404)

    monkeypatch.setattr(pa, "_get_client", lambda: faux_client(gestionnaire))
    with pytest.raises(RuntimeError, match="Tous les modèles ont échoué"):
        pa.llm("prompt")


def test_llm_reponse_vide(monkeypatch):
    monkeypatch.setattr(pa, "_get_client", lambda: faux_client(
        lambda model, contents, config: types.SimpleNamespace(text="")))
    with pytest.raises(ValueError, match="vide"):
        pa.llm("prompt")


# --------------------------------------------------------------------------
# 8. Intégration : main() de bout en bout (M2, LLM et embedding simulés)
# --------------------------------------------------------------------------
@pytest.fixture
def environnement(tmp_path, monkeypatch):
    dossiers = {
        "resumes": tmp_path / "resumes", "triplets": tmp_path / "triplets",
        "prompts": tmp_path / "prompts", "reponses": tmp_path / "reponses",
    }
    monkeypatch.setattr(pa, "DOSSIER_RESUMES", dossiers["resumes"])
    monkeypatch.setattr(pa, "DOSSIER_TRIPLETS", dossiers["triplets"])
    monkeypatch.setattr(pa, "DOSSIER_PROMPTS", dossiers["prompts"])
    monkeypatch.setattr(pa, "DOSSIER_REPONSES", dossiers["reponses"])

    monkeypatch.setattr(pa, "charger_question", lambda qid: "How does ICMP work?")
    monkeypatch.setattr(pa, "charger_perspectives", lambda qid: perspectives_valides())
    monkeypatch.setattr(pa, "recuperer_graphes",
                        lambda perspectives, k=pa.K_RECUPERATION:
                        {"P1": make_graph(), "P2": make_graph()})
    monkeypatch.setattr(pa, "visualiser_graphes",
                        lambda graphes, question, qid: ["fig.png"] * len(graphes))
    monkeypatch.setattr(pa, "embed", fake_embed)
    monkeypatch.setattr(pa, "repondre", lambda q, r, response_type="x": "Réponse test")
    return dossiers


def test_main_pipeline_complet(environnement):
    pa.main("q1")

    d = environnement
    assert (d["resumes"] / "resume_graphes_q1.json").exists()
    assert (d["triplets"] / "triplets_q1_brut.json").exists()
    assert (d["triplets"] / "triplets_q1.json").exists()
    assert (d["prompts"] / "prompt_q1.txt").exists()
    assert (d["reponses"] / "reponse_q1.json").exists()

    brut = json.loads((d["triplets"] / "triplets_q1_brut.json").read_text(encoding="utf-8"))
    assert len(brut) == 4                         # 2 triplets x 2 perspectives

    retenus = json.loads((d["triplets"] / "triplets_q1.json").read_text(encoding="utf-8"))
    assert len(retenus) == 2                      # dédupliqués
    assert all(t["perspective"] == pa.ACROSS_ALL for t in retenus)
    assert all(t["score"] is not None for t in retenus)      # reranking appliqué
    assert retenus[0]["score"] >= retenus[1]["score"]

    prompt = (d["prompts"] / "prompt_q1.txt").read_text(encoding="utf-8")
    assert "[Across all]:" in prompt and "How does ICMP work?" in prompt

    reponse = json.loads((d["reponses"] / "reponse_q1.json").read_text(encoding="utf-8"))
    assert reponse["mode"] == "complet"
    assert reponse["answer"] == "Réponse test"
    assert reponse["n_triplets"] == 2
    assert "variante" not in reponse


def test_main_mode_degrade_si_llm_indisponible(environnement, monkeypatch):
    def en_panne(q, r, response_type="x"):
        raise RuntimeError("LLM indisponible")

    monkeypatch.setattr(pa, "repondre", en_panne)
    pa.main("q1")

    d = environnement
    reponse = json.loads((d["reponses"] / "reponse_q1.json").read_text(encoding="utf-8"))
    assert reponse["mode"] == "degrade"
    assert reponse["answer"] == ""
    assert (d["prompts"] / "prompt_q1.txt").exists()     # le contexte reste sauvegardé


def test_main_question_vide(environnement, monkeypatch):
    monkeypatch.setattr(pa, "charger_question", lambda qid: "   ")
    with pytest.raises(ValueError, match="vide"):
        pa.main("q1")