"""Tests de src/perspectives_answer.py : aucun réseau, aucun modèle, aucun LLM."""
import csv
import json
import os
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import perspectives_answer as pa  # noqa: E402


def faux_embed(textes):
    """Vecteurs de norme 1 : 'arp' -> proche de la question, 'icmp' -> moyen, reste -> loin."""
    vecteurs = []
    for t in textes:
        t = t.lower()
        if "arp" in t:
            vecteurs.append([1.0, 0.0])
        elif "icmp" in t:
            vecteurs.append([0.6, 0.8])
        else:
            vecteurs.append([0.0, 1.0])
    return np.array(vecteurs)


def triplet(sujet, pred, objet, perspective="P1", edge_type="original", sources=("d1",)):
    return {"subject": sujet, "predicate": pred, "object": objet,
            "subject_id": sujet.lower(), "object_id": objet.lower(),
            "subject_description": "", "object_description": "", "description": "",
            "perspective": perspective, "edge_type": edge_type,
            "source_ids": list(sources), "score": None}


def perspectives_valides():
    return {f"Perspective {i}": [f"question {i}.{j}" for j in range(3)] for i in range(4)}


# ---- Perspectives (article §4.1 : m=4, n=3) --------------------------------
def test_perspectives_valides_acceptees():
    assert pa.valider_perspectives(perspectives_valides())


def test_perspectives_refuse_mauvais_nombre_de_perspectives():
    p = perspectives_valides()
    p.pop("Perspective 3")
    with pytest.raises(ValueError):
        pa.valider_perspectives(p)


def test_perspectives_refuse_mauvais_nombre_de_sous_questions():
    p = perspectives_valides()
    p["Perspective 0"] = p["Perspective 0"][:2]
    with pytest.raises(ValueError):
        pa.valider_perspectives(p)


def test_extraire_perspectives_format_annexe_a2():
    brut = {cle: {f"Titre {i}": [f"a{i}", f"b{i}", f"c{i}"]}
            for i, cle in enumerate(pa.CLES_PERSPECTIVES)}
    resultat = pa.extraire_perspectives(brut)
    assert list(resultat) == ["Titre 0", "Titre 1", "Titre 2", "Titre 3"]
    assert resultat["Titre 2"] == ["a2", "b2", "c2"]


def test_extraire_perspectives_refuse_mauvaises_cles():
    with pytest.raises(ValueError):
        pa.extraire_perspectives({"x": {"T": ["a", "b", "c"]}})


# ---- Triplets (faits et ponts) ---------------------------------------------
def graphe_exemple():
    g = nx.Graph()
    g.add_node("a", name="A", description="desc a")
    g.add_node("b", name="B", description="desc b")
    g.add_node("c", name="C", description="desc c")
    g.add_edge("a", "b", edge_type="original", relation="r1", source_ids=["d1", "d2"],
               weight=1.0,
               relations=[{"source": "b", "relation": "r2", "target": "a", "source_ids": ["d2"]},
                          {"source": "a", "relation": "r1", "target": "b", "source_ids": ["d1"]}])
    g.add_edge("a", "c", edge_type="semantic_bridge", relation="semantically_related_to",
               similarity=0.8, description="desc a. desc c", source_ids=[])
    return g


def test_une_arete_donne_un_triplet_par_relation_orientee():
    triplets = pa.graphe_vers_triplets(graphe_exemple(), "P1")
    faits = [t for t in triplets if t["edge_type"] == "original"]
    assert len(faits) == 2
    r2 = next(t for t in faits if t["predicate"] == "r2")
    assert (r2["subject_id"], r2["object_id"]) == ("b", "a")      # sens conservé
    assert r2["source_ids"] == ["d2"]                              # provenance conservée


def test_pont_semantique_annote_sans_source():
    triplets = pa.graphe_vers_triplets(graphe_exemple(), "P1")
    ponts = [t for t in triplets if t["edge_type"] == "semantic_bridge"]
    assert len(ponts) == 1
    assert ponts[0]["source_ids"] == []


def test_arete_originale_sans_relations_leve_une_erreur():
    g = nx.Graph()
    g.add_node("a", name="A")
    g.add_node("b", name="B")
    g.add_edge("a", "b", edge_type="original", relation="r", source_ids=["d1"])
    with pytest.raises(ValueError):
        pa.graphe_vers_triplets(g, "P1")


# ---- Reranking (article §4.3) et regroupement (§4.4) -----------------------
def test_aucun_triplet_supprime_et_tri_decroissant():
    ts = [triplet("Other", "rel", "Thing"), triplet("ICMP", "uses", "X"),
          triplet("ARP", "handles", "Y")]
    groupes = pa.preparer_contexte(ts, "arp question", embed_fn=faux_embed)
    scores = [t["score"] for t in groupes["P1"]]
    assert len(scores) == 3
    assert scores == sorted(scores, reverse=True)
    assert groupes["P1"][0]["subject"] == "ARP"


def test_variante_sans_tri_garde_l_ordre_du_graphe():
    ts = [triplet("Other", "rel", "Thing"), triplet("ICMP", "uses", "X"),
          triplet("ARP", "handles", "Y")]
    groupes = pa.preparer_contexte(ts, "arp question", trier=False, embed_fn=faux_embed)
    assert [t["subject"] for t in groupes["P1"]] == ["Other", "ICMP", "ARP"]


def test_meme_question_originale_pour_tous_les_triplets():          # test 16 du guide
    appels = []

    def espion(textes):
        appels.append(list(textes))
        return faux_embed(textes)

    ts = [triplet("ARP", "handles", "Y", "P1"), triplet("ICMP", "uses", "X", "P2")]
    pa.preparer_contexte(ts, "question originale arp", embed_fn=espion)
    assert appels.count(["question originale arp"]) == 1
    assert len(appels[0]) == 2                                      # tous notés en un coup


def test_doublon_entre_perspectives_va_sous_across_all():            # test 17 du guide
    t1 = triplet("ARP", "handles", "Nd", "P1")
    t2 = triplet("ARP", "handles", "Nd", "P2")
    t3 = triplet("ICMP", "uses", "X", "P2")
    groupes = pa.regrouper([t1, t2, t3])
    assert list(groupes)[0] == pa.ACROSS_ALL
    assert len(groupes[pa.ACROSS_ALL]) == 1
    assert groupes["P2"] == [t3]
    assert "P1" not in groupes


# ---- Prompt (article §4.4) et ponts sémantiques ----------------------------
def test_fait_cite_sa_source_et_suit_le_format_de_l_article():
    fait = triplet("ARP", "relies_on", "Broadcast", sources=("d8",))
    phrase = pa.phrase_contexte(fait)
    assert phrase.startswith("[P1]: <ARP> is connected to <Broadcast> with relies on relation.")
    assert "[source: d8]" in phrase


def test_pont_jamais_presente_comme_un_fait():                      # test 18 du guide
    pont = triplet("IGMP", "semantically_related_to", "Daemon",
                   edge_type="semantic_bridge", sources=())
    phrase = pa.phrase_contexte(pont)
    assert "not a verified fact" in phrase
    assert "[source:" not in phrase


def test_prompt_complet_sans_placeholder_restant():
    groupes = {"P1": [triplet("ARP", "handles", "Y")]}
    prompt = pa.construire_prompt("Ma question ?", groupes)
    assert "Ma question ?" in prompt
    assert "<ARP> is connected to <Y>" in prompt
    for reste in ("{query}", "{context_data}", "{history}", "{response_type}"):
        assert reste not in prompt


# ---- Mode dégradé (test 19 du guide) ---------------------------------------
def test_mode_degrade_quand_l_api_est_en_panne(tmp_path, monkeypatch):
    g = nx.Graph()
    g.add_node("arp", name="ARP", description="Address Resolution Protocol")
    g.add_node("ipv4", name="IPv4", description="")
    g.add_edge("arp", "ipv4", edge_type="original", relation="is_used_in",
               source_ids=["d3"], weight=1.0,
               relations=[{"source": "arp", "relation": "is_used_in",
                           "target": "ipv4", "source_ids": ["d3"]}])

    def llm_en_panne(prompt, json_mode=True):
        raise RuntimeError("API en panne")

    monkeypatch.setattr(pa, "charger_question", lambda qid: "How does ARP work?")
    monkeypatch.setattr(pa, "charger_perspectives", lambda qid: perspectives_valides())
    monkeypatch.setattr(pa, "recuperer_graphes", lambda p, k=0: {"Perspective 0": g})
    monkeypatch.setattr(pa, "embed", faux_embed)
    monkeypatch.setattr(pa, "visualiser_graphe", lambda *a, **k: None)
    monkeypatch.setattr(pa, "llm", llm_en_panne)
    for nom in ("DOSSIER_PERSPECTIVES", "DOSSIER_RESUMES", "DOSSIER_TRIPLETS",
                "DOSSIER_PROMPTS", "DOSSIER_REPONSES", "DOSSIER_FIGURES"):
        monkeypatch.setattr(pa, nom, tmp_path / nom)
    monkeypatch.setattr(pa, "FICHIER_CSV", tmp_path / "answers.csv")

    pa.main("q9")                                                   # ne doit pas planter

    assert (tmp_path / "DOSSIER_PROMPTS" / "prompt_q9.txt").exists()
    reponse = json.loads((tmp_path / "DOSSIER_REPONSES" / "reponse_q9.json")
                         .read_text(encoding="utf-8"))
    assert reponse["mode"] == "degrade"
    with open(tmp_path / "answers.csv", encoding="utf-8") as f:
        lignes = list(csv.DictReader(f))
    assert len(lignes) == 1 and lignes[0]["mode"] == "degrade"
    assert "ARP" in lignes[0]["contexte"]


# ---- Test 15 du guide : JSON de perspectives accepté par M2 (lent) ----------
@pytest.mark.skipif(not os.getenv("RUN_INTEGRATION"),
                    reason="test lent : RUN_INTEGRATION=1 pour le lancer")
def test_perspectives_acceptees_par_m2():
    from src.retrieval_reorg import process_all_perspectives
    perspectives = perspectives_valides()
    graphes = process_all_perspectives(perspectives, k=3)
    assert set(graphes) == set(perspectives)