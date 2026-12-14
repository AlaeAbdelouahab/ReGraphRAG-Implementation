"""Tests M1 : cas mini verifiable a la main, sans reseau ni modele telecharge."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import corpus_graph as cg

DOCS = [{"doc_id": d, "text": "x", "source": "s"} for d in ("d1", "d2", "d3")]
TRIPLETS = [
    {"head": "BERT", "relation": "trained_on", "tail": "BooksCorpus", "doc_id": "d1"},
    {"head": "Large Language Model", "relation": "uses", "tail": "Transformer", "doc_id": "d1"},
    {"head": "LLM", "relation": "evaluated_on", "tail": "MMLU", "doc_id": "d2"},       # meme entite (alias)
    {"head": "Dijkstra", "relation": "solves", "tail": "Shortest Path", "doc_id": "d3"},  # ilot separe
]


def fake_encoder(texts):
    return np.array([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=16)
                     for t in texts])


def build():
    nodes, edges = cg.extract_entities_relations(DOCS, TRIPLETS, {"large language model": "LLM"})
    return nodes, edges, cg.build_graph(nodes, edges)


def test_alias_dedup_and_provenance():
    nodes, edges, _ = build()
    assert len({n["node_id"] for n in nodes}) == len(nodes) == 7
    llm = next(n for n in nodes if n["node_id"] == "llm")
    assert sorted(llm["source_ids"]) == ["d1", "d2"]
    ids = {n["node_id"] for n in nodes}
    assert all(e["source"] in ids and e["target"] in ids and e["source_ids"] for e in edges)


def test_graph_is_fragmented():
    _, _, G = build()
    assert cg.report(G, 3, out_dir=Path("/tmp/m1_report"))["components"] == 3


def test_embeddings_save_and_reload(tmp_path):
    nodes, edges, G = build()
    emb = cg.embed_nodes(nodes, fake_encoder)
    assert emb.shape == (7, 16) and not np.isnan(emb).any()
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    cg.save_graph(nodes, edges, emb, out_dir=tmp_path)
    G2, emb2, index = cg.load_graph_and_embeddings(tmp_path)
    assert set(G2.nodes) == set(G.nodes) and np.array_equal(emb, emb2)
    assert all(nodes[i]["node_id"] == nid for nid, i in index.items())
    meta = json.loads((tmp_path / "graph_meta.json").read_text(encoding="utf-8"))
    assert meta["node_ids"] == [n["node_id"] for n in nodes] and emb2.shape[0] == len(meta["node_ids"])


def test_prepare_keeps_prose_only(tmp_path):
    prose = " ".join(["When a packet is larger than the MTU the kernel does IPv4 fragmentation and ICMP reports it."] * 6)
    code = "struct iphdr { __u8 ihl; } ; if (x == 1) { y = *p; } " * 30
    glossary = "\n\n".join(["ACL\u2014Asynchronous Link protocol used by Bluetooth devices."] * 20)
    index = "\n\n".join(["ICMP protocol", "icmp_send() method", "fragmentation", "header"] * 20)
    toc = "Thanks to the reviewers who helped with this text over the years of work. " * 4 + \
          "\n\n" + "\n\n".join(f"Chapter {i}: Netlink Sockets {i * 10}" for i in range(30))   # remerciements + table des matieres
    ctx = "\n\n".join([code, prose, glossary, index, toc, prose])
    f = tmp_path / "cs.jsonl"
    f.write_text(json.dumps({"input": "Q?", "answers": ["a"], "context": ctx}), encoding="utf-8")
    docs = cg.load_documents(f, keywords=["MTU", "ICMP"], n=5, words=40, raw_dir=tmp_path / "raw")
    assert docs and all("fragmentation" in d["text"] and "struct" not in d["text"] for d in docs)
    assert not any("ACL" in d["text"] or "Chapter" in d["text"] for d in docs)


def test_unknown_doc_id_is_rejected():
    bad = TRIPLETS + [{"head": "A", "relation": "r", "tail": "B", "doc_id": "d9"}]
    try:
        cg.extract_entities_relations(DOCS, bad)
        assert False, "un doc_id inconnu doit lever une erreur"
    except ValueError as e:
        assert "d9" in str(e)

def test_build_graph_garde_toutes_les_relations_orientees_d_une_paire():
    nodes = [{"node_id": i, "name": i, "description": i, "source_ids": ["d1"]} for i in ("a", "b")]
    e = lambda s, r, t, d: {"source": s, "relation": r, "target": t, "source_ids": [d],
                            "edge_type": "original", "weight": 1.0}
    edges = [e("a", "uses", "b", "d1"), e("b", "is_used_by", "a", "d2"), e("a", "part_of", "b", "d3")]
    G = cg.build_graph(nodes, edges)
    assert G.number_of_edges() == 1                       # topologie inchangée : une paire = une arête
    attrs = G.edges["a", "b"]
    assert [(r["source"], r["relation"], r["target"]) for r in attrs["relations"]] == [
        ("a", "uses", "b"), ("b", "is_used_by", "a"), ("a", "part_of", "b")]
    assert attrs["relation"] == "uses" and attrs["weight"] == 1.0   # champs d'avant inchangés (Dijkstra)
    assert attrs["source_ids"] == ["d1", "d2", "d3"]
