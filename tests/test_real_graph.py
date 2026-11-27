"""Verifie les vrais fichiers de data/processed/ (a lancer apres `build`)."""
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import corpus_graph as cg


def test_real_graph_files_are_consistent():
    if not (cg.PROC / "embeddings.npy").exists():
        pytest.skip("data/processed/embeddings.npy absent : lance d'abord build")
    G, emb, index = cg.load_graph_and_embeddings(cg.PROC)
    read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    nodes, edges = read(cg.PROC / "nodes.json"), read(cg.PROC / "edges.json")
    doc_ids = {d["doc_id"] for d in read(cg.RAW / "documents.json")}
    ids = [n["node_id"] for n in nodes]

    assert len(set(ids)) == len(ids), "node_id dupliques"
    assert emb.shape[0] == len(nodes) and not np.isnan(emb).any()
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-4), "embeddings non normalises"
    assert all(e["source"] in index and e["target"] in index for e in edges), "arete vers un noeud inconnu"
    assert all(n["source_ids"] and set(n["source_ids"]) <= doc_ids for n in nodes), "noeud sans provenance valide"
    assert all(e["source_ids"] and set(e["source_ids"]) <= doc_ids for e in edges), "arete sans provenance valide"
    assert all(n["description"].strip() for n in nodes), "description vide"
    assert nx.number_connected_components(G) >= 2, "le graphe doit etre fragmente (au moins 2 composantes)"