"""Tests de la construction du graphe automatique (faux encodeur, aucun reseau)."""
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import build_auto as ba
from src import corpus_graph as cg

DOCS = [{"doc_id": d, "text": "x", "source": "s"} for d in ("d5", "d6")]
T = lambda h, r, t, d: {"head": h, "relation": r, "tail": t, "doc_id": d, "head_description": "", "tail_description": ""}
TRIPLETS = [T("NF_HOOK()", "invokes", "netfilter hook", "d5"), T("nf_register_hook()", "registers", "netfilter hooks", "d5"),
            T("nf_register_hooks()", "registers", "netfilter hook", "d5"), T("IPsec subsystem", "uses", "ESP", "d5"),
            T("IPsec", "is_optional_in", "IPv4", "d5"), T("pimd daemon", "is_a", "routing daemon", "d6"),
            T("pimd", "handles", "multicast", "d6")]


def enc(texts):
    return np.array([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=16) for t in texts])


def test_auto_aliases_merge_plural_and_generic_words_and_extra_has_priority():
    al = ba.auto_aliases(TRIPLETS, {"pimd daemon": "pimd"})
    assert al["netfilter hooks"] == "netfilter hook"          # pluriel -> singulier (le plus frequent)
    assert al["ipsec subsystem"] == "IPsec" or al.get("ipsec") == "IPsec subsystem"   # "subsystem" est un mot generique
    assert al["pimd daemon"] == "pimd"                        # alias manuel
    assert "nf_register_hooks()" not in al                    # deux fonctions distinctes ne sont pas fusionnees


def test_build_variant_writes_separate_folder_and_merges_nodes(tmp_path):
    G, al = ba.build_variant(DOCS, TRIPLETS, tmp_path / "p", tmp_path / "r", {"pimd daemon": "pimd"}, enc)
    names = {G.nodes[n]["name"] for n in G}
    assert sum("netfilter hook" in n for n in names) == 1    # un seul noeud malgre singulier/pluriel
    assert sum(n.startswith("IPsec") for n in names) == 1 and "pimd daemon" not in names
    assert {"nf_register_hook()", "nf_register_hooks()"} <= names
    G2, emb, idx = cg.load_graph_and_embeddings(tmp_path / "p")
    assert emb.shape[0] == G2.number_of_nodes() == G.number_of_nodes()
    assert (tmp_path / "r" / "corpus_stats.csv").exists()
    s = ba.graph_stats(G2)
    assert s["relations"] == len(TRIPLETS) and s["noeuds"] == G.number_of_nodes()


def test_drop_removes_generic_entities_before_building(tmp_path):
    trip = TRIPLETS + [T("ttl", "triggers_discard_of", "packet", "d5"), T("sk_buff", "stores", "packets", "d6")]
    G, _ = ba.build_variant(DOCS, trip, tmp_path / "p", tmp_path / "r", None, enc, drop=["packet"])
    names = {G.nodes[n]["name"] for n in G}
    assert "packet" not in names and "packets" not in names and "ttl" not in names and "sk_buff" not in names
    assert ba.graph_stats(G)["relations"] == len(TRIPLETS)             # seuls les 2 triplets avec "packet" ont disparu


def test_descriptions_file_fills_empty_descriptions_only(tmp_path):
    trip = [T("routing lookup", "determines", "forwarding decision", "d5"),
            {**T("ttl", "is_member_of", "IPv4 header", "d5"), "head_description": "Field decremented at each hop."}]
    desc = {"Routing Lookup": "Lookup in the routing subsystem.", "ttl": "SHOULD NOT REPLACE"}
    G, _ = ba.build_variant(DOCS, trip, tmp_path / "p", tmp_path / "r", None, enc, descriptions=desc)
    d = {G.nodes[n]["name"]: G.nodes[n]["description"] for n in G}
    assert d["routing lookup"] == "Lookup in the routing subsystem."      # complete, meme avec une casse differente
    assert d["ttl"] == "Field decremented at each hop."                    # description existante conservee
    assert d["forwarding decision"] == "forwarding decision"               # non decrite : nom utilise