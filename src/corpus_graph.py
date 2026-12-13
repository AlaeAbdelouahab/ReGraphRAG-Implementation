"""M1 - Corpus -> triplets -> graphe -> embeddings (ReGraphRAG).

    python -m src.corpus_graph prepare --jsonl cs.jsonl --context-id bbca0f0d --keywords "MTU,ICMP,netlink"
    python -m src.corpus_graph build

Entrees (data/) : raw/documents.json, triplets_manual.json, aliases.json, descriptions.json
Sorties dans data/processed/ : nodes.json, edges.json, embeddings.npy, graph_meta.json
La ligne i de embeddings.npy correspond au noeud i de nodes.json.
"""
import argparse
import csv
import hashlib
import json
import re
import textwrap
import unicodedata
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC, RESULTS = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "results"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def slugify(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def _save(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_optional(path, default):
    return _load(path) if Path(path).exists() else default


# ---------------------------------------------------------------- 1. Corpus
def is_prose(p):
    """Garde les passages de vrai texte : pas de code, de glossaire, d'index ni de table des matieres."""
    words = p.split()
    long_paras = [q.split() for q in re.split(r"\n\s*\n", p) if len(q.split()) >= 15]
    alpha = sum(w.strip(".,;:()\"'!?-").isalpha() for w in words)
    return (len(words) >= 50 and alpha / len(words) >= 0.7                       # assez de mots
            and sum(len(q) for q in long_paras) / len(words) >= 0.8              # surtout des vrais paragraphes
            and p.count("\u2014") <= 8                                           # pas un glossaire "ACL\u2014definition"
            and sum(p.count(c) for c in "{};=*#<>") / len(words) < 0.05)         # pas du code


def load_documents(jsonl=None, context_id=None, keywords=None, n=8, words=500, raw_dir=RAW):
    """Retourne [{doc_id, text, source}] : n passages d'un livre UltraDomain.
    Si data/raw/documents.json existe, il est recharge (supprime-le pour regenerer)."""
    f = Path(raw_dir) / "documents.json"
    if f.exists():
        return _load(f)
    books = {}
    for line in open(jsonl, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            books.setdefault(hashlib.md5(r["context"].encode()).hexdigest()[:8], []).append(r)
    cid = context_id or sorted(books)[0]
    # decoupe le livre en passages d'environ `words` mots
    passages, cur = [], []
    for para in re.split(r"\n\s*\n", books[cid][0]["context"]):
        cur.append(para.strip())
        if sum(len(x.split()) for x in cur) >= words:
            passages.append("\n\n".join(cur))
            cur = []
    items = [(i, p) for i, p in enumerate(passages) if is_prose(p)]
    if keywords:  # les passages qui parlent le plus de tes mots-cles, remis dans l'ordre du livre
        kw = [k.lower() for k in keywords]
        score = lambda it: sum(k in it[1].lower() for k in kw)
        items = sorted(sorted(items, key=score, reverse=True)[:n])
    docs = [{"doc_id": f"d{k}", "text": p, "source": f"UltraDomain/cs {cid} passage={i}"}
            for k, (i, p) in enumerate(items[:n], start=1)]
    _save(f, docs)
    _save(Path(raw_dir) / "questions_candidates.json",
          [{"question": r["input"], "answers": r["answers"]} for r in books[cid]])
    return docs


# ---------------------------------------------------------------- 2. Entites et relations
PROMPT = """Extract the key entities and the relations explicitly stated in this computer science text.
Max 15 entities and 20 relations. Short canonical names. Relation = short snake_case verb (uses, part_of, trained_on).
Answer with JSON only: {{"entities":[{{"name":"...","description":"one sentence"}}],
"relations":[{{"head":"...","relation":"...","tail":"..."}}]}}

TEXT:
{text}"""


def llm_extract(docs, llm_fn):
    """Option LLM : llm_fn(prompt) -> texte JSON. Retourne des triplets a RELIRE a la main."""
    out = []
    for d in docs:
        m = re.search(r"\{.*\}", llm_fn(PROMPT.format(text=d["text"])), re.S)
        try:
            res = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            continue
        desc = {e["name"]: e.get("description", "") for e in res.get("entities", []) if "name" in e}
        out += [{"head": r["head"], "relation": r["relation"], "tail": r["tail"], "doc_id": d["doc_id"],
                 "head_description": desc.get(r["head"], ""), "tail_description": desc.get(r["tail"], "")}
                for r in res.get("relations", []) if r.get("head") and r.get("tail") and r.get("relation")]
    return out


def extract_entities_relations(docs, triplets, aliases=None, descriptions=None):
    """Triplets {head, relation, tail, doc_id} -> (nodes, edges) sans doublons, avec provenance.
    aliases      : {variante: nom canonique}, applique aux head et tail
    descriptions : {nom canonique: description}, utilisee pour les embeddings"""
    aliases = {k.lower(): v for k, v in (aliases or {}).items()}
    descriptions = {k.lower(): v for k, v in (descriptions or {}).items()}
    doc_ids = {d["doc_id"] for d in docs}
    unknown = sorted({t["doc_id"] for t in triplets} - doc_ids)
    if unknown:
        raise ValueError(f"doc_id des triplets absents de documents.json : {unknown} (presents : {sorted(doc_ids)})")
    nodes, edges = {}, {}

    def node(name, desc, doc):
        name = aliases.get(name.lower().strip(), name.strip())
        desc = desc or descriptions.get(name.lower(), "")
        n = nodes.setdefault(slugify(name), {"node_id": slugify(name), "name": name,
                                             "description": "", "source_ids": []})
        n["description"] = max(n["description"], desc or "", key=len)
        if doc in doc_ids and doc not in n["source_ids"]:
            n["source_ids"].append(doc)
        return n["node_id"]

    for t in triplets:
        h = node(t["head"], t.get("head_description"), t["doc_id"])
        tl = node(t["tail"], t.get("tail_description"), t["doc_id"])
        if h != tl:
            e = edges.setdefault((h, tl, t["relation"]), {"source": h, "target": tl, "relation": t["relation"],
                                                         "source_ids": [], "edge_type": "original", "weight": 1.0})
            if t["doc_id"] in doc_ids and t["doc_id"] not in e["source_ids"]:
                e["source_ids"].append(t["doc_id"])
    missing = [n["name"] for n in nodes.values() if not n["description"]]
    if missing:
        print(f"ATTENTION : {len(missing)} noeuds sans description (nom utilise a la place) : {missing[:10]}")
    for n in nodes.values():
        n["description"] = n["description"] or n["name"]
    return list(nodes.values()), list(edges.values())


# ---------------------------------------------------------------- 3. Graphe, stats
def build_graph(nodes, edges, directed=False):
    """Graphe NetworkX. Une arête NetworkX = une paire de noeuds (topologie).

    Toutes les relations orientées d'une paire sont conservées dans l'attribut
    "relations" ; "relation" et "source_ids" gardent leur rôle d'avant (1re relation,
    union des sources) pour que le code existant ne change pas.
    """
    G = nx.DiGraph() if directed else nx.Graph()
    for n in nodes:
        G.add_node(n["node_id"], name=n["name"], description=n["description"], source_ids=n["source_ids"])
    for e in edges:
        if e["source"] not in G or e["target"] not in G:
            continue
        rel = {"source": e["source"], "relation": e["relation"], "target": e["target"],
               "source_ids": list(e["source_ids"])}
        if G.has_edge(e["source"], e["target"]):
            attrs = G.edges[e["source"], e["target"]]
            attrs["relations"].append(rel)
            attrs["source_ids"] = sorted(set(attrs["source_ids"]) | set(e["source_ids"]))
        else:
            G.add_edge(e["source"], e["target"], relation=e["relation"], source_ids=list(e["source_ids"]),
                       edge_type=e["edge_type"], weight=e["weight"], relations=[rel])
    return G


def _layout(G, comps):
    """Positions : la plus grande composante occupe presque toute la figure ; les petits fragments
    sont ranges en une rangee compacte juste en dessous (sinon ils ecrasent la grande composante)."""
    import math
    pos = {}
    main = comps[0]
    S = max(1.0, len(main) ** 0.5 / 2) * 1.6
    sub = G.subgraph(main)
    try:
        p = nx.kamada_kawai_layout(sub, scale=S)
    except Exception:  # scipy absent
        p = nx.spring_layout(sub, k=3 / math.sqrt(len(main)), iterations=300, seed=0, scale=S)
    pos.update(p)
    x, y = -S, -S * 1.25
    for c in comps[1:]:
        m = len(c)
        r = 0.55 * math.sqrt(m)
        q = nx.spring_layout(G.subgraph(c), seed=0, scale=r) if m > 1 else {next(iter(c)): (0, 0)}
        pos.update({k: (v[0] + x + r, v[1] + y) for k, v in q.items()})
        x += 2 * r + 1.6
    return pos


def report(G, n_docs, out_dir=RESULTS):
    """results/corpus_stats.csv et results/graph_initial.png."""
    comps = sorted(nx.weakly_connected_components(G) if G.is_directed() else nx.connected_components(G),
                   key=len, reverse=True)
    stats = [("documents", n_docs), ("nodes", G.number_of_nodes()), ("edges", G.number_of_edges()),
             ("components", len(comps)), ("component_sizes", " ".join(str(len(c)) for c in comps))]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "corpus_stats.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("metric", "value"), *stats])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color = {n: i for i, c in enumerate(comps) for n in c}
    pos = _layout(G, comps)
    plt.figure(figsize=(30, 24))
    nx.draw_networkx_edges(G, pos, width=0.7, alpha=0.5)
    nx.draw_networkx_nodes(G, pos, node_color=[color[n] for n in G], cmap="tab20", node_size=160)
    nx.draw_networkx_labels(G, pos, labels={n: textwrap.fill(G.nodes[n]["name"], 16) for n in G}, font_size=8,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    plt.axis("off")
    plt.savefig(out_dir / "graph_initial.png", dpi=130, bbox_inches="tight")
    plt.close()
    return dict(stats)


# ---------------------------------------------------------------- 4. Embeddings, sauvegarde
def embed_nodes(nodes, encoder=None):
    """Vecteurs normalises du texte 'nom. description'. encoder : list[str] -> array (n, d)."""
    if encoder is None:
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(EMBED_MODEL).encode
    emb = np.asarray(encoder([f"{n['name']}. {n['description']}" for n in nodes]), dtype=np.float32)
    return emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)


def save_graph(nodes, edges, emb=None, directed=False, out_dir=PROC):
    out_dir = Path(out_dir)
    _save(out_dir / "nodes.json", nodes)
    _save(out_dir / "edges.json", edges)
    _save(out_dir / "graph_meta.json", {"embedding_model": EMBED_MODEL, "directed": directed,
                                        "node_ids": [n["node_id"] for n in nodes],   # ligne i de embeddings.npy
                                        "weight": "cout Dijkstra, 1.0 par saut", "edge_type": "original"})
    if emb is not None:
        np.save(out_dir / "embeddings.npy", emb)


def load_graph_and_embeddings(proc_dir=PROC):
    """-> (G, emb, node_index) avec emb[node_index[node_id]]. Pour M2 et M3."""
    proc_dir = Path(proc_dir)
    nodes, edges, meta = (_load(proc_dir / f) for f in ("nodes.json", "edges.json", "graph_meta.json"))
    emb = np.load(proc_dir / "embeddings.npy")
    if emb.shape[0] != len(nodes):
        raise ValueError(f"{emb.shape[0]} vecteurs pour {len(nodes)} noeuds : refais les embeddings")
    return build_graph(nodes, edges, meta["directed"]), emb, {n["node_id"]: i for i, n in enumerate(nodes)}


# ---------------------------------------------------------------- Ligne de commande
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--jsonl")
    p.add_argument("--context-id")
    p.add_argument("--keywords", help="ex. MTU,ICMP,netlink")
    p.add_argument("--passages", type=int, default=8)
    p.add_argument("--words", type=int, default=500)
    sub.add_parser("build")
    a = ap.parse_args()

    if a.cmd == "prepare":
        if (RAW / "documents.json").exists():
            print("ATTENTION : data/raw/documents.json existe deja, il est recharge. Supprime-le pour regenerer.")
        kw = [k.strip() for k in a.keywords.split(",")] if a.keywords else None
        for d in load_documents(a.jsonl, a.context_id, kw, a.passages, a.words):
            print(f"{d['doc_id']} [{d['source']}] {d['text'][:70]!r}")
    else:
        docs = load_documents()
        triplets = [t for f in (ROOT / "data" / "triplets_manual.json", PROC / "triplets_llm.json")
                    if f.exists() for t in _load(f)]
        aliases = _load_optional(ROOT / "data" / "aliases.json", {})
        descriptions = _load_optional(ROOT / "data" / "descriptions.json", {})
        nodes, edges = extract_entities_relations(docs, triplets, aliases, descriptions)
        G = build_graph(nodes, edges)
        print(report(G, len(docs)))
        try:
            save_graph(nodes, edges, embed_nodes(nodes))
        except ImportError:  # torch / sentence-transformers indisponibles : graphe seul
            save_graph(nodes, edges)
            print("Embeddings non calcules (sentence-transformers absent). Calcule-les dans Colab a partir de "
                  "nodes.json, puis copie embeddings.npy dans data/processed/.")


if __name__ == "__main__":
    main()