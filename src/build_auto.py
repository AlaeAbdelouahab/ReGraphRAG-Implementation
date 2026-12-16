"""Construit un graphe a partir des triplets du LLM, dans un dossier SEPARE : le graphe manuel (data/processed/)
n'est jamais modifie, il sert de reference.

    python -m src.build_auto            # triplets du LLM            -> data/processed_llm/    results/llm/
    python -m src.build_auto --merge    # triplets manuels + LLM     -> data/processed_merged/ results/merged/
    python -m src.build_auto --compare  # tableau comparatif manuel / LLM / fusionne (sans rien reconstruire)

Les entites sans description se completent dans data/descriptions.json ({"nom": "une phrase tiree du texte"}).
Les noms qui ne different que par le pluriel ou un mot generique (norm identique) sont fusionnes automatiquement ;
les autres synonymes ("pimd daemon" -> "pimd") se declarent dans data/aliases_llm.json.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import networkx as nx

from src import corpus_graph as cg
from src.llm_extraction import norm

ROOT = cg.ROOT
VARIANTS = {"llm": (ROOT / "data" / "processed_llm", ROOT / "results" / "llm"),
            "merged": (ROOT / "data" / "processed_merged", ROOT / "results" / "merged")}


def auto_aliases(triplets, extra=None):
    """{nom en minuscules: nom retenu}. Pour chaque groupe de noms equivalents (norm identique), on garde le plus
    frequent, puis le plus court. Les identifiants de code (avec _ ou ()) ne sont jamais fusionnes : deux fonctions
    qui ne different que par un "s" restent deux entites. `extra` (data/aliases_llm.json) a toujours la priorite."""
    count = Counter(n for t in triplets for n in (t["head"], t["tail"]))
    groups = {}
    for name in count:
        if "_" in name or name.endswith("()"):      # identifiant de code (nf_register_hook / nf_register_hooks) : jamais fusionne
            continue
        groups.setdefault(norm(name), []).append(name)
    aliases = {}
    for names in groups.values():
        best = max(names, key=lambda n: (count[n], -len(n)))
        aliases.update({n.lower(): best for n in names if n != best})
    aliases.update({k.lower(): v for k, v in (extra or {}).items()})
    return aliases


def apply_descriptions(triplets, descriptions):
    """Remplit head_description / tail_description quand elles sont vides, d'apres data/descriptions.json {nom: phrase}.
    Une description deja presente n'est jamais ecrasee."""
    desc = {norm(k): v for k, v in (descriptions or {}).items()}
    out = []
    for t in triplets:
        t = dict(t)
        for side in ("head", "tail"):
            if not t.get(side + "_description") and norm(t[side]) in desc:
                t[side + "_description"] = desc[norm(t[side])]
        out.append(t)
    return out


def build_variant(docs, triplets, out_proc, out_res, extra_aliases=None, encoder=None, drop=None, descriptions=None):
    """Triplets -> nodes/edges/embeddings dans out_proc, statistiques et figure dans out_res. Retourne (G, aliases).
    drop : noms d'entites tres generiques a retirer avant la construction (ex. ["packet"]) : sert a tester leur effet."""
    triplets = apply_descriptions(triplets, descriptions)
    if drop:
        stop = {norm(x) for x in drop}
        triplets = [t for t in triplets if norm(t["head"]) not in stop and norm(t["tail"]) not in stop]
    aliases = auto_aliases(triplets, extra_aliases)
    nodes, edges = cg.extract_entities_relations(docs, triplets, aliases)
    G = cg.build_graph(nodes, edges)
    cg.save_graph(nodes, edges, cg.embed_nodes(nodes, encoder), out_dir=out_proc)
    cg.report(G, len(docs), out_dir=out_res)
    return G, aliases


def graph_stats(G):
    comps = sorted((len(c) for c in nx.connected_components(G)), reverse=True)
    top = sorted(((d, G.nodes[n]["name"]) for n, d in G.degree()), reverse=True)[:5]
    return {"noeuds": G.number_of_nodes(), "aretes": G.number_of_edges(),
            "relations": sum(len(d.get("relations", [])) for *_, d in G.edges(data=True)),
            "composantes": len(comps), "plus_grande_composante": comps[0] if comps else 0,
            "noeuds_les_plus_connectes": ", ".join(f"{name} ({d})" for d, name in top)}


def compare_graphs(path=ROOT / "results" / "compare_graphs.csv"):
    import csv
    folders = {"manuel": cg.PROC, "llm": VARIANTS["llm"][0], "fusionne": VARIANTS["merged"][0]}
    rows = {}
    for label, folder in folders.items():
        if (Path(folder) / "nodes.json").exists():
            G, _, _ = cg.load_graph_and_embeddings(folder)
            rows[label] = graph_stats(G)
    keys = ["noeuds", "aretes", "relations", "composantes", "plus_grande_composante", "noeuds_les_plus_connectes"]
    print(f"{'':28}" + "".join(f"{label:>22}" for label in rows))
    for k in keys:
        print(f"{k:28}" + "".join(f"{str(r[k])[:21]:>22}" for r in rows.values()))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["mesure", *rows])
        for k in keys:
            w.writerow([k, *[r[k] for r in rows.values()]])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true", help="triplets manuels + triplets du LLM")
    ap.add_argument("--compare", action="store_true", help="compare les graphes deja construits")
    ap.add_argument("--drop", help="entites generiques a retirer, separees par des virgules (ex. packet,host) : "
                                   "le graphe est ecrit dans un dossier a part (suffixe _sans_...)")
    a = ap.parse_args()
    if a.compare:
        compare_graphs()
        return
    read = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
    docs = read(ROOT / "data" / "raw" / "documents.json")
    triplets = read(ROOT / "data" / "auto" / "triplets_llm.json")
    if a.merge:
        triplets = read(ROOT / "data" / "triplets_manual.json") + triplets
    extra_file = ROOT / "data" / "aliases_llm.json"
    extra = read(extra_file) if extra_file.exists() else {}
    desc_file = ROOT / "data" / "descriptions.json"
    descriptions = read(desc_file) if desc_file.exists() else {}
    out_proc, out_res = VARIANTS["merged" if a.merge else "llm"]
    drop = [x.strip() for x in a.drop.split(",")] if a.drop else None
    if drop:
        suffix = "_sans_" + "_".join(cg.slugify(x) for x in drop)
        out_proc, out_res = out_proc.with_name(out_proc.name + suffix), out_res.with_name(out_res.name + suffix)
    G, aliases = build_variant(docs, triplets, out_proc, out_res, extra, drop=drop, descriptions=descriptions)
    print(f"{len(aliases)} alias appliques ; graphe ecrit dans {out_proc.relative_to(ROOT)}")
    print(graph_stats(G))


if __name__ == "__main__":
    main()