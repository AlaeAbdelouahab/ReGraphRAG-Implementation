"""Redessine les sous-graphes à partir des triplets sauvegardés (sans rappeler M2 ni le LLM).

Usage : python visualiser_sauvegardes.py q5        (une question)
        python visualiser_sauvegardes.py all       (toutes les questions trouvées)
Sortie : results/figures/<question>_<perspective>.png
"""
import json
import sys
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.perspectives_answer import visualiser_graphe  # noqa: E402

DOSSIERS = [ROOT / "results" / "article" / "triplets", ROOT / "results" / "triplets"]
SORTIE = ROOT / "results" / "figures"


def charger_triplets(question_id):
    for dossier in DOSSIERS:
        chemin = dossier / f"triplets_{question_id}.json"
        if chemin.exists():
            return json.loads(chemin.read_text(encoding="utf-8"))
    return None


def graphes_par_perspective(triplets):
    """Reconstruit un graphe non orienté par perspective. Un fait l'emporte sur un pont."""
    graphes = {}
    for t in triplets:
        g = graphes.setdefault(t["perspective"], nx.Graph())
        g.add_node(t["subject_id"], name=t["subject"])
        g.add_node(t["object_id"], name=t["object"])
        u, v = t["subject_id"], t["object_id"]
        if not g.has_edge(u, v) or t["edge_type"] == "original":
            g.add_edge(u, v, edge_type=t["edge_type"])
    return graphes


def main(cible):
    if cible == "all":
        ids = sorted({p.stem.split("_")[1] for d in DOSSIERS if d.exists()
                      for p in d.glob("triplets_q*.json") if "rerank" not in p.stem
                      and "ordonnes" not in p.stem})
    else:
        ids = [cible]
    for qid in ids:
        triplets = charger_triplets(qid)
        if triplets is None:
            print(f"{qid} : triplets absents.")
            continue
        for nom, g in graphes_par_perspective(triplets).items():
            nom_fichier = "".join(c if c.isalnum() else "_" for c in nom)[:50]
            chemin = SORTIE / f"{qid}_{nom_fichier}.png"
            visualiser_graphe(g, f"{qid} / {nom}", chemin)
            print(f"{chemin.name} : {g.number_of_nodes()} noeuds, {g.number_of_edges()} aretes, "
                  f"{nx.number_connected_components(g)} composantes")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")