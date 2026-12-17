import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.corpus_graph import load_graph_and_embeddings
from src.retrieval_reorg import process_all_perspectives

G, _, _ = load_graph_and_embeddings()
noeuds = list(G.nodes(data=True))
print("M1 : noeuds", len(noeuds),
      "| sans name", sum("name" not in d for _, d in noeuds),
      "| sans description", sum("description" not in d for _, d in noeuds))
print("M1 : aretes sans 'relations'", sum("relations" not in d for _, _, d in G.edges(data=True)))

chemin = next(p for p in [ROOT / "results" / "article" / "perspectives" / "perspectives_q5.json",
                          ROOT / "results" / "perspectives" / "perspectives_q5.json"] if p.exists())
perspectives = json.loads(chemin.read_text(encoding="utf-8"))
graphes = process_all_perspectives(perspectives, k=5)

attendus_pont = {"relation", "edge_type", "similarity", "description", "source_ids"}
for nom, g in graphes.items():
    aretes = list(g.edges(data=True))
    originales = [d for _, _, d in aretes if d.get("edge_type") == "original"]
    ponts = [d for _, _, d in aretes if d.get("edge_type") == "semantic_bridge"]
    print(f"\nM2 / {nom}")
    print("  aretes sans edge_type          :", sum("edge_type" not in d for _, _, d in aretes))
    print("  originales sans 'relations'    :", sum("relations" not in d for d in originales),
          "sur", len(originales))
    print("  ponts aux attributs incomplets :", sum(not attendus_pont <= set(d) for d in ponts),
          "sur", len(ponts))
    print("  noeuds sans name/description   :",
          sum("name" not in d or "description" not in d for _, d in g.nodes(data=True)))