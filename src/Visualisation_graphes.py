"""visualisation_graphes.py : dessiner les graphes de chaque perspective (M3).

Pour chaque perspective, une figure à deux panneaux :
    GAUCHE  "avant"  : les fragments trouvés par le retrieval (morceaux séparés)
    DROITE  "après"  : le graphe réorganisé par M2 (un seul morceau)

Lecture des couleurs :
    nœud bleu    = nœud retrouvé par le retrieval
    nœud orange  = nœud ajouté par Dijkstra pour relier des fragments
    trait gris   = arête ORIGINALE (fait du corpus, avec provenance)
    trait rouge pointillé = PONT SÉMANTIQUE (hypothèse de M2, pas un fait)

Utilisation (depuis la racine du dépôt) :
    python src/visualisation_graphes.py q5
Les images sont écrites dans results/graphes/ (graphe_<question>_<perspective>.png).
"""
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                           # dessine dans un fichier : pas de fenêtre à ouvrir
import matplotlib.pyplot as plt
import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
DOSSIER_GRAPHES = RESULTS / "graphes"           # une image par perspective

BLEU, ORANGE = "#4C78A8", "#F58518"
GRIS, ROUGE = "#9A9A9A", "#D62728"


def _nom(graphe, noeud):
    """Nom lisible d'un nœud, coupé sur plusieurs lignes pour tenir dans la figure."""
    return textwrap.fill(graphe.nodes[noeud].get("name", noeud), 14)


def _est_pont(donnees):
    return donnees.get("edge_type") == "semantic_bridge"


def _titre_panneau(titre, graphe):
    return (f"{titre}\n{graphe.number_of_nodes()} nœuds, {graphe.number_of_edges()} arêtes, "
            f"{nx.number_connected_components(graphe)} composante(s) connexe(s)")


def _dessiner(ax, graphe, titre, noeuds_retrouves, positions):
    """Dessine un graphe dans un panneau (ax) avec les conventions de couleur ci-dessus."""
    couleurs = [BLEU if n in noeuds_retrouves else ORANGE for n in graphe.nodes]
    originales = [(u, v) for u, v, d in graphe.edges(data=True) if not _est_pont(d)]
    ponts = [(u, v) for u, v, d in graphe.edges(data=True) if _est_pont(d)]

    nx.draw_networkx_edges(graphe, positions, edgelist=originales, ax=ax, edge_color=GRIS, width=1.5)
    nx.draw_networkx_edges(graphe, positions, edgelist=ponts, ax=ax, edge_color=ROUGE,
                           width=2.2, style="dashed")
    nx.draw_networkx_nodes(graphe, positions, ax=ax, node_color=couleurs, node_size=900)
    nx.draw_networkx_labels(graphe, positions, ax=ax, font_size=6,
                            labels={n: _nom(graphe, n) for n in graphe.nodes})
    nx.draw_networkx_edge_labels(
        graphe, positions, ax=ax, font_size=5, font_color="#444444",
        edge_labels={(u, v): d.get("relation", "") for u, v, d in graphe.edges(data=True)
                     if not _est_pont(d)},
    )
    ax.set_title(_titre_panneau(titre, graphe), fontsize=10)
    ax.axis("off")


def dessiner_avant_apres(fragments, graphe, perspective, question, chemin):
    """Figure à deux panneaux : fragments (avant) et graphe réorganisé (après)."""
    avant = nx.compose_all(fragments) if fragments else nx.Graph()
    noeuds_retrouves = set(avant.nodes)

    # Une seule disposition pour les deux panneaux : un même nœud reste au même endroit,
    # ce qui permet de voir ce que la réorganisation a ajouté.
    positions = nx.spring_layout(graphe, seed=42, k=1.2, iterations=200)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    _dessiner(ax1, avant, "AVANT : fragments du retrieval", noeuds_retrouves,
              {n: positions[n] for n in avant.nodes})
    _dessiner(ax2, graphe, "APRÈS : graphe réorganisé", noeuds_retrouves, positions)

    fig.suptitle(f"Perspective : {perspective}\nQuestion : {question}", fontsize=12)
    legende = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=BLEU, markersize=10,
                   label="nœud retrouvé (retrieval)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=ORANGE, markersize=10,
                   label="nœud ajouté par Dijkstra"),
        plt.Line2D([0], [0], color=GRIS, lw=2, label="arête originale (fait du corpus)"),
        plt.Line2D([0], [0], color=ROUGE, lw=2, ls="--", label="pont sémantique (hypothèse)"),
    ]
    fig.legend(handles=legende, loc="lower center", ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))

    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150)
    plt.close(fig)
    return chemin


def _slug(texte):
    """« ICMP Protocol Differences » -> « icmp_protocol_differences » (nom de fichier sûr)."""
    return re.sub(r"[^a-z0-9]+", "_", texte.lower()).strip("_")


if __name__ == "__main__":
    # Imports ici : ils chargent le modèle d'embedding de M2 (lent), inutile pour les tests.
    from src.perspectives_answer import charger_perspectives, charger_question
    from src.retrieval_reorg import process_perspective, retrieve_fragments_for_perspective

    question_id = sys.argv[1] if len(sys.argv) > 1 else "q5"
    question = charger_question(question_id)
    perspectives = charger_perspectives(question_id)

    for nom, sous_questions in perspectives.items():
        fragments = retrieve_fragments_for_perspective(sous_questions)   # AVANT
        graphe = process_perspective(sous_questions)                     # APRÈS
        sortie = DOSSIER_GRAPHES / f"graphe_{question_id}_{_slug(nom)}.png"
        dessiner_avant_apres(fragments, graphe, nom, question, sortie)
        print(f"Figure écrite : {sortie}")