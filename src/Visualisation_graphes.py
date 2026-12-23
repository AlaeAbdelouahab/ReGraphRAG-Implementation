"""visualisation_graphes_m2.py

Visualiser les graphes réorganisés par M2.
Une image PNG est générée pour chaque perspective.
"""

import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx

ROOT = Path(__file__).resolve().parents[1]

DOSSIER_GRAPHES = ROOT / "results" / "graphes_m2"

# Couleurs
BLEU = "#4C78A8"
GRIS = "#9A9A9A"
ROUGE = "#D62728"


def _slug(texte):
    """Transforme le nom d'une perspective en nom de fichier."""
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        texte.lower()
    ).strip("_")


def _nom(graphe, noeud):
    """Récupère le nom lisible du nœud."""
    nom = graphe.nodes[noeud].get("name", str(noeud))
    return textwrap.fill(str(nom), 16)


def _est_pont(donnees):
    """Vérifie si une arête est un pont sémantique."""
    return donnees.get("edge_type") == "semantic_bridge"


def dessiner_graphe(graphe, perspective, question, chemin):
    """Dessine un graphe M2 et sauvegarde sa visualisation."""

    if graphe.number_of_nodes() == 0:
        print(f"Graphe vide pour la perspective : {perspective}")
        return None

    # 1. Calculer la position des nœuds
    positions = nx.spring_layout(
        graphe,
        seed=42,
        k=1.2,
        iterations=200
    )

    # 2. Séparer les arêtes originales et les ponts
    originales = [
        (u, v)
        for u, v, d in graphe.edges(data=True)
        if not _est_pont(d)
    ]

    ponts = [
        (u, v)
        for u, v, d in graphe.edges(data=True)
        if _est_pont(d)
    ]

    # 3. Créer la figure
    fig, ax = plt.subplots(figsize=(14, 9))

    # 4. Dessiner les arêtes originales
    nx.draw_networkx_edges(
        graphe,
        positions,
        edgelist=originales,
        ax=ax,
        edge_color=GRIS,
        width=1.5
    )

    # 5. Dessiner les ponts sémantiques
    nx.draw_networkx_edges(
        graphe,
        positions,
        edgelist=ponts,
        ax=ax,
        edge_color=ROUGE,
        width=2.5,
        style="dashed"
    )

    # 6. Dessiner les nœuds
    nx.draw_networkx_nodes(
        graphe,
        positions,
        ax=ax,
        node_color=BLEU,
        node_size=1100
    )

    # 7. Afficher les noms des nœuds
    etiquettes = {
        n: _nom(graphe, n)
        for n in graphe.nodes
    }

    nx.draw_networkx_labels(
        graphe,
        positions,
        labels=etiquettes,
        ax=ax,
        font_size=7
    )

    # 8. Afficher les relations des arêtes
    etiquettes_aretes = {
        (u, v): d.get("relation", "")
        for u, v, d in graphe.edges(data=True)
        if d.get("relation")
    }

    nx.draw_networkx_edge_labels(
        graphe,
        positions,
        edge_labels=etiquettes_aretes,
        ax=ax,
        font_size=6
    )

    # 9. Ajouter le titre et les statistiques
    titre = (
        f"Perspective : {perspective}\n"
        f"Question : {question}\n"
        f"{graphe.number_of_nodes()} nœuds | "
        f"{graphe.number_of_edges()} arêtes | "
        f"{len(ponts)} ponts sémantiques | "
        f"{nx.number_connected_components(graphe)} composante(s)"
    )

    ax.set_title(titre, fontsize=11)
    ax.axis("off")

    # 10. Ajouter la légende
    legende = [
        plt.Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor=BLEU,
            markersize=10,
            label="Nœud du graphe"
        ),
        plt.Line2D(
            [0], [0],
            color=GRIS,
            lw=2,
            label="Arête originale"
        ),
        plt.Line2D(
            [0], [0],
            color=ROUGE,
            lw=2,
            ls="--",
            label="Pont sémantique"
        )
    ]

    fig.legend(
        handles=legende,
        loc="lower center",
        ncol=3
    )

    fig.tight_layout(rect=(0, 0.06, 1, 0.93))

    # 11. Sauvegarder l'image
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(chemin, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return chemin


def visualiser_graphes(graphes, question, question_id, variante="article"):
    """Visualise tous les graphes M2 déjà récupérés."""

    chemins = []

    for nom, graphe in graphes.items():

        fichier = (
            f"graphe_{question_id}_{variante}_{_slug(nom)}.png"
        )

        chemin = DOSSIER_GRAPHES / fichier

        resultat = dessiner_graphe(
            graphe,
            nom,
            question,
            chemin
        )

        if resultat is not None:
            chemins.append(resultat)
            print(f"Graphe sauvegardé : {resultat}")

    return chemins