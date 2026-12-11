"""Contrats de données partagés entre M1, M2 et M3.

Ce fichier documente les formats échangés entre les modules.
Il ne contient aucune logique de traitement.
Les interfaces avec M3 restent à valider avec l'équipe.
"""

from typing import Literal, TypedDict

import networkx as nx


# Configuration commune des embeddings

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384  # Vecteurs normalisés : produit scalaire = similarité cosinus.

EDGE_ORIGINAL = "original"
EDGE_BRIDGE = "semantic_bridge"


# M1 — Construction du graphe de connaissances

class Node(TypedDict):
    """Entité extraite du corpus (nodes.json)."""

    node_id: str           # Identifiant normalisé et unique.
    name: str              # Nom affiché de l'entité.
    description: str       # Description encodée avec le nom pour l'embedding.
    source_ids: list[str]  # Identifiants des passages où apparaît l'entité.


class OriginalEdgeAttributes(TypedDict):
    """Attributs d'une relation originale dans le graphe NetworkX."""

    relation: str                   # Relation extraite du corpus (snake_case).
    source_ids: list[str]           # Passages justifiant la relation.
    edge_type: Literal["original"]
    weight: float                   # Coût Dijkstra : 1.0 par saut actuellement.


class Edge(OriginalEdgeAttributes):
    """Relation originale sérialisée dans edges.json."""

    source: str  # node_id de l'entité source.
    target: str  # node_id de l'entité cible.


# M2 — Recherche d'entités et réorganisation du graphe

class RetrievedNode(TypedDict):
    """Résultat de la recherche Top-K pour une sous-question."""

    node_id: str
    score: float  # Similarité cosinus entre la requête et l'entité.


class SemanticBridge(TypedDict):
    """Attributs d'un pont sémantique ajouté par M2 dans NetworkX.

    Ce lien exprime une proximité sémantique, pas un fait extrait du corpus.
    Aucun poids Dijkstra : les ponts sont ajoutés après la phase Dijkstra.
    """

    relation: Literal["semantically_related_to"]
    edge_type: Literal["semantic_bridge"]
    similarity: float       # Similarité cosinus entre les deux entités.
    description: str        # Concaténation des descriptions des deux entités.
    source_ids: list[str]   # Liste vide : aucune preuve textuelle directe.


# Types des attributs d'arêtes dans les graphes réorganisés.
GraphEdgeAttributes = OriginalEdgeAttributes | SemanticBridge


# Interfaces M3 -> M2 -> M3 (à valider avec M3)

# Entrée de process_all_perspectives() :
# Nom unique de la perspective -> liste de sous-questions.
Perspectives = dict[str, list[str]]

# Sortie de process_all_perspectives() :
# Nom de la perspective -> graphe NetworkX réorganisé indépendamment.
# Les arêtes peuvent être originales ou sémantiques.
# NetworkX gère les identifiants source et cible séparément des attributs.
ReorganizedGraphs = dict[str, nx.Graph]


# M3 — Reranking et génération de la réponse
# Les contrats des triplets rerankés et de la réponse finale seront
# complétés après validation de l'implémentation de M3.


# Chargement des données M1 :
# from src.corpus_graph import load_graph_and_embeddings
# G, emb, node_index = load_graph_and_embeddings()
# Vecteur d'une entité : emb[node_index[node_id]]
# Le graphe G est non orienté (nx.Graph) dans l'implémentation actuelle.
