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


class OrientedRelation(TypedDict):
    """Une relation orientée du corpus (sujet -> objet), avec sa provenance."""

    source: str            # node_id du sujet.
    relation: str          # Relation extraite du corpus (snake_case).
    target: str            # node_id de l'objet.
    source_ids: list[str]  # Passages justifiant cette relation.


class OriginalEdgeAttributes(TypedDict):
    """Attributs d'une arête originale du graphe NetworkX (non orienté).

    Une arête NetworkX relie une paire de noeuds ; "relations" garde TOUTES les
    relations orientées de cette paire (le graphe seul ne conserve pas le sens).
    """

    relation: str                   # 1re relation de la paire (compatibilité).
    source_ids: list[str]           # Union des passages justifiant les relations.
    edge_type: Literal["original"]
    weight: float                   # Coût Dijkstra : 1.0 par saut actuellement.
    relations: list[OrientedRelation]  # Toutes les relations orientées de la paire.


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

ACROSS_ALL = "Across all"  # Perspective des triplets présents dans plusieurs perspectives.


# M3 — Triplets, perspectives du guide et réponse finale

class Triplet(TypedDict):
    """Triplet produit par M3 à partir d'un graphe réorganisé (§4.3 de l'article)."""

    subject: str                  # Nom lisible du sujet.
    predicate: str                # Relation (snake_case).
    object: str                   # Nom lisible de l'objet.
    subject_id: str               # node_id du sujet.
    object_id: str                # node_id de l'objet.
    subject_description: str      # Description du nœud sujet (embedding de l'arête).
    object_description: str       # Description du nœud objet.
    description: str              # Description de l'arête (pont sémantique), sinon "".
    perspective: str              # Titre de la perspective, ou ACROSS_ALL pour un doublon.
    edge_type: Literal["original", "semantic_bridge"]
    source_ids: list[str]         # Provenance ; vide pour un pont sémantique.
    score: float | None           # None avant reranking, cosinus avec la question ensuite.


class Answer(TypedDict):
    """Réponse sauvegardée dans reponse_<question>.json."""

    question_id: str
    question: str
    variante: Literal["article", "sans_tri"]
    mode: Literal["complet", "degrade"]   # degrade : API indisponible, réponse vide.
    answer: str                            # Texte markdown, un titre par perspective.


class PerspectiveGuide(TypedDict):
    """Perspective au format du guide M3 (identifiant stable + titre)."""

    perspective_id: str           # "p1", "p2"... selon l'ordre de génération.
    title: str
    subqueries: list[str]


class QuestionPerspectives(TypedDict):
    """Entrée de data/processed/perspectives_guide.json."""

    question_id: str
    question: str
    perspectives: list[PerspectiveGuide]
# Les contrats des triplets rerankés et de la réponse finale seront
# complétés après validation de l'implémentation de M3.


# Chargement des données M1 :
# from src.corpus_graph import load_graph_and_embeddings
# G, emb, node_index = load_graph_and_embeddings()
# Vecteur d'une entité : emb[node_index[node_id]]
# Le graphe G est non orienté (nx.Graph) dans l'implémentation actuelle.
