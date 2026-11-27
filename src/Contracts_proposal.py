"""Contrats de donnees partages entre M1, M2 et M3 (proposition de M1, a valider avec l'equipe).

Ces classes decrivent le contenu de data/processed/nodes.json et edges.json.
Elles ne font que documenter le format : aucune logique ici.
"""
from typing import TypedDict

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384          # vecteurs normalises : produit scalaire = similarite cosinus

EDGE_ORIGINAL = "original"           # fait extrait d'un document (M1)
EDGE_BRIDGE = "semantic_bridge"      # lien ajoute par similarite cosinus (M2)


class Node(TypedDict):
    node_id: str           # nom normalise, unique (ex. "icmp_send")
    name: str              # nom affiche (ex. "icmp_send()")
    description: str       # une phrase tiree du texte ; encodee avec le nom pour l'embedding
    source_ids: list[str]  # doc_id des passages ou l'entite apparait


class Edge(TypedDict):
    source: str            # node_id
    target: str            # node_id
    relation: str          # verbe court en snake_case (ex. "inserts_into")
    source_ids: list[str]  # doc_id des passages qui justifient le lien ; vide pour un pont semantique
    edge_type: str         # EDGE_ORIGINAL ou EDGE_BRIDGE
    weight: float          # cout Dijkstra : 1.0 par saut pour EDGE_ORIGINAL ; a definir par M2 pour un pont


# Chargement : from src.corpus_graph import load_graph_and_embeddings
#   G, emb, node_index = load_graph_and_embeddings()   # emb[node_index[node_id]]