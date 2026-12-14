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