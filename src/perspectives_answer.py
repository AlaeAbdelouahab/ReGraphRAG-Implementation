"""perspectives_answer.py : partie M3 de ReGraphRAG (alignée sur l'article, EMNLP 2025).

Chaîne M3 (une seule exécution : perspectives + reranking) :
    1. question -> m=4 perspectives x n=3 sous-questions (LLM, chain-of-thought + exemples, §4.1)
    2. perspectives -> graphes réorganisés (M2, k=15 nœuds par sous-question)
    3. graphes -> triplets (sujet, relation, objet) avec provenance
    4. triplets -> reranking : cosinus(arête, question ORIGINALE) (§4.3)
    5. dédup ([Across all]) -> prompt au format §4.4 -> réponse du LLM

Utilisation : python -m src.perspectives_answer q1
"""
import json
import os
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
from dotenv import load_dotenv
from google import genai

# --------------------------------------------------------------------------
# 1. Configuration
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.Visualisation_graphes import visualiser_graphes
from src.contracts import EMBEDDING_MODEL, EMBEDDING_DIM, EDGE_ORIGINAL, EDGE_BRIDGE  # noqa: E402

try:  # ACROSS_ALL doit être ajouté à contracts.py (ACROSS_ALL = "Across all")
    from src.contracts import ACROSS_ALL  # noqa: E402
except ImportError:
    ACROSS_ALL = "Across all"

RESULTS = ROOT / "results"
DOSSIER_PERSPECTIVES = RESULTS / "perspectives"
DOSSIER_RESUMES = RESULTS / "resumes"
DOSSIER_TRIPLETS = RESULTS / "triplets"
DOSSIER_PROMPTS = RESULTS / "prompts"
DOSSIER_REPONSES = RESULTS / "reponses"
QUESTIONS = ROOT / "data" / "questions.json"

# L'API Key est enregistrée dans le fichier .env
MODELES_LLM = [
    modele.strip()
    for modele in os.getenv(
        "GEMINI_MODELS",
        "gemini-3.5-flash-lite"
    ).split(",")
    if modele.strip()
]

# Hyperparamètres : m et n comme dans l'article (§5.1) ;
# k réduit (30 dans l'article) car le graphe et le corpus sont petits.
M_PERSPECTIVES = 4         # m
N_SOUS_QUESTIONS = 3       # n sous-questions par perspective
K_RECUPERATION = 15        # nœuds récupérés par sous-question

LANGUE_SOUS_QUESTIONS = "English"

CODES_TRANSITOIRES = {429, 500, 503, 504}
MAX_TENTATIVES_API = 6
PAUSE_INITIALE = 5

_client = None


def _get_client():
    """Crée le client Gemini au premier appel (l'import ne plante pas sans clé)."""
    global _client
    if _client is None:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY est introuvable. Vérifiez votre fichier .env.")
        _client = genai.Client(api_key=api_key)
    return _client


# --------------------------------------------------------------------------
# 2. Appel au LLM
# --------------------------------------------------------------------------
def _transitoire(e):
    """Erreur temporaire (quota, surcharge, réseau) : on réessaie avec pause."""
    code = getattr(e, "code", None)
    nom = type(e).__name__.lower()
    reseau = isinstance(e, (TimeoutError, ConnectionError, OSError)) \
        or "timeout" in nom or "connect" in nom
    return code in CODES_TRANSITOIRES or reseau


def _sans_balises(texte):
    """Retire d'éventuelles balises ```json autour d'un JSON."""
    t = texte.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:]
    return t.strip()


def llm(prompt, json_mode=True):
    """Envoie un prompt à Gemini. json_mode=True -> objet Python ; sinon -> texte.

    - erreur temporaire (429, 5xx, réseau) : nouvel essai avec pause croissante ;
    - autre erreur (modèle introuvable, 400...) : on passe directement au modèle suivant ;
    - RuntimeError si tous les modèles échouent (-> mode dégradé chez l'appelant) ;
    - ValueError si la réponse est vide ou n'est pas un JSON valide.
    """
    client = _get_client()   # clé absente -> RuntimeError immédiate, message clair
    config = {"temperature": 0}
    if json_mode:
        config["response_mime_type"] = "application/json"
    derniere_erreur = None
    for modele in MODELES_LLM:
        for tentative in range(1, MAX_TENTATIVES_API + 1):
            try:
                texte = client.models.generate_content(
                    model=modele, contents=prompt, config=config).text
            except Exception as e:  # noqa: BLE001
                derniere_erreur = e
                if not _transitoire(e):
                    print(f"Modèle {modele} refusé ({type(e).__name__}), essai du suivant...")
                    break
                if tentative == MAX_TENTATIVES_API:
                    print(f"Modèle {modele} indisponible, essai du suivant...")
                    break
                pause = PAUSE_INITIALE * 2 ** (tentative - 1)
                print(f"API indisponible ({getattr(e, 'code', None) or type(e).__name__}), "
                      f"nouvel essai dans {pause} s ({tentative}/{MAX_TENTATIVES_API})...")
                time.sleep(pause)
                continue
            if not texte:
                raise ValueError("Réponse vide du LLM.")
            return json.loads(_sans_balises(texte)) if json_mode else texte.strip()
    raise RuntimeError(f"Tous les modèles ont échoué : {derniere_erreur}")


# --------------------------------------------------------------------------
# 3. Perspective Expansion (§4.1) : m perspectives x n sous-questions, CoT + exemples
# --------------------------------------------------------------------------
EXEMPLES = [
    ("What are the implications of climate change on agriculture?",
     {"reasoning": "The question concerns a cause (climate change) and a sector (agriculture). "
                   "It can be studied through money, nature, food supply and adaptation.",
      "perspectives": {
          "Economic impact": ["How does climate change affect farm incomes?",
                              "What does climate change cost agricultural production?",
                              "How do climate-related crop losses affect food prices?"],
          "Ecological transformation": ["How does climate change alter soil quality?",
                                        "How do rising temperatures change pest and disease patterns?",
                                        "How does water availability change for crops?"],
          "Food security": ["How does climate change affect global crop yields?",
                            "Which regions face the greatest risk of food shortage?",
                            "How does climate change affect the nutritional quality of crops?"],
          "Adaptation strategies": ["Which crop varieties tolerate climate stress?",
                                    "How can irrigation be adapted to changing rainfall?",
                                    "What farming practices reduce climate vulnerability?"]}}),
    ("How does a network deliver a packet from one host to another?",
     {"reasoning": "Delivery involves rules, addressing, the physical link and error handling. "
                   "Each is a distinct angle on the same question.",
      "perspectives": {
          "Addressing and routing": ["How do hosts identify each other with IP addresses?",
                                     "How does a router choose the next hop?",
                                     "What is the role of the routing table?"],
          "Packet format and processing": ["What fields does an IP packet header contain?",
                                           "How is a packet processed when it is received?",
                                           "How is a large packet fragmented?"],
          "Link layer transmission": ["How are packets sent over the local link?",
                                      "How are MAC addresses used to reach the next hop?",
                                      "What is the role of the network device driver?"],
          "Error reporting and control": ["How are delivery errors reported to the sender?",
                                          "What is the role of control messages like ICMP?",
                                          "How are unreachable destinations handled?"]}}),
]

PERSPECTIVES_PROMPT = """You help a retrieval system answer a complex question, whatever its topic.

Even a simple question can be examined from several interpretive angles. Decompose the
question into exactly {m} distinct PERSPECTIVES: each one is a semantically meaningful
angle of reasoning, different from the others. For each perspective, write exactly {n}
short, self-contained SUB-QUESTIONS that can be searched independently (they must be
understandable without the original question). Write the sub-questions in {langue}.

Reason step by step first (field "reasoning"): identify the aspects of the question, then
choose {m} complementary angles. Then give the perspectives.

{exemples}

Now do the same for this question.
Question: {question}

Return ONLY a JSON object with this structure and nothing else:
{{"reasoning": "...", "perspectives": {{"Perspective name": ["sub-question 1", "sub-question 2", "sub-question 3"]}}}}
"""


def _texte_exemples():
    blocs = []
    for i, (q, sortie) in enumerate(EXEMPLES, start=1):
        blocs.append(f"Example {i}\nQuestion: {q}\nOutput: {json.dumps(sortie, ensure_ascii=False)}")
    return "\n\n".join(blocs)


def valider_perspectives(obj):
    """Contrat M2 : {str: [str, ...]}, avec EXACTEMENT m perspectives et n sous-questions."""
    if not isinstance(obj, dict) or not obj:
        raise ValueError("Le résultat doit être un dictionnaire non vide.")
    if len(obj) != M_PERSPECTIVES:
        raise ValueError(f"Attendu exactement {M_PERSPECTIVES} perspectives, reçu {len(obj)}.")
    for nom, sous_questions in obj.items():
        if not isinstance(nom, str) or not nom.strip():
            raise ValueError("Nom de perspective invalide.")
        if nom == ACROSS_ALL:
            raise ValueError(f"'{ACROSS_ALL}' est réservé, ne peut pas être un nom de perspective.")
        if not isinstance(sous_questions, list) or len(sous_questions) != N_SOUS_QUESTIONS:
            raise ValueError(f"'{nom}' doit avoir exactement {N_SOUS_QUESTIONS} sous-questions.")
        if not all(isinstance(q, str) and q.strip() for q in sous_questions):
            raise ValueError(f"'{nom}' contient une sous-question invalide.")
    return obj


def generer_perspectives(question, essais=3):
    """Question -> perspectives validées (m perspectives x n sous-questions)."""
    prompt = PERSPECTIVES_PROMPT.format(
        m=M_PERSPECTIVES, n=N_SOUS_QUESTIONS, langue=LANGUE_SOUS_QUESTIONS,
        exemples=_texte_exemples(), question=question)
    derniere_erreur = None
    for i in range(1, essais + 1):
        try:
            obj = llm(prompt)
            if not isinstance(obj, dict) or "perspectives" not in obj:
                raise ValueError("Champ 'perspectives' manquant.")
            return valider_perspectives(obj["perspectives"])
        except ValueError as e:  # inclut json.JSONDecodeError
            derniere_erreur = e
            print(f"Essai {i}/{essais} refusé : {e}")
    raise RuntimeError(f"Perspectives invalides après {essais} essais : {derniere_erreur}")


# --------------------------------------------------------------------------
# 4. Outils
# --------------------------------------------------------------------------
def charger_question(question_id):
    """Texte de la question 'q1'... (data/questions.json)."""
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    for q in questions:
        if q["id"] == question_id:
            return q["question"]
    raise KeyError(f"Question introuvable : {question_id}")


def sauvegarder(obj, chemin):
    """Écrit obj en JSON lisible. Crée le dossier si besoin."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------
# 5. Des perspectives aux graphes réorganisés (M2)
# --------------------------------------------------------------------------
def charger_perspectives(question_id):
    """Perspectives relues dans results/ si valides (m et n corrects), sinon régénérées."""
    chemin = DOSSIER_PERSPECTIVES / f"perspectives_{question_id}.json"
    if chemin.exists():
        try:
            return valider_perspectives(json.loads(chemin.read_text(encoding="utf-8")))
        except ValueError as e:
            print(f"Fichier de perspectives obsolète ({e}) : régénération.")
    perspectives = generer_perspectives(charger_question(question_id))
    sauvegarder(perspectives, chemin)
    return perspectives


def recuperer_graphes(perspectives, k=K_RECUPERATION):
    """{nom: [sous-questions]} -> {nom: graphe réorganisé} (travail de M2)."""
    from src.retrieval_reorg import process_all_perspectives
    return process_all_perspectives(perspectives, k=k)


def resumer_graphe(graphe):
    """Chiffres clés d'un graphe : nœuds, arêtes, ponts sémantiques, composantes."""
    ponts = sum(1 for _, _, d in graphe.edges(data=True) if d.get("edge_type") == EDGE_BRIDGE)
    return {
        "noeuds": graphe.number_of_nodes(),
        "aretes": graphe.number_of_edges(),
        "aretes_originales": graphe.number_of_edges() - ponts,
        "ponts_semantiques": ponts,
        "composantes": nx.number_connected_components(graphe),
    }


# --------------------------------------------------------------------------
# 6. Des graphes aux triplets (<node_i, edge_ij, node_j>, §4.3)
# --------------------------------------------------------------------------
def _creer_triplet(graphe, sujet_id, predicat, objet_id, perspective,
                   edge_type, source_ids, description=""):
    sujet, objet = graphe.nodes[sujet_id], graphe.nodes[objet_id]
    return {
        "subject": sujet.get("name", sujet_id),
        "predicate": predicat,
        "object": objet.get("name", objet_id),
        "subject_id": sujet_id,
        "object_id": objet_id,
        "subject_description": sujet.get("description", ""),
        "object_description": objet.get("description", ""),
        "description": description,
        "perspective": perspective,
        "edge_type": edge_type,
        "source_ids": list(source_ids),
        "score": None,
    }


def graphe_vers_triplets(graphe, perspective):
    """Graphe réorganisé -> triplets.

    - EDGE_ORIGINAL : faits du corpus ; "relations" (contrat M1/M2) donne le sens et la provenance.
    - EDGE_BRIDGE   : arête ajoutée par M2 (Algorithm 1, étape 2) ; description = concaténation
                      des descriptions des deux nœuds ; source_ids vide.
    """
    triplets = []
    for u, v, donnees in graphe.edges(data=True):
        edge_type = donnees.get("edge_type")
        if edge_type == EDGE_ORIGINAL:
            if "relations" not in donnees:
                raise ValueError(f"Arête originale ({u}, {v}) sans 'relations' : "
                                 "contrat OriginalEdgeAttributes non respecté.")
            for rel in donnees["relations"]:
                triplets.append(_creer_triplet(
                    graphe, rel["source"], rel["relation"], rel["target"],
                    perspective, EDGE_ORIGINAL, rel["source_ids"]))
        elif edge_type == EDGE_BRIDGE:
            triplets.append(_creer_triplet(
                graphe, u, donnees["relation"], v, perspective, EDGE_BRIDGE,
                donnees.get("source_ids", []), donnees.get("description", "")))
        else:
            raise ValueError(f"edge_type inconnu sur ({u}, {v}) : {edge_type!r}")
    return triplets


# --------------------------------------------------------------------------
# 7. Reranking (§4.3) et déduplication [Across all] (§4.4)
# --------------------------------------------------------------------------
_modele_embedding = None


def embed(textes):
    """Liste de textes -> matrice de vecteurs normalisés (réutilise le modèle de M2 s'il est chargé)."""
    global _modele_embedding
    if _modele_embedding is None:
        deja_charge = getattr(sys.modules.get("src.retrieval_reorg"), "model", None)
        if deja_charge is not None:
            _modele_embedding = deja_charge
        else:
            from sentence_transformers import SentenceTransformer
            _modele_embedding = SentenceTransformer(EMBEDDING_MODEL)
    vecteurs = np.asarray(
        _modele_embedding.encode(textes, normalize_embeddings=True),
        dtype=np.float32,
    )
    if vecteurs.ndim != 2 or vecteurs.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Dimension d'embedding inattendue : {vecteurs.shape}; "
            f"dimension attendue = {EMBEDDING_DIM}."
        )
    return vecteurs


def _net(texte):
    return texte.replace("_", " ")


def _avec_description(nom, description):
    return f"{nom} ({description})" if description else nom


def texte_triplet(t):
    """Construit le texte du triplet pour le reranking."""

    # Récupérer le sujet avec sa description
    sujet = _avec_description(
        t["subject"],
        t.get("subject_description", "")
    )

    # Récupérer l'objet avec sa description
    objet = _avec_description(
        t["object"],
        t.get("object_description", "")
    )

    # Utiliser le prédicat comme relation,
    # qu'il s'agisse d'une arête originale ou d'un pont
    relation = _net(t["predicate"])

    return f"{sujet}. Relation : {relation}. {objet}."


def scorer_triplets(triplets, question, embed_fn=None):
    """
    Reranking selon la similarité cosinus entre :
      - Phi(E) : embedding de l'arête enrichie
      - Phi(Q) : embedding de la question originale

    L'arête enrichie contient la description du sujet,
    la relation et la description de l'objet.
    """
    if not triplets:
        return []

    embed_fn = embed_fn or embed

    # 1. Construire les représentations textuelles des arêtes
    textes_aretes = [texte_triplet(t) for t in triplets]

    # 2. Calculer les embeddings des arêtes et de la question
    vecteurs_aretes = np.asarray(
        embed_fn(textes_aretes), dtype=np.float32
    )

    vecteur_question = np.asarray(
        embed_fn([question]), dtype=np.float32
    )

    # 3. Vérifier les dimensions
    if (
        vecteurs_aretes.ndim != 2
        or vecteur_question.ndim != 2
        or vecteur_question.shape[0] != 1
    ):
        raise ValueError(
            "La fonction d'embedding doit retourner des matrices 2D."
        )

    if vecteurs_aretes.shape[1] != vecteur_question.shape[1]:
        raise ValueError(
            "Dimensions incompatibles entre les embeddings des arêtes "
            "et celui de la question."
        )

    # 4. Normaliser les vecteurs pour calculer le cosinus
    normes_aretes = np.clip(
        np.linalg.norm(vecteurs_aretes, axis=1, keepdims=True),
        1e-12,
        None
    )

    norme_question = max(
        float(np.linalg.norm(vecteur_question[0])),
        1e-12
    )

    vecteurs_aretes = vecteurs_aretes / normes_aretes
    vecteur_question = vecteur_question[0] / norme_question

    # 5. Similarité cosinus entre chaque arête et la question
    scores = vecteurs_aretes @ vecteur_question

    # 6. Ajouter le score à chaque triplet
    return [
        dict(triplet, score=float(score))
        for triplet, score in zip(triplets, scores)
    ]


def _score(t):
    return t["score"] if t["score"] is not None else float("-inf")


def normaliser_texte(texte):
    """Normalise les espaces et la casse pour comparer les triplets."""
    return " ".join(str(texte).casefold().split())


def _cle_triplet(t):
    """Clé de triplet orientée : sujet, relation, objet.

    L'article représente les arêtes sous forme de triplets orientés. On ne
    fusionne donc pas automatiquement (A, r, B) avec (B, r, A).
    """
    # Les IDs évitent de fusionner deux entités distinctes ayant le même nom.
    sujet = t.get("subject_id") or normaliser_texte(t["subject"])
    objet = t.get("object_id") or normaliser_texte(t["object"])
    relation = normaliser_texte(t["predicate"])
    return (t["edge_type"], sujet, relation, objet)


def dedupliquer(triplets):
    """
    Déduplique les triplets (regroupe les triplets identiques),
    fusionne leurs provenances et marque les triplets communs
    à plusieurs perspectives sous [Across all].
    """

    # 1. Regrouper les triplets ayant la même clé
    groupes = {}

    for triplet in triplets:
        cle = _cle_triplet(triplet)
        groupes.setdefault(cle, []).append(triplet)

    # 2. Construire la liste des triplets dédupliqués
    resultat = []

    for groupe in groupes.values():

        # 3. Conserver le triplet ayant le meilleur score
        # Si les scores sont égaux, le premier triplet est conservé.
        meilleur = dict(max(groupe, key=_score))

        # 4. Identifier les perspectives dans lesquelles
        # ce même triplet apparaît
        perspectives = {t["perspective"] for t in groupe}

        # 5. Si le triplet apparaît dans plusieurs perspectives,
        # le classer sous [Across all]
        if len(perspectives) > 1:
            meilleur["perspective"] = ACROSS_ALL

        # 6. Fusionner les identifiants des sources
        # sans conserver de doublons
        sources = []

        for triplet in groupe:
            for source_id in triplet.get("source_ids", []):
                if source_id not in sources:
                    sources.append(source_id)

        meilleur["source_ids"] = sources

        # 7. Ajouter le triplet dédupliqué au résultat
        resultat.append(meilleur)

    # 8. Retourner la liste des triplets dédupliqués
    return resultat


def preparer_triplets(triplets, question, embed_fn=None):
    """Triplets bruts -> scorés (cosinus arête / question originale), dédupliqués,
    triés par score décroissant. Aucun triplet n'est supprimé (pas de seuil
    ni de top-k), comme dans l'article."""
    triplets = scorer_triplets(triplets, question, embed_fn)
    retenus = dedupliquer(triplets)
    retenus.sort(key=_score, reverse=True)
    return retenus


# --------------------------------------------------------------------------
# 8. Prompt (§4.4, annexe A.3) et réponse
# --------------------------------------------------------------------------
REPONSE_PROMPT = """---Role---
You are an expert assistant responding accurately and comprehensively to
user queries based on the provided Perspective-wise Knowledge Graph.

---Goal---
Synthesize a concise, accurate response that strictly adheres to the
provided graph and addresses the user's query from multiple perspectives.
Reflect and integrate the provided perspectives to cover the query fully.

---Instructions---
- Summarize the relevant information from the Perspective-wise Knowledge Graph.
- Clearly integrate the different perspectives and indicate each perspective
  when it contributes to the answer.
- Use precise and unambiguous language.
- Use general knowledge only when it clarifies the graph; do not introduce
  factual claims that are not explicitly stated or implied by the graph.
- Use Markdown formatting and answer in the same language as the user's question.
- Requested response format/length: {response_type}

---Constraints---
Do NOT fabricate information or introduce details not explicitly stated or
implied in the Perspective-wise Knowledge Graph.
Original relations come from the source graph. Inferred semantic links are
hypotheses; do not present them as independently verified facts.
If information is insufficient, clearly state the limitation instead of guessing.

---Question---
{question}


---Perspective-wise Knowledge Graph---
{triplets}
"""


def _lignes_groupees(triplets):
    groupes = {}

    # Regrouper les triplets par perspective
    for t in triplets:
        perspective = t.get("perspective") or "Unknown"
        groupes.setdefault(perspective, []).append(t)

    lignes = []

    # Parcourir les groupes en conservant leur ordre
    for perspective, elements in groupes.items():

        for t in elements:
            sujet = _avec_description(
                t["subject"],
                t.get("subject_description", "")
            )

            objet = _avec_description(
                t["object"],
                t.get("object_description", "")
            )

            relation = _net(str(t.get("predicate") or "related to"))

            # Identifier les ponts sémantiques
            if t["edge_type"] == EDGE_BRIDGE:
                relation = (
                    f"inferred semantic link "
                    f"({relation}; hypothesis, not document-verified)"
                )

            # Ajouter l'étiquette de perspective à chaque triplet
            etiquette = (
                "[Across all]"
                if perspective == ACROSS_ALL
                else f"[{perspective}]"
            )

            ligne = (
                f"{etiquette}: {sujet} is connected to {objet} "
                f"with {relation} relation."
            )

            # Ajouter les sources pour les relations originales
            if t["edge_type"] == EDGE_ORIGINAL and t.get("source_ids"):
                sources = ", ".join(t["source_ids"])
                ligne += f" [sources: {sources}]"

            lignes.append(ligne)

    return lignes


def construire_prompt(question, retenus,
                      response_type="concise and complete"):
    """
    Construit le prompt final à partir de la question
    et des triplets retenus, regroupés par perspective.
    """

    # Transformer les triplets en texte organisé par perspective
    texte = "\n".join(_lignes_groupees(retenus)) or "(No relevant triplets retrieved.)"

    # Insérer les données dans le prompt
    return REPONSE_PROMPT.format(
        question=question,
        triplets=texte,
        response_type=response_type
    )


def repondre(question, retenus,
             response_type="concise and complete"):
    """Question + triplets retenus -> réponse textuelle du LLM."""

    prompt = construire_prompt(
        question,
        retenus,
        response_type=response_type
    )

    return llm(prompt, json_mode=False)


# --------------------------------------------------------------------------
# 9. Point d'entrée
# --------------------------------------------------------------------------
def main(question_id):
    question = charger_question(question_id)

    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"La question {question_id} est vide ou invalide.")

    print(f"Question {question_id} : {question}\n")

    # 1. Perspectives (m x n sous-questions), relues dans results/ si valides
    perspectives = charger_perspectives(question_id)
    print(json.dumps(perspectives, indent=2, ensure_ascii=False))

    # 2. Récupération + réorganisation (M2)
    print("\nRécupération et réorganisation des graphes (M2)...")
    graphes = recuperer_graphes(perspectives)

    resume = {nom: resumer_graphe(g) for nom, g in graphes.items()}

    print("\n===== RÉSUMÉ PAR PERSPECTIVE =====")
    for nom, chiffres in resume.items():
        print(f"- {nom} : {chiffres}")

    sauvegarder(resume, DOSSIER_RESUMES / f"resume_graphes_{question_id}.json")

    # 3. Visualisation des graphes réorganisés par M2
    print("\n===== VISUALISATION DES GRAPHES M2 =====")
    chemins_graphes = visualiser_graphes(graphes, question, question_id)
    print(f"{len(chemins_graphes)} graphes visualisés.")

    # 4. Graphes -> triplets
    triplets = []
    for nom, graphe in graphes.items():
        triplets += graphe_vers_triplets(graphe, nom)

    faits = sum(1 for t in triplets if t["edge_type"] == EDGE_ORIGINAL)
    print(f"\n{len(triplets)} triplets : {faits} faits du corpus, "
          f"{len(triplets) - faits} ponts sémantiques")

    sauvegarder(triplets, DOSSIER_TRIPLETS / f"triplets_{question_id}_brut.json")

    # 5. Reranking + dédup [Across all]
    print("\nReranking des triplets (chargement du modèle d'embedding)...")
    retenus = preparer_triplets(triplets, question)

    across_all = sum(1 for t in retenus if t["perspective"] == ACROSS_ALL)
    print(f"{len(retenus)} triplets après dédup ({across_all} '{ACROSS_ALL}')")

    # Affichage des 3 meilleurs triplets par perspective
    for nom in list(graphes) + [ACROSS_ALL]:
        sous_groupe = [t for t in retenus if t["perspective"] == nom]
        if not sous_groupe:
            continue
        print(f"\n{nom} :")
        for t in sous_groupe[:3]:
            score = f"{t['score']:.3f}" if t["score"] is not None else "  n/a"
            print(f"  {score} [{t['edge_type']}] "
                  f"{t['subject']} --{t['predicate']}--> {t['object']}")

    sauvegarder(retenus, DOSSIER_TRIPLETS / f"triplets_{question_id}.json")

    # 6. Prompt
    prompt_final = construire_prompt(question, retenus,
                                     response_type="concise and complete")
    sortie_prompt = DOSSIER_PROMPTS / f"prompt_{question_id}.txt"
    sortie_prompt.parent.mkdir(parents=True, exist_ok=True)
    sortie_prompt.write_text(prompt_final, encoding="utf-8")
    print(f"\nPrompt sauvegardé dans {sortie_prompt}")

    # 7. Réponse (mode dégradé si le LLM est indisponible)
    print("\nGénération de la réponse (LLM)...")
    try:
        reponse = repondre(question, retenus)
        mode = "complet"
    except (RuntimeError, ValueError) as e:
        print(f"\nMode dégradé : LLM indisponible ou réponse invalide ({e}).")
        print("Le prompt et le contexte ordonné sont sauvegardés ; "
              "aucune réponse générée.")
        reponse = ""
        mode = "degrade"

    resultat = {
        "question_id": question_id,
        "question": question,
        "mode": mode,
        "n_triplets": len(retenus),
        "answer": reponse,
    }

    if mode == "complet":
        print("\n===== RÉPONSE =====")
        print(reponse)

    sortie = DOSSIER_REPONSES / f"reponse_{question_id}.json"
    sauvegarder(resultat, sortie)
    print(f"\nRésultat sauvegardé dans {sortie}")


if __name__ == "__main__":
    _question_id = next(
        (a for a in sys.argv[1:] if not a.startswith("--")),
        "q3"
    )
    main(_question_id)