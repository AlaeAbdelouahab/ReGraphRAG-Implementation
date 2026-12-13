"""perspectives_answer.py : partie M3 de ReGraphRAG.

Chaîne M3 :
    1. question  ->  perspectives + sous-questions (via LLM)
    2. perspectives  ->  graphes réorganisés (M2)  ->  résumé chiffré
    3. graphes  ->  triplets (sujet, relation, objet) avec provenance
    4. triplets + question  ->  reranking (cosinus, question + sous-questions)
    5. triplets retenus  ->  prompt  ->  réponse du LLM (avec sources)

Format de sortie des perspectives (contrat avec M2) :
    {"Nom de la perspective": ["sous-question 1", "sous-question 2"], ...}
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

from src.contracts import EMBEDDING_MODEL       # noqa: E402

RESULTS = ROOT / "results"
DOSSIER_PERSPECTIVES = RESULTS / "perspectives"
DOSSIER_RESUMES = RESULTS / "resumes"
DOSSIER_TRIPLETS = RESULTS / "triplets"
DOSSIER_REPONSES = RESULTS / "reponses"
QUESTIONS = ROOT / "data" / "questions.json"
ARETES = ROOT / "data" / "processed" / "edges.json"

MODELES_LLM = ["gemini-3.8-flash", "gemini-3.8-flash-lite"] 
K_RECUPERATION = 15                             # nœuds récupérés par sous-question (M2)
TOP_K_TRIPLETS = 10                             # triplets gardés par perspective
MIN_PERSPECTIVES, MAX_PERSPECTIVES = 2, 4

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
def llm(prompt):
    """Envoie un prompt à Gemini et renvoie la réponse JSON sous forme Python.

    Essaie chaque modèle de MODELES_LLM ; réessaie avec une pause croissante
    sur les erreurs temporaires (429, 5xx) et les erreurs réseau.
    """
    derniere_erreur = None
    for modele in MODELES_LLM:
        for tentative in range(1, MAX_TENTATIVES_API + 1):
            try:
                response = _get_client().models.generate_content(
                    model=modele,
                    contents=prompt,
                    config={"response_mime_type": "application/json"},
                )
                if not response.text:
                    raise ValueError("Réponse vide du LLM.")
                return json.loads(response.text)
            except ValueError:
                raise
            except Exception as e:
                derniere_erreur = e
                code = getattr(e, "code", None)
                nom = type(e).__name__.lower()
                reseau = isinstance(e, (TimeoutError, ConnectionError, OSError)) \
                    or "timeout" in nom or "connect" in nom
                if code not in CODES_TRANSITOIRES and not reseau:
                    raise
                if tentative == MAX_TENTATIVES_API:
                    print(f"Modèle {modele} indisponible, essai du suivant...")
                    break
                pause = PAUSE_INITIALE * 2 ** (tentative - 1)
                print(f"API indisponible ({code or type(e).__name__}), "
                      f"nouvel essai dans {pause} s ({tentative}/{MAX_TENTATIVES_API})...")
                time.sleep(pause)
    raise RuntimeError(f"Tous les modèles ont échoué : {derniere_erreur}")


# --------------------------------------------------------------------------
# 3. Perspectives et sous-questions
# --------------------------------------------------------------------------
PERSPECTIVES_PROMPT = """You help a retrieval system answer a complex question,
whatever its topic.

Break the question below into {min_p} to {max_p} distinct PERSPECTIVES (different
angles from which the question can be examined, each covering a different aspect
of it). For each perspective, write 2 to 3 short, self-contained SUB-QUESTIONS
that can be searched independently, without needing the original question to be
understood. Use the same language as the question.

Question: {question}

Return ONLY a JSON object, with this exact structure and nothing else:
{{
  "Perspective name": ["sub-question 1", "sub-question 2"],
  "Another perspective": ["sub-question 1", "sub-question 2"]
}}
"""


def valider_perspectives(obj):
    """Contrôle que obj respecte le contrat de M2 : {str: [str, ...]}."""
    if not isinstance(obj, dict) or not obj:
        raise ValueError("Le résultat doit être un dictionnaire non vide.")
    if not MIN_PERSPECTIVES <= len(obj) <= MAX_PERSPECTIVES:
        raise ValueError(
            f"Attendu {MIN_PERSPECTIVES} à {MAX_PERSPECTIVES} perspectives, reçu {len(obj)}."
        )
    for nom, sous_questions in obj.items():
        if not isinstance(nom, str) or not nom.strip():
            raise ValueError("Nom de perspective invalide.")
        if not isinstance(sous_questions, list) or not sous_questions:
            raise ValueError(f"'{nom}' doit avoir une liste de sous-questions.")
        if not all(isinstance(q, str) and q.strip() for q in sous_questions):
            raise ValueError(f"'{nom}' contient une sous-question invalide.")
    return obj


def generer_perspectives(question, essais=3):
    """question -> perspectives validées. Réessaie si le format est mauvais."""
    prompt = PERSPECTIVES_PROMPT.format(
        question=question, min_p=MIN_PERSPECTIVES, max_p=MAX_PERSPECTIVES
    )
    derniere_erreur = None
    for i in range(1, essais + 1):
        try:
            return valider_perspectives(llm(prompt))
        except (ValueError, json.JSONDecodeError) as e:
            derniere_erreur = e
            print(f"Essai {i}/{essais} refusé : {e}")
    raise RuntimeError(f"Perspectives invalides après {essais} essais : {derniere_erreur}")


# --------------------------------------------------------------------------
# 4. Outils : charger une question, sauvegarder un résultat
# --------------------------------------------------------------------------
def charger_question(question_id):
    """Renvoie le texte de la question dont l'id est 'q1'... (data/questions.json)."""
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
# 5. Des perspectives aux graphes réorganisés (appel à M2)
# --------------------------------------------------------------------------
def charger_perspectives(question_id):
    """Perspectives relues dans results/ si elles existent, sinon générées."""
    chemin = DOSSIER_PERSPECTIVES / f"perspectives_{question_id}.json"
    if chemin.exists():
        return valider_perspectives(json.loads(chemin.read_text(encoding="utf-8")))
    perspectives = generer_perspectives(charger_question(question_id))
    sauvegarder(perspectives, chemin)
    return perspectives


def recuperer_graphes(perspectives, k=K_RECUPERATION):
    """perspectives {nom: [sous-questions]} -> {nom: graphe réorganisé} (travail de M2)."""
    from src.retrieval_reorg import process_all_perspectives
    return process_all_perspectives(perspectives, k=k)


def resumer_graphe(graphe):
    """Chiffres clés d'un graphe : nœuds, arêtes, ponts sémantiques, composantes."""
    ponts = sum(
        1 for _, _, donnees in graphe.edges(data=True)
        if donnees.get("edge_type") == "semantic_bridge"
    )
    return {
        "noeuds": graphe.number_of_nodes(),
        "aretes": graphe.number_of_edges(),
        "aretes_originales": graphe.number_of_edges() - ponts,
        "ponts_semantiques": ponts,
        "composantes": nx.number_connected_components(graphe),
    }


# --------------------------------------------------------------------------
# 6. Des graphes aux triplets
# --------------------------------------------------------------------------
def charger_sens_aretes(chemin=ARETES):
    """Retrouve le sens de chaque arête : {frozenset({a, b}): (sujet, objet)}."""
    aretes = json.loads(Path(chemin).read_text(encoding="utf-8"))
    sens = {}
    for a in aretes:
        sens.setdefault(frozenset((a["source"], a["target"])), (a["source"], a["target"]))
    return sens


def _creer_triplet(graphe, sujet_id, predicat, objet_id, perspective, edge_type, source_ids):
    """Un triplet = un dictionnaire. Les noms viennent des attributs des nœuds."""
    return {
        "subject": graphe.nodes[sujet_id]["name"],
        "predicate": predicat,
        "object": graphe.nodes[objet_id]["name"],
        "subject_id": sujet_id,
        "object_id": objet_id,
        "perspective": perspective,
        "edge_type": edge_type,
        "source_ids": list(source_ids),
        "score": None,
    }


def graphe_vers_triplets(graphe, perspective, sens=None):
    """Transforme un graphe réorganisé en liste de triplets.

    - "original"        : fait du corpus, avec source_ids (provenance)
    - "semantic_bridge" : hypothèse ajoutée par M2, source_ids vide
    Accepte le nouveau format (liste "relations") et l'ancien (une "relation").
    """
    triplets = []
    for u, v, donnees in graphe.edges(data=True):
        if donnees.get("edge_type") == "original" and "relations" in donnees:
            for rel in donnees["relations"]:
                triplets.append(_creer_triplet(
                    graphe, rel["source"], rel["relation"], rel["target"],
                    perspective, "original", rel["source_ids"]))
            continue
        if donnees.get("edge_type") == "original":
            if sens is None:
                sens = charger_sens_aretes()
            u, v = sens.get(frozenset((u, v)), (u, v))
        triplets.append(_creer_triplet(
            graphe, u, donnees["relation"], v, perspective,
            donnees["edge_type"], donnees.get("source_ids", [])))
    return triplets


# --------------------------------------------------------------------------
# 7. Reranking : noter chaque triplet par rapport à la question
# --------------------------------------------------------------------------
SEUIL_SCORE = 0.35
PREDICATS_GENERIQUES = {"is_type_of", "is_a", "has"}
POIDS_QUESTION = 0.5
MIN_PAR_PERSPECTIVE = 3
_modele_embedding = None


def embed(textes):
    """Liste de textes -> matrice de vecteurs normalisés."""
    global _modele_embedding
    if _modele_embedding is None:
        from sentence_transformers import SentenceTransformer
        _modele_embedding = SentenceTransformer(EMBEDDING_MODEL)
    return _modele_embedding.encode(textes, normalize_embeddings=True)


def texte_triplet(triplet):
    """Triplet -> phrase à encoder (les _ deviennent des espaces)."""
    s = triplet["subject"].replace("_", " ")
    p = triplet["predicate"].replace("_", " ")
    o = triplet["object"].replace("_", " ")
    return f"{s} {p} {o}"


def scorer_triplets(triplets, question, sous_questions=None, embed_fn=None):
    """score = POIDS * cos(question) + (1 - POIDS) * max cos(sous-questions)."""
    if not triplets:
        return []
    embed_fn = embed_fn or embed
    vecteurs = np.asarray(embed_fn([texte_triplet(t) for t in triplets]))
    score_question = vecteurs @ np.asarray(embed_fn([question]))[0]

    if sous_questions:
        vec_sq = np.asarray(embed_fn(list(sous_questions)))
        score_sq = (vecteurs @ vec_sq.T).max(axis=1)
        scores = POIDS_QUESTION * score_question + (1 - POIDS_QUESTION) * score_sq
    else:
        scores = score_question

    notes = [dict(t, score=float(sc)) for t, sc in zip(triplets, scores)]
    return sorted(notes, key=lambda t: t["score"], reverse=True)


def dedupliquer(triplets):
    """Un seul exemplaire de chaque (sujet, relation, objet), le mieux noté."""
    meilleurs = {}
    for t in triplets:
        cle = (t["subject_id"], t["predicate"], t["object_id"])
        if cle not in meilleurs or (t["score"] or 0) > (meilleurs[cle]["score"] or 0):
            meilleurs[cle] = t
    return list(meilleurs.values())


def selectionner_triplets(triplets, question, perspectives=None,
                          top_k=TOP_K_TRIPLETS, seuil=SEUIL_SCORE,
                          minimum=MIN_PAR_PERSPECTIVE, embed_fn=None):
    """Garde les meilleurs triplets de chaque perspective.

    Étapes : retirer les prédicats génériques -> noter -> seuil -> top_k
             -> filet de sécurité (minimum) -> dédupliquer.
    """
    perspectives = perspectives or {}
    par_perspective = {}
    for t in triplets:
        if t["predicate"] in PREDICATS_GENERIQUES:
            continue
        par_perspective.setdefault(t["perspective"], []).append(t)

    retenus = []
    for nom, groupe in par_perspective.items():
        notes = scorer_triplets(groupe, question, perspectives.get(nom), embed_fn)
        gardes = [t for t in notes if t["score"] >= seuil]
        if len(gardes) < minimum:
            gardes = notes[:minimum]
            print(f"Attention : perspective '{nom}' sous le seuil, "
                  f"{len(gardes)} meilleurs triplets gardés quand même.")
        retenus += gardes[:top_k]
    return dedupliquer(retenus)


# --------------------------------------------------------------------------
# 8. Prompt final et réponse
# --------------------------------------------------------------------------
REPONSE_PROMPT = """You answer a question using ONLY the knowledge-graph facts below.

Rules:
- Use only the facts that are relevant to the question; ignore the others.
- Cite the source of each fact you use with its document id, e.g. [d7].
- The section HYPOTHESES contains links suggested by semantic similarity. They are
  NOT verified facts: never state them as certain, and never cite a source for them.
- Where the question asks for a comparison, compare explicitly, aspect by aspect.
- If a part of the question is not covered by the facts, say so clearly instead of guessing.
- Answer in the same language as the question.

Question: {question}

FACTS (grouped by perspective):
{faits}

HYPOTHESES (unverified):
{hypotheses}

Return ONLY a JSON object with this structure and nothing else:
{{"answer": "your answer text", "sources_used": ["d2", "d5"], "missing": ["aspect not covered"]}}
"""


def _ligne_triplet(t):
    """Triplet -> texte lisible pour le prompt."""
    s = t["subject"].replace("_", " ")
    p = t["predicate"].replace("_", " ")
    o = t["object"].replace("_", " ")
    return f"{s} {p} {o}"


def construire_prompt(question, retenus):
    """Triplets retenus -> prompt. Faits (avec sources) et hypothèses séparés."""
    faits, hypotheses = {}, []
    for t in retenus:
        if t["edge_type"] == "semantic_bridge":
            hypotheses.append(f"- {_ligne_triplet(t)} (possibly related)")
        else:
            src = ", ".join(t["source_ids"]) or "no source"
            faits.setdefault(t["perspective"], []).append(f"- {_ligne_triplet(t)} [{src}]")
    texte_faits = "\n".join(
        f"[{nom}]\n" + "\n".join(lignes) for nom, lignes in faits.items()
    ) or "(none)"
    return REPONSE_PROMPT.format(
        question=question,
        faits=texte_faits,
        hypotheses="\n".join(hypotheses) or "(none)",
    )


def repondre(question, retenus):
    """question + triplets retenus -> {"answer", "sources_used", "missing"}."""
    reponse = llm(construire_prompt(question, retenus))
    if not isinstance(reponse, dict) or "answer" not in reponse:
        raise ValueError("Réponse du LLM sans champ 'answer'.")
    reponse.setdefault("sources_used", [])
    reponse.setdefault("missing", [])
    return reponse


# --------------------------------------------------------------------------
# 9. Point d'entrée : python src/perspectives_answer.py [q1..q6]
# --------------------------------------------------------------------------
def main(question_id):
    question = charger_question(question_id)
    print(f"Question {question_id} : {question}\n")

    perspectives = charger_perspectives(question_id)
    print(json.dumps(perspectives, indent=2, ensure_ascii=False))

    print("\nRécupération et réorganisation des graphes (M2)...")
    graphes = recuperer_graphes(perspectives)

    resume = {nom: resumer_graphe(g) for nom, g in graphes.items()}
    print("\n===== RÉSUMÉ PAR PERSPECTIVE =====")
    for nom, chiffres in resume.items():
        print(f"- {nom} : {chiffres}")
    sortie = DOSSIER_RESUMES / f"resume_graphes_{question_id}.json"
    sauvegarder(resume, sortie)
    print(f"\nRésumé sauvegardé dans {sortie}")

    triplets = []
    for nom, graphe in graphes.items():
        triplets += graphe_vers_triplets(graphe, nom)
    faits = sum(1 for t in triplets if t["edge_type"] == "original")
    print(f"\n{len(triplets)} triplets : {faits} faits du corpus, "
          f"{len(triplets) - faits} ponts sémantiques (hypothèses)")
    sortie = DOSSIER_TRIPLETS / f"triplets_{question_id}.json"
    sauvegarder(triplets, sortie)
    print(f"Triplets sauvegardés dans {sortie}")

    print("\nReranking des triplets (chargement du modèle d'embedding)...")
    retenus = selectionner_triplets(triplets, question, perspectives)
    for nom in graphes:
        print(f"\n{nom} : meilleurs triplets")
        for t in [x for x in retenus if x["perspective"] == nom][:3]:
            print(f"  {t['score']:.3f} [{t['edge_type']}] "
                  f"{t['subject']} --{t['predicate']}--> {t['object']}")
    sortie = DOSSIER_TRIPLETS / f"triplets_{question_id}_rerank.json"
    sauvegarder(retenus, sortie)
    print(f"\n{len(retenus)} triplets retenus, sauvegardés dans {sortie}")

    print("\nGénération de la réponse (LLM)...")
    reponse = repondre(question, retenus)
    print("\n===== RÉPONSE =====")
    print(reponse["answer"])
    print("\nSources :", reponse["sources_used"])
    print("Non couvert :", reponse["missing"])
    sortie = DOSSIER_REPONSES / f"reponse_{question_id}.json"
    sauvegarder({"question": question, **reponse}, sortie)
    print(f"Réponse sauvegardée dans {sortie}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "q3")