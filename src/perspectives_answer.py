"""perspectives_answer.py : partie M3 de ReGraphRAG.

Pour l'instant ce fichier contient la 1re brique de M3 :
    question  ->  perspectives + sous-questions (via LLM)  ->  JSON validé et sauvegardé

Format de sortie (contrat avec M2, voir retrieval_reorg.py) :
    {"Nom de la perspective": ["sous-question 1", "sous-question 2"], ...}

Les briques suivantes (triplets, reranking, prompt final, réponse) seront ajoutées
dans ce même fichier aux étapes suivantes.
"""
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai

# --------------------------------------------------------------------------
# 1. Configuration
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]      # racine du dépôt (src/ est dedans)
RESULTS = ROOT / "results"                      # figures, CSV, JSON produits
QUESTIONS = ROOT / "data" / "questions.json"    # les 5 questions de test (M1)

MODEL_LLM = "gemini-3.8-flash"                  # modèle Gemini utilisé pour M3
MIN_PERSPECTIVES, MAX_PERSPECTIVES = 2, 4       # bornes imposées au LLM et contrôlées
MAX_TENTATIVES_API = 5                          # nombre max d'appels si l'API est en panne
CODES_TEMPORAIRES = {429, 500, 503, 504}        # erreurs où réessayer a un sens
ATTENTE_INITIALE = 2                            # secondes, doublées à chaque échec

_client = None                                  # créé au premier appel (voir _get_client)


def _get_client():
    """Crée le client Gemini une seule fois, au moment où on en a besoin.

    Pourquoi pas en haut du fichier : si on importe ce module dans un test
    sans clé d'API, l'import ne doit pas planter.
    """
    global _client
    if _client is None:
        load_dotenv()                           # lit le fichier .env (jamais versionné)
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY est introuvable. Vérifiez votre fichier .env.")
        _client = genai.Client(api_key=api_key)
    return _client


# --------------------------------------------------------------------------
# 2. Appel au LLM
def llm(prompt):
    """Envoie un prompt à Gemini et renvoie la réponse JSON sous forme Python.

    Réessaie avec une attente croissante (2 s, 4 s, 8 s...) si l'API renvoie une
    erreur temporaire (429, 500, 503, 504). Toute autre erreur (400, clé absente...)
    est relancée tout de suite : réessayer ne servirait à rien.
    """
    for tentative in range(1, MAX_TENTATIVES_API + 1):
        try:
            response = _get_client().models.generate_content(
                model=MODEL_LLM,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            break
        except Exception as e:
            code = getattr(e, "code", None)     # les erreurs google-genai ont un .code
            if code not in CODES_TEMPORAIRES or tentative == MAX_TENTATIVES_API:
                raise
            attente = ATTENTE_INITIALE * 2 ** (tentative - 1)
            print(f"API indisponible (erreur {code}), nouvel essai dans {attente} s "
                  f"({tentative}/{MAX_TENTATIVES_API})")
            time.sleep(attente)

    if not response.text:                       # réponse vide ou bloquée par le LLM
        raise ValueError("Réponse vide du LLM.")
    return json.loads(response.text)
   


# --------------------------------------------------------------------------
# 3. Perspectives et sous-questions
# --------------------------------------------------------------------------
# Les accolades doubles {{ }} sont des accolades littérales : .format() utilise
# les accolades simples pour insérer {question}.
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
    """Contrôle que obj respecte le contrat de M2 : {str: [str, ...]}.

    json.loads garantit seulement que le texte est du JSON, pas qu'il a la bonne
    forme. Cette fonction ne corrige rien : elle lève ValueError si la forme
    est mauvaise, ce qui déclenche un nouvel essai dans generer_perspectives.
    """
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
    """Renvoie le texte de la question dont l'id est 'q1'... 'q5' (data/questions.json)."""
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    for q in questions:
        if q["id"] == question_id:
            return q["question"]
    raise KeyError(f"Question introuvable : {question_id}")


def sauvegarder(obj, chemin):
    """Écrit obj en JSON lisible (indenté, accents conservés). Crée le dossier si besoin."""
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------
# 5. Point d'entrée : python src/perspectives_answer.py [q1..q5]
# --------------------------------------------------------------------------
if __name__ == "__main__":
    question_id = sys.argv[1] if len(sys.argv) > 1 else "q3"
    question=charger_question(question_id)
    print(f"Question {question_id} : {question}")

    perspectives=generer_perspectives(question)
    print(json.dumps(perspectives, indent=2, ensure_ascii=False))

    sortie=RESULTS / f"perspectives_{question_id}.json"
    sauvegarder(perspectives, sortie)   
    print(f"\nSauvegardé dans {sortie}")