import os
import json
from urllib import response
from dotenv import load_dotenv
from google import genai


# Charger les variables d'environnement depuis .env
load_dotenv()

# Récupérer la clé API Gemini
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY est introuvable. Vérifiez votre fichier .env."
    )
# Initialiser le client Gemini
client=genai.Client(api_key=api_key)

#Fonction pour envoyer un prompt au LLM
def llm(prompt):
    response=client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
        config={
            "response_mime_type":"application/json"
        }
    )

# convertir le Json en dictionnaire Python
    return json.loads(response.text)

#tester la fonction llm
if __name__ == "__main__":

    prompt = """
    Explain the role of ICMP in computer networks.

    Return a JSON object with the following structure:

    {
        "question": "The original question",
        "answer": "A clear explanation",
        "sources": [],
        "metrics": {}
    }
    """

    try:
        resultat = llm(prompt)

        print("\n===== GEMINI RESPONSE =====")
        print(json.dumps(resultat, indent=4, ensure_ascii=False))

        print("\n===== ANSWER =====")
        print(resultat["answer"])

    except Exception as e:
        print(f"Erreur lors de l'appel à Gemini : {e}")

    finally:
        client.close()