"""Compare chaque réponse du système au champ expected_answer de data/questions.json.

Mesures (sans API) :
  - similarite   : cosinus entre la réponse et la réponse attendue (même modèle d'embedding)
  - couverture   : part des mots clés de la réponse attendue retrouvés dans la réponse
  - sources      : documents cités contre supporting_doc_ids
Ce sont des indicateurs, pas un verdict : la grille humaine (0 à 2) reste la référence.

Usage : python comparer_reponses.py                 (variante article)
        python comparer_reponses.py sans_tri        (variante C)
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

QUESTIONS = ROOT / "data" / "questions.json"
DOSSIERS = [ROOT / "results" / "article" / "reponses", ROOT / "results" / "reponses"]
SORTIE = ROOT / "results" / "comparaison_reponses.csv"
CHAMPS_ATTENDUS = ("expected_answer", "answer", "reference", "gold_answer")
MOTS_VIDES = {"that", "with", "this", "from", "have", "which", "their", "there", "been",
              "were", "will", "also", "into", "than", "then", "such", "when", "where",
              "while", "uses", "used", "using", "does", "they", "them", "these", "those"}


def mots_cles(texte):
    mots = re.findall(r"[a-z0-9]+", texte.lower())
    return {m for m in mots if (len(m) >= 4 or any(c.isdigit() for c in m)) and m not in MOTS_VIDES}


def trouver_reponse(question_id, variante):
    suffixe = "" if variante == "article" else f"_{variante}"
    for dossier in DOSSIERS:
        chemin = dossier / f"reponse_{question_id}{suffixe}.json"
        if chemin.exists():
            return json.loads(chemin.read_text(encoding="utf-8"))
    return None


def main(variante="article"):
    from src.perspectives_answer import embed

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    print("Champs de questions.json :", sorted({k for q in questions for k in q}))
    lignes = []
    for q in questions:
        qid = q["id"]
        attendu = next((q[c] for c in CHAMPS_ATTENDUS if c in q), None)
        rep = trouver_reponse(qid, variante)
        if rep is None:
            print(f"{qid} : reponse absente (lancer python src/perspectives_answer.py {qid})")
            continue
        if attendu is None:
            print(f"{qid} : pas de reponse attendue dans questions.json")
            continue
        if isinstance(attendu, list):
            attendu = " ".join(map(str, attendu))
        texte = rep.get("answer", "")
        v = embed([texte, attendu])
        similarite = float(v[0] @ v[1]) if texte else 0.0
        cles = mots_cles(attendu)
        couverture = len(cles & mots_cles(texte)) / len(cles) if cles else 0.0
        citees = set(re.findall(r"\bd\d+\b", texte)) | set(rep.get("sources_used", []))
        attendues = set(q.get("supporting_doc_ids", []))
        lignes.append({
            "question_id": qid, "variante": variante, "mode": rep.get("mode", ""),
            "similarite": round(similarite, 3), "couverture_mots_cles": round(couverture, 3),
            "sources_attendues": " ".join(sorted(attendues)),
            "sources_citees": " ".join(sorted(citees)),
            "sources_manquantes": " ".join(sorted(attendues - citees)),
            "sources_en_plus": " ".join(sorted(citees - attendues)),
            "exactitude_0_2": "", "couverture_0_2": "", "coherence_0_2": "", "provenance_0_2": "",
        })
        print(f"{qid} : similarite={similarite:.2f}  couverture={couverture:.0%}  "
              f"sources manquantes={sorted(attendues - citees)}")
    if lignes:
        existe = SORTIE.exists()
        with open(SORTIE, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(lignes[0]))
            if not existe:
                w.writeheader()
            w.writerows(lignes)
        print(f"\n{len(lignes)} lignes ajoutees a {SORTIE}")
        print("A remplir a la main : colonnes *_0_2 (grille du guide).")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "article")