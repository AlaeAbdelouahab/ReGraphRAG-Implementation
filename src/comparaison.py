import json
from pathlib import Path

CHAMPS_ATTENDUS = ("expected_answer", "answer", "reference", "expected", "gold_answer")

questions = json.load(open("data/questions.json", encoding="utf-8"))
print("Champs disponibles :", sorted({k for q in questions for k in q}))

for q in questions:
    qid = q["id"]
    chemin = Path(f"results/reponses/reponse_{qid}.json")
    print("\n" + "=" * 70)
    print(qid, ":", q["question"])
    if not chemin.exists():
        print("  -> réponse absente : lance python src/perspectives_answer.py", qid)
        continue
    rep = json.load(open(chemin, encoding="utf-8"))

    attendues = set(q.get("supporting_doc_ids", []))
    utilisees = set(rep.get("sources_used", []))
    if attendues:
        print("  Sources attendues :", sorted(attendues))
        print("  Sources utilisées :", sorted(utilisees))
        print("  Manquantes        :", sorted(attendues - utilisees))
        print("  En plus           :", sorted(utilisees - attendues))

    for champ in CHAMPS_ATTENDUS:
        if champ in q:
            print(f"\n  ATTENDU ({champ}) :\n  {q[champ]}")
            break
    else:
        print("\n  (pas de réponse attendue dans questions.json)")

    print("\n  OBTENU :\n ", rep["answer"])
    print("  Non couvert :", rep.get("missing", []))