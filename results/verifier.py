import json
for q in ["q1", "q2", "q3", "q4", "q5","q6"]:
    d = json.load(open(f"results/triplets/triplets_{q}_rerank.json", encoding="utf-8"))
    print(f"\n{q} : {len(d)} triplets, {sum(t['edge_type']=='semantic_bridge' for t in d)} ponts")
    for t in d:
        print(f"  {t['score']:.2f} [{t['perspective'][:20]}] {t['subject']} {t['predicate']} {t['object']}")