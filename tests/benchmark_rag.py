"""Controlled exploratory benchmark. Run: python tests/benchmark_rag.py --questions q1"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import networkx as nx
from src import perspectives_answer as m3
from src import retrieval_reorg as m2

MODEL = 'gemini-3.5-flash-lite'
BUDGET = 10000  # characters, not tokens
K = 15
OUT = ROOT / 'results' / 'benchmark_rag'
VARIANTS = ('naive_rag', 'graph_rag', 'regraph_rag')
STOP = set('that with this from have which their there been were will also into than then such when where while uses used using does they them these those'.split())


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def pack(lines):
    chosen = []
    size = 0
    for line in lines:
        extra = len(line) + bool(chosen)
        if size + extra <= BUDGET:
            chosen.append(line)
            size += extra
    return '\n'.join(chosen)


def chunks(docs):
    # Fixed 100-word windows, 20-word overlap; short enough for MiniLM.
    result = []
    for doc in docs:
        words = doc['text'].split()
        for i in range(0, len(words), 80):
            result.append(f"[{doc['doc_id']}] " + ' '.join(words[i:i+100]))
            if i + 100 >= len(words):
                break
    return result


def triplet_lines(triplets):
    for t in triplets:
        text = m3.texte_triplet(t)
        if t['edge_type'] == 'semantic_bridge':
            yield f'HYPOTHESIS (unverified): {text}'
        else:
            yield f"[{', '.join(t['source_ids'])}] {text}"


def context_for(variant, q, passages, vectors, fresh):
    question = q['question']
    if variant == 'naive_rag':
        scores = vectors @ m3.embed([question])[0]
        return pack([passages[i] for i in scores.argsort()[::-1]]), 0.0
    if variant == 'graph_rag':
        fragments = m2.retrieve_fragments_for_perspective([question], k=K)
        graph = nx.Graph()
        for fragment in fragments:
            graph = nx.compose(graph, fragment)
        triplets = m3.graphe_vers_triplets(graph, 'Question')
        ranked = sorted(
            m3.scorer_triplets(triplets, question),
            key=lambda t: t["score"],
            reverse=True
        )
        return pack(triplet_lines(ranked)), 0.0
    start = perf_counter()
    perspectives = (m3.generer_perspectives(question) if fresh else
                    m3.valider_perspectives(read(ROOT / 'results' / 'perspectives' / f"perspectives_{q['id']}.json")))
    perspective_s = perf_counter() - start
    graphs = m3.recuperer_graphes(perspectives, k=K)
    triplets = [t for name, graph in graphs.items() for t in m3.graphe_vers_triplets(graph, name)]
    ranked = m3.preparer_triplets(triplets, question)
    # Preserve perspective grouping and existing selection order.
    return pack(triplet_lines(ranked)), perspective_s


def words(text):
    return {w for w in re.findall(r'[a-z0-9]+', text.lower()) if (len(w)>=4 or any(c.isdigit() for c in w)) and w not in STOP}


def ratio(n, d):
    return n/d if d else None


def evaluate(q, answer, context):
    text = answer['answer']
    expected = q.get('expected_answer')
    cited = set(re.findall(r'\bd\d+\b', text)) | set(answer['sources_used'])
    gold = set(q.get('supporting_doc_ids', []))
    available = set(re.findall(r'\bd\d+\b', context))
    sim = coverage = None
    if expected:
        v = m3.embed([text, expected])
        sim = float(v[0] @ v[1]) if text else 0.0
        coverage = ratio(len(words(expected) & words(text)), len(words(expected)))
    return dict(similarity=sim, keyword_recall=coverage,
                source_recall=ratio(len(cited & gold), len(gold)) if expected else None,
                source_precision=ratio(len(cited & gold), len(cited)) if expected else None,
                unsupported_citations=' '.join(sorted(cited-available)),
                sources_cited=' '.join(sorted(cited)), missing='; '.join(answer['missing']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--questions', nargs='+', default=[f'q{i}' for i in range(1,7)])
    parser.add_argument('--fresh', action='store_true', help='Generate new perspectives; include API latency')
    args = parser.parse_args()
    out = OUT / ('fresh' if args.fresh else 'cached')
    out.mkdir(parents=True, exist_ok=True)
    m3.MODELES_LLM = [MODEL]  # no fallback to a different model
    questions = [q for q in read(ROOT/'data/questions.json') if q['id'] in args.questions]
    if len(questions) != len(set(args.questions)):
        raise ValueError('Unknown question ID')
    docs = read(ROOT/'data/raw/documents.json')
    start = perf_counter()
    passages = chunks(docs)
    vectors = m3.embed(passages)
    m2.embed_query('warmup')
    print(f'Offline indexing and warmup: {perf_counter()-start:.2f}s; {len(passages)} chunks')
    rows = []
    for q in questions:
        for variant in VARIANTS:
            print(f"{q['id']} | {variant}", flush=True)
            start = perf_counter()
            context, perspective_s = context_for(variant, q, passages, vectors, args.fresh)
            retrieval_s = perf_counter()-start
            prompt = ('Answer using ONLY the evidence below. Cite document IDs for every factual claim. '
                      'Hypotheses are unverified and must not be presented as facts. '
                      'Address every aspect of the question, explicitly compare when requested, '
                      'and state missing information rather than guessing. Answer in the question language. '
                      'Return JSON with answer (string), sources_used (list of document IDs), missing (list of strings).\n'
                      f"Question: {q['question']}\nEvidence:\n{context}")
            start = perf_counter()
            answer = m3.llm(prompt)
            generation_s = perf_counter()-start
            if not isinstance(answer, dict) or not isinstance(answer.get('answer'), str):
                raise ValueError('Invalid answer JSON')
            for key in ('sources_used','missing'):
                answer.setdefault(key, [])
                if not isinstance(answer[key], list) or not all(isinstance(x,str) for x in answer[key]):
                    raise ValueError(f'Invalid {key}')
            row = dict(question=q['id'], variant=variant, model=MODEL, context_chars=len(context),
                       perspective_s=perspective_s, retrieval_s=retrieval_s, generation_s=generation_s,
                       total_s=retrieval_s+generation_s, **evaluate(q, answer, context),
                       factual_0_2='', completeness_0_2='', faithfulness_0_2='')
            m3.sauvegarder(dict(question=q['question'], context=context, prompt=prompt, response=answer, metrics=row), out/f"{q['id']}_{variant}.json")
            rows.append(row)
            with (out/'details.csv').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            print(answer['answer'], flush=True)
    summary=[]
    for variant in VARIANTS:
        subset=[r for r in rows if r['variant']==variant]
        s=dict(variant=variant, questions=len(subset))
        for key in ('similarity','keyword_recall','source_recall','source_precision','context_chars','retrieval_s','generation_s','total_s'):
            vals=[r[key] for r in subset if r[key] is not None]
            s['mean_'+key]=round(mean(vals),4) if vals else None
        summary.append(s)
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print(f'Results: {out}')


if __name__ == '__main__':
    main()
