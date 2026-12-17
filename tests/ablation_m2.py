"""Run from repository root: python tests/ablation_m2.py"""
import csv
import json
import sys
from pathlib import Path
from time import perf_counter
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import networkx as nx
from src import retrieval_reorg as m2

K = 15
OUT = ROOT / 'results' / 'ablation_m2'


def stats(graph):
    original = [d for _, _, d in graph.edges(data=True) if d.get('edge_type') != 'semantic_bridge']
    bridges = [d for _, _, d in graph.edges(data=True) if d.get('edge_type') == 'semantic_bridge']
    scores = [float(d['similarity']) for d in bridges]
    return dict(nodes=graph.number_of_nodes(), edges=graph.number_of_edges(),
                components=nx.number_connected_components(graph), original_edges=len(original),
                original_relations=sum(len(d.get('relations') or []) or 1 for d in original),
                bridges=len(bridges), bridge_mean_cosine=mean(scores) if scores else '',
                bridge_min_cosine=min(scores) if scores else '')


def signature(g):
    return set(g), {frozenset((u,v)) for u,v in g.edges()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, bridge_rows = [], []
    m2.embed_query('warmup')
    for q in range(1,7):
        qid = f'q{q}'
        path = ROOT / 'results' / 'perspectives' / f'perspectives_{qid}.json'
        perspectives = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(perspectives, dict) or not all(isinstance(v,list) and v and all(isinstance(s,str) for s in v) for v in perspectives.values()):
            raise ValueError(f'Unexpected perspective format: {path}')
        for name, queries in perspectives.items():
            start = perf_counter()
            fragments = m2.retrieve_fragments_for_perspective(queries, k=K)
            a = nx.Graph()
            for fragment in fragments:
                a = nx.compose(a, fragment)
            retrieval_ms = (perf_counter()-start)*1000
            start = perf_counter()
            b = m2.merge_using_dijkstra(m2.G, fragments)
            dijkstra_ms = (perf_counter()-start)*1000
            start = perf_counter()
            c = m2.merge_using_similarity(b)
            similarity_ms = (perf_counter()-start)*1000
            assert set(a) <= set(b) == set(c), 'Node preservation failed'
            assert signature(a)[1] <= signature(b)[1] <= signature(c)[1], 'Edge preservation failed'
            assert nx.number_connected_components(c) <= nx.number_connected_components(b) <= nx.number_connected_components(a)
            assert c.number_of_nodes() and nx.is_connected(c), 'Final graph disconnected or empty'
            assert signature(c) == signature(m2.reorganize_graph(m2.G, fragments)), 'Full pipeline mismatch'
            for u,v,d in c.edges(data=True):
                if d.get('edge_type') == 'semantic_bridge':
                    assert not d.get('source_ids'), 'Bridge must not claim source evidence'
                    bridge_rows.append(dict(question=qid,perspective=name,source=u,target=v,cosine=d['similarity']))
            for label,g,elapsed in [('A_retrieval',a,retrieval_ms),('B_dijkstra',b,retrieval_ms+dijkstra_ms),('C_full',c,retrieval_ms+dijkstra_ms+similarity_ms)]:
                row = dict(question=qid,perspective=name,configuration=label,k=K,**stats(g),added_nodes=g.number_of_nodes()-a.number_of_nodes(),elapsed_ms=round(elapsed,3))
                rows.append(row)
                print(f'{qid} | {name} | {label}: nodes={row["nodes"]}, edges={row["edges"]}, components={row["components"]}, bridges={row["bridges"]}, ms={elapsed:.2f}')
    def save(name, records, fields):
        with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(records)
    save('details.csv',rows,list(rows[0]))
    save('bridges.csv',bridge_rows,['question','perspective','source','target','cosine'])
    summary=[]
    for label in ['A_retrieval','B_dijkstra','C_full']:
        subset=[r for r in rows if r['configuration']==label]
        summary.append(dict(configuration=label,perspectives=len(subset),connected=sum(r['components']==1 for r in subset),**{f'total_{key}':sum(r[key] for r in subset) for key in ['nodes','edges','components','original_edges','original_relations','bridges']},mean_ms=round(mean(r['elapsed_ms'] for r in subset),3)))
    save('summary.csv',summary,list(summary[0]))
    print('\nSUMMARY (counts are sums across perspectives)')
    for row in summary: print(row)
    print(f'\nAll structural assertions passed. CSV files: {OUT}')

if __name__ == '__main__':
    main()
