"""Retrieval, original-path recovery, and semantic reconnection.
   Run the manual diagnostic tests from the project root with:
   python -m src.retrieval_reorg
"""
import heapq

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer

from src.corpus_graph import load_graph_and_embeddings


#load the original knowledge graph and its aligned, normalized node embeddings
G, emb, node_index = load_graph_and_embeddings(
    "data/processed_merged"
)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

#Semantic retrieval and fragment construction

def embed_query(query):
    """Encode a query as a normalized vector in the node embedding space"""
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )
    return query_embedding


def compute_similarity(query_embedding, node_embeddings):
    """Compute cosine similarity between the query and all node embeddings."""
    scores = node_embeddings @ query_embedding
    return scores

 
def retrieve_nodes(query, k=5):
    """Top-K retrieval, return top-k node IDs and their cosine similarity scores"""
    query_embedding = embed_query(query)

    scores = compute_similarity(query_embedding, emb)

    top_indices = np.argsort(scores)[::-1][:k]

    index_to_node = {
        index: node for node, index in node_index.items()
    }

    retrieved_nodes = []

    for i in top_indices:
        node_id = index_to_node[i]

        retrieved_nodes.append({
            "node_id": node_id,
            "score": float(scores[i])
        })

    return retrieved_nodes


def build_fragments(retrieved_nodes):
    """sub-graphs preserving existing edges between retrieved nodes"""
    selected_ids = [
        node["node_id"] for node in retrieved_nodes
    ]

    subgraph = G.subgraph(selected_ids).copy()

    fragments = [
        subgraph.subgraph(component).copy()
        for component in nx.connected_components(subgraph)
    ]

    return fragments


#Graph reorganization - original paths (Djiktsra)
def dijkstra(graph, source, target):
    """Return a shortest path and its cost
    Return (None, inf) if the target is unreachable.
    """
    distances = {
        node: float("inf") for node in graph.nodes()
    }

    previous = {
        node: None for node in graph.nodes()
    }

    distances[source] = 0
    
    queue = [(0, source)]

    while queue:

        current_distance, current_node = heapq.heappop(queue)

        if current_distance > distances[current_node]:
            continue

        if current_node == target:
            break

        for neighbor in graph.neighbors(current_node):

            weight = graph[current_node][neighbor]["weight"]

            new_distance = current_distance + weight

            if new_distance < distances[neighbor]:

                distances[neighbor] = new_distance

                previous[neighbor] = current_node

                heapq.heappush(queue, (new_distance, neighbor))

    if distances[target] == float("inf"):
        return None, float("inf")

    path = []

    current = target

    while current is not None:

        path.append(current)

        current = previous[current]

    path.reverse()

    return path, distances[target]


def shortest_path_between_fragments(graph, fragment1, fragment2):
    """Find the minimum-cost original path between any two fragment nodes"""
    best_path = None
    best_distance = float("inf")

    for u in fragment1.nodes():

        for v in fragment2.nodes():

            path, distance = dijkstra(graph, u, v)

            if distance < best_distance:

                best_distance = distance
                best_path = path

    return best_path, best_distance


def find_candidate_paths(graph, fragments):
    """Collect all reachable fragment-pair paths, sorted by increasing cost"""
    candidates = []

    for i in range(len(fragments)):

        for j in range(i + 1, len(fragments)):

            path, distance = shortest_path_between_fragments(
                graph,
                fragments[i],
                fragments[j]
            )

            if path is not None:

                candidates.append({
                    "fragment_i": i,
                    "fragment_j": j,
                    "path": path,
                    "distance": distance
                })

    candidates.sort(key=lambda c: c["distance"])

    return candidates


def merge_using_dijkstra(graph, fragments):
    """Reconnect fragments through original paths wherever possible"""
    merged_graph = nx.Graph()

    for fragment in fragments:
        merged_graph = nx.compose(merged_graph, fragment)

    candidates = find_candidate_paths(graph, fragments)

    for candidate in candidates:

        path = candidate["path"]

        source = path[0]
        target = path[-1]

        if nx.has_path(merged_graph, source, target):
            continue

        for node in path:
            merged_graph.add_node(
                node, **graph.nodes[node]
            )

        for u, v in zip(path[:-1], path[1:]):
            merged_graph.add_edge(
                u, v, **graph.edges[u, v]
            )

    return merged_graph


#Graph reorganization - semantic bridges
def most_similar_nodes(fragment1, fragment2):
    """Find highest-cosine node pair across two fragments"""
    best_pair = None
    best_similarity = -float("inf")

    for u in fragment1.nodes():

        for v in fragment2.nodes():

            emb_u = emb[node_index[u]]
            emb_v = emb[node_index[v]]

            similarity = float(np.dot(emb_u, emb_v))

            if similarity > best_similarity:

                best_similarity = similarity
                best_pair = (u, v)

    return best_pair, best_similarity


def find_best_semantic_connection(merged_graph):
    """Find the best semantic bridge across all current components"""
    components = list(nx.connected_components(merged_graph))

    fragments = [
        merged_graph.subgraph(component)
        for component in components
    ]

    best_pair = None
    best_similarity = -float("inf")

    for i in range(len(fragments)):

        for j in range(i + 1, len(fragments)):

            pair, similarity = most_similar_nodes(
                fragments[i],
                fragments[j]
            )

            if similarity > best_similarity:

                best_similarity = similarity
                best_pair = pair

    return best_pair, best_similarity



def merge_using_similarity(merged_graph):
    """Connect remaining components using explicitly labeled semantic bridges"""
    result_graph = merged_graph.copy()

    while nx.number_connected_components(result_graph) > 1:

        pair, similarity = find_best_semantic_connection(
            result_graph
        )

        if pair is None:
            break

        u, v = pair

        description = (
            result_graph.nodes[u]["description"]
            + " "
            + result_graph.nodes[v]["description"]
        )

        result_graph.add_edge(
            u,
            v,
            relation="semantically_related_to",
            edge_type="semantic_bridge",
            similarity=similarity,
            description=description,
            source_ids=[]
        )

    return result_graph


#Combine graph reorganization

def reorganize_graph(graph, fragments):
    """Apply topology-based merging first, then semantic merging"""
    graph_after_dijkstra = merge_using_dijkstra(
        graph, fragments
    )

    final_graph = merge_using_similarity(
        graph_after_dijkstra
    )

    return final_graph


# 5. Manual diagnostic tests

def _print_graph_stats(graph):
    """Print common graph metrics for the manual tests below."""
    print("Nodes:", graph.number_of_nodes())
    print("Edges:", graph.number_of_edges())
    print("Components:", nx.number_connected_components(graph))


# Multi-perspective retrieval and reorganization

def remove_duplicate_fragments(fragments):
    """Remove fragments containing identical sets of node IDs."""

    unique_fragments = []
    seen_fragments = set()

    for fragment in fragments:

        signature = frozenset(fragment.nodes())

        if signature not in seen_fragments:

            seen_fragments.add(signature)
            unique_fragments.append(fragment)

    return unique_fragments


def retrieve_fragments_for_perspective(subqueries, k=5):
    """Retrieve unique graph fragments from all subqueries
    belonging to one perspective."""

    all_fragments = []

    for subquery in subqueries:

        retrieved_nodes = retrieve_nodes(subquery, k)

        fragments = build_fragments(retrieved_nodes)

        all_fragments.extend(fragments)

    unique_fragments = remove_duplicate_fragments(
        all_fragments
    )

    return unique_fragments


def process_perspective(subqueries, k=5):
    """Retrieve and reorganize all fragments associated
    with a single perspective."""

    fragments = retrieve_fragments_for_perspective(
        subqueries, k
    )

    final_graph = reorganize_graph(G, fragments)

    return final_graph


def process_all_perspectives(perspectives, k=5):
    """Retrieve and reorganize each perspective independently.

    Return a dictionary mapping each perspective to its
    reorganized graph.
    """

    reorganized_graphs = {}

    for perspective, subqueries in perspectives.items():

        final_graph = process_perspective(subqueries, k)

        reorganized_graphs[perspective] = final_graph

    return reorganized_graphs


#testing
if __name__ == "__main__":
    # TEST 1: Semantic retrieval and initial fragment construction.
    # Retrieve the five most relevant nodes for an actual query and inspect
    # the connected components of their induced subgraph.
    # Expected on the current corpus: five nodes, two edges, three fragments.
    query = "How does ICMP work in IPv4?"
    results = retrieve_nodes(query, k=5)

    for result in results:
        print(result)

    fragments = build_fragments(results)
    print("\nNumber of fragments:", len(fragments))

    for i, fragment in enumerate(fragments):
        print("\nFragment", i + 1)
        print("Nodes:", list(fragment.nodes()))
        print("Edges:", list(fragment.edges()))

    # TEST 2: Candidate path generation and Dijkstra-based merging.
    # Check that all reachable fragment pairs have a shortest-path candidate,
    # sorted by cost, and that redundant paths are skipped during merging.
    # Expected: costs 3, 5, 9; the merged graph has 11 nodes, 10 edges,
    # and one connected component. All recovered edges are original edges.
    candidates = find_candidate_paths(G, fragments)
    print("\nNumber of candidate paths:", len(candidates))

    for candidate in candidates:
        print(candidate)

    merged_graph = merge_using_dijkstra(G, fragments)
    print("\nAfter Dijkstra reorganization:")    

    _print_graph_stats(merged_graph)
    print("Nodes list:", list(merged_graph.nodes()))
    print("Edges list:", list(merged_graph.edges()))

    # TEST 3: Dijkstra's behavior for unreachable nodes.
    # These nodes belong to different global components, so no original
    # path exists. Nevertheless, their embeddings have a cosine score.
    # Expected: None, infinity, and a similarity of approximately 0.3061.
    u = "wireless_subsystem"
    v = "wireless_device_drivers"
    path, distance = dijkstra(G, u, v)
    print("\nDisconnected nodes test:")
    print("Path:", path)
    print("Distance:", distance)

    emb_u = emb[node_index[u]]
    emb_v = emb[node_index[v]]
    similarity = np.dot(emb_u, emb_v)
    print("Cosine similarity:", similarity)

    # TEST 4: Identify the best semantic connection between two fragments.
    # Manually select two separate global components to isolate this test
    # from query retrieval. Compare all 4 x 2 cross-fragment node pairs.
    # Expected: layer_2 and mac80211, with a similarity of about 0.4423.
    fragment_a = G.subgraph([
        "hwmp",
        "layer_2",
        "mesh_networking",
        "wireless_subsystem"
    ]).copy()

    fragment_b = G.subgraph([
        "mac80211",
        "wireless_device_drivers"
    ]).copy()

    pair, similarity = most_similar_nodes(fragment_a, fragment_b)
    print("\nBest semantic connection:")
    print("Node pair:", pair)
    print("Cosine similarity:", similarity)

    # TEST 5: Check the component-level search on the same disconnected graph.
    # The global search should return the same pair and score as Test 4,
    # because this test graph has exactly two connected components.
    test_graph = nx.compose(fragment_a, fragment_b)
    print("\nComponents before semantic merging:",
          nx.number_connected_components(test_graph))

    pair, similarity = find_best_semantic_connection(test_graph)
    print("Globally best pair:", pair)
    print("Best similarity:", similarity)

    # TEST 6: Generate a semantic bridge and verify its metadata.
    # Expected: six nodes remain, edges increase from four to five,
    # and components decrease from two to one. Exactly one new edge is
    # labeled semantic_bridge, with no direct corpus evidence (source_ids=[]).
    final_graph = merge_using_similarity(test_graph)
    print("\nAfter semantic reorganization:")
    _print_graph_stats(final_graph)
    print("\nGenerated semantic bridges:")

    for u, v, data in final_graph.edges(data=True):
        if data["edge_type"] == "semantic_bridge":
            print(u, "--", v)
            print(data)

    # TEST 7: Run both phases on the original ICMP query.
    # Verify that the semantic phase adds no bridges when Dijkstra already
    # achieves connectivity. Expected: 11 nodes, 10 edges, one component.
    reorganized_graph = reorganize_graph(G, fragments)
    print("\nComplete graph reorganization:")
    _print_graph_stats(reorganized_graph)

    semantic_bridges = [
        (u, v)
        for u, v, data in reorganized_graph.edges(data=True)
        if data["edge_type"] == "semantic_bridge"
    ]
    print("Semantic bridges:", semantic_bridges)

    # TEST 8: Exercise both merging phases in a single controlled scenario.
    # Select four nodes across three original global components, bypassing
    # semantic retrieval to guarantee the need for both merging phases.
    # Dijkstra should recover the IPv4-to-IPv4-packet path, leaving three
    # components. Semantic merging should then add exactly two bridges.
    # Expected: 4 initial fragments -> 3 components -> 1 component;
    # final graph: eight nodes, seven edges, two semantic bridges.
    mixed_nodes = [
        {"node_id": "ipv4"},
        {"node_id": "ipv4_packet"},
        {"node_id": "layer_2"},
        {"node_id": "mac80211"}
    ]
    mixed_fragments = build_fragments(mixed_nodes)
    print("\n--- MIXED REORGANIZATION TEST ---")
    print("Initial fragments:", len(mixed_fragments))

    mixed_dijkstra = merge_using_dijkstra(G, mixed_fragments)
    print("\nAfter Dijkstra:")
    _print_graph_stats(mixed_dijkstra)

    mixed_final = reorganize_graph(G, mixed_fragments)
    print("\nAfter complete reorganization:")
    _print_graph_stats(mixed_final)
    print("\nSemantic bridges:")

    for u, v, data in mixed_final.edges(data=True):
        if data["edge_type"] == "semantic_bridge":
            print(u, "--", v, "| Similarity:", data["similarity"])

    # TEST 9: Duplicate fragment removal.
    # Simulate multiple subqueries retrieving identical fragments.
    # Repeated fragments must be removed without losing distinct ones.
    # Expected: six input fragments and three unique fragments.

    repeated_fragments = fragments + fragments

    unique_fragments = remove_duplicate_fragments(
        repeated_fragments
    )

    print("\n--- DUPLICATE FRAGMENT REMOVAL TEST ---")
    print("Before removal:", len(repeated_fragments))
    print("After removal:", len(unique_fragments))

    # TEST 10: Retrieval across multiple subqueries.
    # Simulate the subqueries generated for a single perspective.
    # Each subquery is processed independently using Top-K retrieval.
    # Their fragments are collected and identical fragments are removed.
    # The first subquery is deliberately repeated to test deduplication.

    subqueries = [
        "How does ICMP work in IPv4?",
        "What is the role of ICMP in network communication?",
        "How does ICMP work in IPv4?"
    ]

    perspective_fragments = retrieve_fragments_for_perspective(
        subqueries, k=5
    )

    print("\n--- MULTIPLE SUBQUERIES TEST ---")
    print("Number of subqueries:", len(subqueries))
    print("Unique fragments:", len(perspective_fragments))

    for i, fragment in enumerate(perspective_fragments):

        print("\nFragment", i + 1)
        print("Nodes:", list(fragment.nodes()))
        print("Edges:", list(fragment.edges()))

    # TEST 11: Complete processing of a single perspective.
    # Reuse the subqueries from Test 10 to validate the complete
    # pipeline, from semantic retrieval to graph reorganization.
    # Verify that all retrieved nodes are preserved and that the
    # final graph contains exactly one connected component.

    perspective_graph = process_perspective(
        subqueries, k=5
    )

    print("\n--- SINGLE PERSPECTIVE PROCESSING TEST ---")

    _print_graph_stats(perspective_graph)

    print("Nodes list:", list(perspective_graph.nodes()))
    print("Edges list:", list(perspective_graph.edges()))

    semantic_bridges = [
        (u, v)
        for u, v, data in perspective_graph.edges(data=True)
        if data["edge_type"] == "semantic_bridge"
    ]

    print("Semantic bridges:", semantic_bridges)

    # Verify connectivity and preservation of retrieved nodes.
    assert nx.is_connected(perspective_graph)

    for fragment in perspective_fragments:
        assert set(fragment.nodes()).issubset(
            perspective_graph.nodes()
        )

    print("All validation checks passed.")

    # TEST 12: Complete multi-perspective processing.
    # Simulate three perspectives, each containing two subqueries.
    # Verify that each perspective is processed independently
    # and produces its own connected graph.
    # Expected: three reorganized graphs, one per perspective.

    perspectives = {
        "Protocol functionality": [
            "What is the role of ICMP?",
            "How does ICMP work in IPv4?"
        ],
        "Packet processing": [
            "How are IPv4 packets processed?",
            "How does the kernel handle incoming packets?"
        ],
        "Wireless networking": [
            "How does mesh networking work?",
            "What is the role of wireless device drivers?"
        ]
    }

    perspective_graphs = process_all_perspectives(
        perspectives, k=5
    )

    print("\n--- MULTI-PERSPECTIVE PROCESSING TEST ---")

    print("Input perspectives:", len(perspectives))
    print("Output graphs:", len(perspective_graphs))

    for perspective, graph in perspective_graphs.items():

        print("\nPerspective:", perspective)

        _print_graph_stats(graph)

        print("Nodes list:", list(graph.nodes()))

        semantic_bridges = [
            (u, v)
            for u, v, data in graph.edges(data=True)
            if data["edge_type"] == "semantic_bridge"
        ]

        print("Semantic bridges:", semantic_bridges)

        assert nx.is_connected(graph)

    # Verify that no perspective was lost during processing.
    assert set(perspective_graphs) == set(perspectives)

    print("\nAll multi-perspective validation checks passed.")