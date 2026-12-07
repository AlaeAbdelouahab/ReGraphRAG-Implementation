"""Visualize the three stages of ReGraphRAG graph reorganization.

Run from the project root: python -m src.visualization
"""

import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from src.retrieval_reorg import (
    G,
    retrieve_nodes,
    build_fragments,
    merge_using_dijkstra,
    merge_using_similarity,
    retrieve_fragments_for_perspective,
)


def visualize_graph(graph, title, pos, retrieved_ids, ax):
    """Draw one stage using fixed, shared node coordinates."""
    # Draw directly with Matplotlib to avoid NetworkX drawing routines
    # changing the viewport or clipping nodes when the window is resized.
    for u, v, data in graph.edges(data=True):
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        semantic = data["edge_type"] == "semantic_bridge"
        color = "#ea580c" if semantic else "#64748b"
        ax.plot([x1, x2], [y1, y2], color=color,
                linestyle="--" if semantic else "-",
                linewidth=2.5 if semantic else 1.8, zorder=1)

        # Label the edge with its corpus relation or cosine similarity.
        label = (f"sim = {data['similarity']:.3f}" if semantic
                 else data["relation"].replace("_", " "))
        midpoint = ((x1 + x2) / 2, (y1 + y2) / 2)
        ax.annotate(
            label, xy=midpoint, xytext=(0, 7),
            textcoords="offset points", ha="center", va="bottom",
            fontsize=6, color="#ea580c" if semantic else "#475569",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5),
            zorder=4, annotation_clip=False,
        )

    # Keep the existing color convention and adapt circle size to graph size.
    node_size = 650 if len(pos) <= 14 else 450
    for node in graph.nodes():
        x, y = pos[node]
        color = "#16a34a" if node in retrieved_ids else "#2563eb"
        ax.scatter(x, y, s=node_size, c=color, edgecolors="white",
                   linewidths=1.3, zorder=2, clip_on=False)
        ax.text(x, y, node.replace("_", "\n"), ha="center", va="center",
                fontsize=6.5, color="white", fontweight="bold",
                zorder=3, clip_on=False)

    components = nx.number_connected_components(graph)
    component_label = "component" if components == 1 else "components"
    ax.set_title(
        f"{title}\n"
        f"{graph.number_of_nodes()} nodes | "
        f"{graph.number_of_edges()} edges | "
        f"{components} {component_label}", fontsize=11, pad=14,
    )
    ax.set_axis_off()


def visualize_reorganization(fragments, title):
    """Compare initial fragments, Dijkstra recovery and semantic merging."""
    # Stage 1: Compose the fragments without introducing new edges.
    initial_graph = nx.Graph()
    for fragment in fragments:
        initial_graph = nx.compose(initial_graph, fragment)
    retrieved_ids = set(initial_graph.nodes())

    # Stage 2: Recover original paths. Stage 3: Add semantic bridges.
    dijkstra_graph = merge_using_dijkstra(G, fragments)
    final_graph = merge_using_similarity(dijkstra_graph)

    # Use the same coordinates and axis limits in every panel.
    pos = nx.spring_layout(final_graph, seed=42, k=1.2, iterations=200)
    fig, axes = plt.subplots(1, 3, figsize=(21, 8))

    visualize_graph(initial_graph, "Initial fragments", pos, retrieved_ids, axes[0])
    visualize_graph(dijkstra_graph, "After Dijkstra", pos, retrieved_ids, axes[1])
    visualize_graph(final_graph, "Final reorganized graph", pos, retrieved_ids, axes[2])

    # Set common limits AFTER drawing, using every node of the final graph.
    # Use independent axes with equal bounds and no automatic rescaling.
    if pos:
        xs, ys = zip(*pos.values())
        xmid = (min(xs) + max(xs)) / 2
        ymid = (min(ys) + max(ys)) / 2
        half_span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0) / 2
        half_span *= 1.35  # extra space for circles and labels
    else:
        xmid = ymid = 0.0
        half_span = 1.35
    for ax in axes:
        ax.set_xlim(xmid - half_span, xmid + half_span)
        ax.set_ylim(ymid - half_span, ymid + half_span)
        ax.set_aspect("equal", adjustable="box", anchor="C")
        ax.set_autoscale_on(False)

    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.96)
    legend_elements = [
        Patch(facecolor="#16a34a", label="Retrieved entities"),
        Patch(facecolor="#2563eb", label="Recovered intermediary entities"),
        Line2D([0], [0], color="#64748b", linewidth=2, label="Original relationships"),
        Line2D([0], [0], color="#ea580c", linewidth=2, linestyle="--",
               label="Semantic bridges"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=4,
               fontsize=10, frameon=False)
    # Fixed subplot geometry preserves consistent scale between stages.
    fig.subplots_adjust(left=0.025, right=0.975, top=0.84, bottom=0.12, wspace=0.10)
    plt.show()


def visualize_perspectives(perspectives, k=5):
    """Display one three-stage comparison per perspective, independently."""
    for perspective, subqueries in perspectives.items():
        # Retrieve fragments from every subquery and remove exact duplicates.
        fragments = retrieve_fragments_for_perspective(subqueries, k)
        visualize_reorganization(fragments, perspective)


if __name__ == "__main__":
    # TEST 1: Actual query retrieval followed by Dijkstra-only recovery.
    # Expected: 5 -> 11 -> 11 nodes, 2 -> 10 -> 10 edges,
    # 3 -> 1 -> 1 components, and no semantic bridges on the current corpus.
    query = "How does ICMP work in IPv4?"
    retrieved_nodes = retrieve_nodes(query, k=5)
    fragments = build_fragments(retrieved_nodes)
    visualize_reorganization(fragments, query)

    # TEST 2: Controlled hybrid case. Four manually selected entities span
    # three global components. Dijkstra recovers four intermediary nodes,
    # then semantic merging adds exactly two bridges.
    # Expected: 4 -> 8 -> 8 nodes, 0 -> 5 -> 7 edges, 4 -> 3 -> 1 components.
    mixed_nodes = [
        {"node_id": "ipv4"},
        {"node_id": "ipv4_packet"},
        {"node_id": "layer_2"},
        {"node_id": "mac80211"},
    ]
    mixed_fragments = build_fragments(mixed_nodes)
    visualize_reorganization(mixed_fragments, "Hybrid Graph Reorganization")

    # TEST 3: Simulated perspective expansion, using the same three
    # perspectives as Test 12 in retrieval_reorg.py. Each perspective has
    # two subqueries and gets its own independent three-stage figure.
    # Expected: three final connected graphs; 0, 0 and 3 semantic bridges
    # respectively on the current corpus (tie choices may differ).
    perspectives = {
        "Protocol functionality": [
            "What is the role of ICMP?",
            "How does ICMP work in IPv4?",
        ],
        "Packet processing": [
            "How are IPv4 packets processed?",
            "How does the kernel handle incoming packets?",
        ],
        "Wireless networking": [
            "How does mesh networking work?",
            "What is the role of wireless device drivers?",
        ],
    }
    visualize_perspectives(perspectives, k=5)
