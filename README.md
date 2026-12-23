# ReGraphRAG — Multi-Perspective Graph Retrieval and Reasoning

The project investigates how multi-perspective retrieval, graph reorganization and query-aware reranking can improve knowledge retrieval and answer generation in Retrieval-Augmented Generation (RAG) systems.

## Overview

Traditional RAG retrieves textual passages, whereas graph-based retrieval represents knowledge as entities and relations. Graph retrieval can nevertheless produce disconnected fragments or miss relevant relationships.

Our implementation addresses these limitations by expanding questions into multiple perspectives, connecting retrieved fragments through shortest paths and semantic bridges, and ranking oriented triplets for answer generation.

```mermaid
flowchart TD
    A[UltraDomain corpus] --> B[Manual and LLM triplet extraction]
    B --> C[Entity normalization and knowledge graph]
    C --> D[Node embeddings]

    Q[User question] --> P[Perspective expansion]
    P --> R[Top-K node retrieval per sub-question]
    D --> R
    R --> F[Connected fragments]
    F --> S[Dijkstra path merging]
    S --> H[Semantic bridge merging]
    H --> T[Oriented triplet extraction]
    T --> K[Query-aware reranking]
    Q --> K
    K --> U[Triplet deduplication and ordering]
    U --> L[Grounded Gemini prompt]
    L --> O[Answer generation]
```

## Team contributions

| Member | Responsibility | Main implementation |
| --- | --- | --- |
| Hiba — M1 | Corpus preparation, knowledge graph construction, automatic extraction and embeddings | `corpus_graph.py`, `llm_extraction.py`, `build_auto.py` |
| Alae — M2 | Semantic retrieval, fragment construction, shortest-path merging, semantic bridges and structural ablation | `retrieval_reorg.py`, `tests/ablation_m2.py` |
| Amina — M3 | Perspective expansion, oriented triplets, reranking, grounded answer generation and evaluation | `perspectives_answer.py`, `comparaison.py`, `comparer_reponses.py` |

The integrated system is evaluated through automated tests, a structural ablation study and a comparative benchmark of RAG architectures.

## Dataset and graph construction (M1)

The proof of concept uses seven passages (`d2`–`d8`) from the computer science subset of UltraDomain, covering Linux kernel networking.

Six evaluation questions cover single-document retrieval, multi-document reasoning and insufficient evidence. Five questions have reference answers.

M1 provides three knowledge graph variants:

| Graph | Nodes | Topological edges | Oriented relations |
| --- | ---: | ---: | ---: |
| Manual | 116 | 124 | 125 |
| LLM-extracted | 281 | 343 | 374 |
| Merged | 302 | 390 | 470 |

The merged graph combines manual and automatic extraction. Entity aliases reduce naming inconsistencies and redundant representations.

The topology uses an undirected NetworkX graph for connectivity and shortest-path operations. Original relation directions and document provenance are preserved in edge metadata. Multiple oriented relations can share a topological edge.

Node descriptions are encoded using `sentence-transformers/all-MiniLM-L6-v2` into normalized 384-dimensional vectors.

The integrated retrieval pipeline uses the merged graph available in `data/processed_merged`.

## Retrieval and graph reorganization (M2)

The objective of graph reorganization is to transform fragmented retrieval results into connected graphs while preserving original knowledge and introducing semantic connections when necessary.

### Semantic node retrieval

Each sub-question is encoded using the embedding model. The cosine similarity between the sub-question embedding and each node embedding is calculated:

$$
\operatorname{sim}(q,v)=
\frac{\Phi(q)\cdot\Phi(v)}
{\|\Phi(q)\|\|\Phi(v)\|}
$$

The 15 most similar nodes are retrieved for each sub-question.

### Fragment construction

Induced subgraphs are constructed from the retrieved nodes and divided into connected components.

Duplicate fragments are removed before graph reorganization.

### Dijkstra-based merging

Shortest paths between fragments are searched in the original knowledge graph using Dijkstra's algorithm.

When a path exists, its intermediate nodes and original edges are added to connect fragments while preserving corpus-backed relationships.

Original graph edges use unit weights.

### Semantic bridge merging

When fragments cannot be connected through original graph paths, cosine similarity between node embeddings is used to identify the most similar cross-component node pairs.

Semantic bridges are added between remaining disconnected components until the perspective graph becomes connected.

These bridges are distinguished from original edges. They have no document provenance and represent unverified semantic hypotheses rather than established facts.

The current implementation does not impose a minimum semantic bridge similarity threshold.

## Perspective expansion and answer generation (M3)

### Perspective expansion

Gemini generates four perspectives with three independently searchable sub-questions per perspective.

Each perspective explores a different aspect of the original question. Valid perspectives are cached for reproducible retrieval experiments.

Each perspective is processed by the M2 retrieval and graph reorganization pipeline.

### Oriented triplet extraction

Original relations are extracted from the reorganized graphs as oriented triplets:

$$
t=(subject, relation, object)
$$

Triplets preserve their relationship direction, perspective association, edge type and available document provenance.

Semantic bridges are explicitly distinguished from original relations.

### Query-aware reranking

Each enriched triplet is scored using cosine similarity between its embedding and the embedding of the original question:

$$
s(t,q)=\cos(\Phi(t),\Phi(q))
$$

The enriched triplet representation includes the subject description, relation and object description.

Triplets are deduplicated and sorted by decreasing relevance. Identical triplets shared across multiple perspectives are grouped under `Across all`.

No additional relevance threshold or top-K filtering is applied to triplets after deduplication.

### Answer generation

The ranked triplets are organized into a graph-oriented prompt provided to Gemini.

The prompt distinguishes source-backed knowledge from unverified semantic bridges and encourages the model to generate answers grounded in the available evidence.

### Configuration

| Parameter | Value |
| --- | --- |
| Perspectives per question | 4 |
| Sub-questions per perspective | 3 |
| Retrieved nodes per sub-question | 15 |
| Embedding model | all-MiniLM-L6-v2 |
| Embedding dimension | 384 |
| Original edge weight | 1 |
| Node retrieval metric | Cosine similarity |
| Graph path merging | Dijkstra |
| Semantic bridge selection | Cosine similarity |
| Triplet reranking | Cosine similarity with the original question |
| Triplet filtering | No threshold or top-K after deduplication |
| Benchmark generation model | gemini-3.5-flash-lite |

## Repository structure

```text
.
├── data/
│   ├── raw/                   # Corpus
│   ├── auto/                  # Automatic extraction artifacts
│   ├── processed/             # Manual graph and embeddings
│   ├── processed_llm/         # LLM-extracted graph and embeddings
│   ├── processed_merged/      # Merged graph and embeddings
│   └── questions.json        # Evaluation questions and references
├── src/
│   ├── corpus_graph.py
│   ├── llm_extraction.py
│   ├── build_auto.py
│   ├── retrieval_reorg.py
│   ├── perspectives_answer.py
│   ├── Visualisation_graphes.py
│   ├── contracts.py
│   ├── comparaison.py
│   └── comparer_reponses.py
├── tests/
│   ├── ablation_m2.py
│   ├── benchmark_rag.py
│   └── test_*.py
├── results/
│   ├── perspectives/
│   ├── resumes/
│   ├── triplets/
│   ├── prompts/
│   ├── reponses/
│   ├── graphes_m2/
│   ├── ablation_m2/
│   └── benchmark_rag/
├── .env.example
├── requirements.txt
└── README.md
```

## Getting started

Python 3.13 was used for the integration and evaluation experiments.

All commands should be executed from the repository root.

### Clone the repository

```bash
git clone https://github.com/AlaeAbdelouahab/ReGraphRAG-Implementation.git
cd ReGraphRAG-Implementation
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Configure the Gemini API key

Copy `.env.example` to `.env` and configure the following environment variable:

```env
GEMINI_API_KEY=your_api_key_here
```

Never commit the `.env` file.

The first embedding-model load requires network access unless the model is already cached. Gemini generation requires internet access and available API quota. Model availability may vary by account.

## Usage

### Knowledge graph construction

The prepared graph artifacts are available in the repository, so rebuilding the knowledge graph is not required to run the integrated pipeline.

To build the manual graph:

```bash
python -m src.corpus_graph build
```

To perform automatic LLM extraction:

```bash
python -m src.llm_extraction extract
```

To construct the LLM-extracted graph:

```bash
python -m src.build_auto
```

To construct the merged graph:

```bash
python -m src.build_auto --merge
```

To compare the three graph variants:

```bash
python -m src.build_auto --compare
```

### Run the integrated ReGraphRAG pipeline

```bash
python -m src.perspectives_answer q1
```

Use `q1` through `q6` to select a question.

To execute the six evaluation questions on Windows PowerShell:

```powershell
1..6 | ForEach-Object {
    python -m src.perspectives_answer "q$_"
}
```

Existing perspective JSON files are reused when they satisfy the current perspective validation constraints. Invalid or outdated perspectives are regenerated.

The pipeline generates:

- Perspectives and sub-questions.
- Reorganized graph statistics.
- Raw and ranked triplets.
- Graph-oriented prompts.
- Final generated answers.

### Visualize the graphs

```bash
python -m src.Visualisation_graphes q1
```

The visualizations illustrate the graph fragments and the effect of graph reorganization.

### Run automated tests

```bash
python -m pytest tests/ -v
```

### Run the M2 structural ablation study

```bash
python tests/ablation_m2.py
```

Results are saved in:

```text
results/ablation_m2/
├── details.csv
├── summary.csv
└── bridges.csv
```

### Run the architecture benchmark

Evaluate a single question:

```bash
python tests/benchmark_rag.py --questions q1
```

Evaluate all six questions:

```bash
python tests/benchmark_rag.py
```

The benchmark uses cached perspectives by default. Fresh perspective generation can be enabled using:

```bash
python tests/benchmark_rag.py --fresh
```

Results for the cached evaluation are saved in `results/benchmark_rag/cached/`.

Running experiments again replaces the corresponding generated result files.

## Experimental results

### M2 structural ablation

The structural ablation evaluates the contribution of the different graph reorganization stages.

Three configurations are compared:

- **A — Retrieval only:** graph fragments obtained directly through semantic node retrieval.
- **B — Dijkstra:** retrieved fragments connected through shortest paths in the original knowledge graph.
- **C — Full reorganization:** Dijkstra-based merging followed by semantic bridge merging.

The experiment evaluates 24 cached perspectives from six questions on the merged knowledge graph.

Counts are summed across perspectives and do not represent unique corpus-wide entities. Processing times are mean cumulative local processing times per perspective, excluding model initialization and LLM generation.

| Metric | Retrieval only | + Dijkstra | + Semantic bridges |
| --- | ---: | ---: | ---: |
| Evaluated perspectives | 24 | 24 | 24 |
| Connected perspective graphs | 0/24 | 8/24 | 24/24 |
| Connectivity success rate | 0% | 33.33% | 100% |
| Total components | 225 | 43 | 24 |
| Node occurrences | 698 | 910 | 910 |
| Total edge occurrences | 516 | 910 | 929 |
| Original edge occurrences | 516 | 910 | 910 |
| Original relation occurrences | 686 | 1213 | 1213 |
| Semantic bridge occurrences | 0 | 0 | 19 |
| Mean processing time (ms) | 104.164 | 854.159 | 855.537 |

#### Impact of Dijkstra

Dijkstra-based reorganization reduces the number of connected components from 225 to 43, corresponding to a reduction of 80.89%.

The number of original relation occurrences increases from 686 to 1213, representing an improvement of 76.82%.

This demonstrates that shortest-path merging retrieves additional original knowledge while reducing graph fragmentation.

#### Impact of semantic bridges

Semantic bridge merging reduces the remaining 43 components to 24, producing exactly one connected component per perspective.

A total of 19 semantic bridges are added without introducing additional nodes or removing original relations.

The additional mean processing time for semantic bridge merging is approximately 1.38 ms per perspective.

All 24 perspective graphs become connected, and all structural assertions pass.

These results demonstrate the structural effectiveness of graph reorganization. However, increased connectivity does not necessarily imply increased factual relevance or answer accuracy.

### Architecture benchmark

Three architectures are evaluated on the same corpus:

#### Naive RAG

Semantic vector retrieval over text chunks of 100 words with a 20-word overlap.

Retrieved chunks are ranked according to their similarity to the original question and provided to the generation model.

#### Simplified GraphRAG

Question-based node retrieval from the knowledge graph, followed by oriented triplet extraction and descending cosine-similarity ordering.

This baseline does not perform perspective expansion, Dijkstra-based reorganization or semantic bridge merging.

It is a simplified local graph-based retrieval baseline, not the full Microsoft GraphRAG implementation.

#### ReGraphRAG

Multi-perspective retrieval, graph reorganization, oriented triplet extraction, query-aware scoring, deduplication and descending relevance ordering.

The comparative benchmark uses:

- The same six evaluation questions.
- The same underlying corpus.
- Gemini 3.5 Flash Lite for answer generation.
- A common generation instruction.
- A maximum context budget of 10,000 characters.
- Cached perspectives for ReGraphRAG.

All 18 answer generations completed successfully.

Quality metrics are averaged over the five questions with reference answers. Context size and latency metrics cover all six questions.

### Global benchmark results

| Metric | Naive RAG | Simplified GraphRAG | ReGraphRAG |
| --- | ---: | ---: | ---: |
| Mean semantic similarity | 0.8688 | 0.8114 | **0.8869** |
| Mean keyword recall | **73.77%** | 47.27% | 65.21% |
| Reference-source recall | **100%** | 93.33% | 86.67% |
| Reference-source precision | **100%** | 88.33% | 78.33% |
| Mean context size (characters) | 9910.33 | **4042.17** | 9951.00 |
| Mean retrieval time (s) | **0.0395** | 0.3732 | 6.0636 |
| Mean generation time (s) | 9.9637 | 6.2946 | **3.5318** |
| Mean total time (s) | 10.0032 | **6.6679** | 9.5954 |

### Semantic similarity per question

| Question | Naive RAG | Simplified GraphRAG | ReGraphRAG |
| --- | ---: | ---: | ---: |
| Q1 — Netfilter | 0.8858 | 0.8914 | **0.9111** |
| Q2 — Ethernet processing | 0.8445 | 0.7944 | **0.8531** |
| Q3 — IPv4 packet traversal | 0.8189 | 0.5484 | **0.8301** |
| Q4 — IPv4 and IPv6 headers | 0.8990 | **0.9033** | 0.9025 |
| Q5 — ICMP | 0.8958 | 0.9194 | **0.9380** |
| Q6 — Insufficient evidence | N/A | N/A | N/A |

Q6 does not have a complete reference answer because the corpus lacks detailed information about the IPv6 receive path. Consequently, it is excluded from similarity, keyword recall and reference-source quality averages.

### Discussion

#### Answer quality

ReGraphRAG achieves the highest mean semantic similarity, with a score of 0.8869.

This corresponds to improvements of:

- 7.55 percentage points compared with simplified GraphRAG.
- 1.81 percentage points compared with Naive RAG.

ReGraphRAG achieves the highest semantic similarity on four of the five questions with reference answers.

It also improves keyword recall compared with simplified GraphRAG, from 47.27% to 65.21%.

#### Multi-document reasoning

Q3 provides a particularly relevant example of multi-document reasoning.

The question requires reconstructing the traversal of a received IPv4 packet from the network device driver to the routing decision.

Simplified GraphRAG achieves a semantic similarity of 0.5484, whereas ReGraphRAG reaches 0.8301, an improvement of approximately 28.17 percentage points.

The ReGraphRAG answer reconstructs intermediate processing steps involving `eth_type_trans()`, `ip_rcv()`, the Netfilter pre-routing hook and `ip_rcv_finish()`.

This illustrates the potential benefit of combining multi-perspective retrieval and graph reorganization for questions involving interconnected technical concepts.

However, ReGraphRAG obtains lower annotated-source recall on this question, and the improvement cannot be attributed exclusively to graph reorganization because perspective expansion and reranking also contribute.

#### Source agreement

Naive RAG achieves the highest keyword recall, reference-source recall and reference-source precision.

ReGraphRAG's lower source agreement highlights the need for improved provenance auditing and more selective evidence retrieval.

Reference-source precision and recall measure agreement with the annotated sources rather than directly measuring factual correctness or citation faithfulness. Additional cited sources are not necessarily incorrect.

#### Context size

Simplified GraphRAG uses the smallest average context, approximately 4042 characters.

ReGraphRAG uses approximately 9951 characters, close to the maximum context budget and comparable to Naive RAG.

The current reranking implementation retains triplets without threshold-based or top-K filtering after deduplication, while the benchmark applies its common maximum context budget.

Consequently, the evaluated ReGraphRAG configuration does not demonstrate a context reduction advantage over Naive RAG.

Character counts are not equivalent to token counts.

#### Computational cost

ReGraphRAG requires more retrieval time because of its multi-perspective node retrieval, graph reorganization and triplet processing stages.

Its average retrieval time is 6.0636 seconds, compared with 0.3732 seconds for simplified GraphRAG.

The total observed execution time is 9.5954 seconds per question.

Generation times include temporary Gemini API failures, retries and network variability. Offline indexing, model initialization and fresh perspective generation are excluded from the cached benchmark timings.

Therefore, differences in total generation and execution times should not be interpreted as intrinsic model-speed improvements.

#### Overall interpretation

The results demonstrate a trade-off between semantic answer quality, graph connectivity, source agreement, context size and computational cost.

ReGraphRAG improves average semantic similarity in the evaluated configuration, particularly compared with the simplified graph-based baseline.

Nevertheless, it does not outperform Naive RAG across every metric, and the limited evaluation dataset does not support claims of universal or statistically significant superiority.

## Test status

The integrated implementation has been evaluated through automated tests, end-to-end pipeline executions and experimental studies.

| Verification | Result |
| --- | --- |
| Automated test suite | 68/68 passed |
| Integrated pipeline | 6/6 questions processed |
| M2 structural ablation | All assertions passed |
| Final perspective connectivity | 24/24 connected |
| Architecture benchmark | 18/18 answers generated |

The automated tests cover graph construction, entity deduplication, provenance, automatic extraction, embeddings, perspective validation, triplet extraction, scoring, deduplication, prompt construction, API error handling and integrated pipeline behavior.

## Limitations and future work

- The evaluation uses a small corpus and only five complete reference answers.
- Automatic extraction may omit details, introduce errors or produce redundant relations.
- Semantic bridges represent unverified hypotheses and do not guarantee factual relevance.
- Exact triplet deduplication does not eliminate all paraphrases or inverse-relation redundancies.
- Semantic similarity and keyword recall are proxies for answer quality rather than definitive measures of factual accuracy.
- Reference-source agreement does not directly measure whether every generated claim is supported by its citation.
- Human evaluation fields remain unfilled.
- The actual context sizes differ across architectures despite the common maximum context budget.
- ReGraphRAG introduces additional retrieval and graph-processing costs.
- Cached perspectives exclude fresh perspective generation latency from the main benchmark.
- API retries and network variability affect measured execution times.
- The benchmark uses a single generation per question and architecture, limiting robustness conclusions.
- The simplified GraphRAG baseline does not reproduce the complete Microsoft GraphRAG system.
- The implementation is inspired by ReGraphRAG and is not a claim of exact paper reproduction.

Future work includes larger corpora, independent evaluation questions, repeated benchmark executions, human evaluation, improved semantic bridge validation, semantic deduplication, relevance-based context selection, provenance auditing and fresh-perspective latency measurement.

## Conclusion

This project presents an integrated multi-perspective graph retrieval and reasoning pipeline combining knowledge graph construction, semantic retrieval, graph reorganization and grounded answer generation.

The structural ablation demonstrates that Dijkstra-based merging substantially reduces graph fragmentation and that semantic bridge merging achieves connectivity across all evaluated perspective graphs.

The comparative benchmark demonstrates improved mean semantic similarity for ReGraphRAG on the selected evaluation questions, with additional retrieval costs and limitations in source agreement.

These experiments highlight the potential of multi-perspective graph reorganization for complex information retrieval and multi-document reasoning while identifying opportunities for further improvement.

## References and acknowledgments

- ReGraphRAG — research approach motivating this academic implementation.
- UltraDomain dataset, computer science subset — source of the selected passages.
- Rami Rosen, *Linux Kernel Networking: Implementation and Theory* — underlying technical text.
- Sentence Transformers — semantic embeddings.
- NetworkX — graph construction, analysis and shortest-path operations.
- Google Gemini API — perspective expansion and answer generation.

This repository is an academic proof of concept. Consult the original dataset and software terms before redistributing source material or using the project beyond its academic context.
