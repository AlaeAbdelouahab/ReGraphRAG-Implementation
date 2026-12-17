# ReGraphRAG — Multi-Perspective Graph Retrieval and Reasoning

An academic implementation inspired by ReGraphRAG, developed for the **Complex Networks Modeling** module of the Master's program in Digital Systems and Artificial Intelligence (SNIA), Faculty of Sciences, Mohammed V University in Rabat.

The project investigates how multi-perspective retrieval, graph reorganization and query-aware reranking can improve knowledge retrieval for retrieval-augmented generation (RAG).

## Overview

Traditional RAG retrieves textual passages, whereas graph-based retrieval represents knowledge as entities and relations. Graph retrieval can nevertheless produce disconnected fragments or miss relevant relationships. Our implementation addresses these limitations by expanding questions into perspectives, connecting retrieved fragments through shortest paths and semantic bridges, and selecting relevant oriented triplets for answer generation.

```mermaid
flowchart TD
    A[UltraDomain corpus] --> B[Manual and LLM triplet extraction]
    B --> C[Entity normalization and knowledge graph]
    C --> D[Node embeddings]
    Q[User question] --> P[Perspective expansion]
    P --> R[Top-k node retrieval per sub-question]
    D --> R
    R --> F[Connected fragments]
    F --> S[Dijkstra path merging]
    S --> H[Semantic bridge merging]
    H --> T[Oriented triplet extraction]
    T --> K[Query-aware reranking]
    Q --> K
    P --> K
    K --> L[Grounded Gemini prompt]
    L --> O[Answer, sources and missing information]
```

## Team contributions

| Member | Responsibility | Main implementation |
| --- | --- | --- |
| Hiba — M1 | Corpus preparation, knowledge graph construction, automatic extraction and embeddings | `corpus_graph.py`, `llm_extraction.py`, `build_auto.py` |
| Alae — M2 | Semantic retrieval, fragment construction, shortest-path merging and semantic bridges | `retrieval_reorg.py`, `tests/ablation_m2.py` |
| Amina — M3 | Perspective expansion, oriented triplets, reranking, grounded answer generation and evaluation | `perspectives_answer.py`, `comparaison.py`, `comparer_reponses.py` |

## Dataset and graph construction

The proof of concept uses seven passages (`d2`–`d8`) from the computer science subset of UltraDomain, covering Linux kernel networking. Six questions cover single-document retrieval, multi-document reasoning and insufficient evidence. Five have reference answers.

M1 provides three graph variants:

| Graph | Nodes | Topological edges | Oriented relations |
| --- | ---: | ---: | ---: |
| Manual | 116 | 124 | 125 |
| LLM-extracted | 281 | 343 | 374 |
| Merged | 302 | 390 | 470 |

The merged graph combines manual and automatic extraction. Entity aliases reduce naming inconsistencies. The topology uses an undirected NetworkX graph for connectivity and shortest-path operations; original relation directions and document provenance are preserved in edge metadata. Multiple oriented relations can share a topological edge.

Node descriptions are encoded using `sentence-transformers/all-MiniLM-L6-v2` into normalized 384-dimensional vectors. The current pipeline uses `data/processed_merged`.

## Retrieval and graph reorganization (M2)

1. Encode each sub-question and retrieve the 15 most similar nodes by cosine similarity.
2. Construct induced subgraphs and split them into connected fragments; remove duplicate fragments.
3. Find shortest paths between fragments using Dijkstra on the original graph, adding original nodes and edges where a path exists.
4. Connect remaining components using the most similar cross-component node pair. These semantic bridges have no document provenance and are hypotheses, not verified facts.

Original edges use unit weights. Semantic bridges use embedding similarity to choose endpoints; the current implementation does not impose a minimum bridge similarity threshold.

## Perspective expansion and answer generation (M3)

Gemini generates 2–4 perspectives, with a prompt requesting 2–3 independently searchable sub-questions per perspective. Perspectives can be cached for reproducible retrieval experiments.

Oriented triplets are extracted from the reorganized graphs. Each triplet is scored using:

$$s(t,q,P)=0.5\cos(e_t,e_q)+0.5\max_{u\in P}\cos(e_t,e_u)$$

Here, $P$ denotes the sub-questions of the triplet's perspective. Generic predicates are filtered, a relevance threshold is applied, and a minimum selection fallback is used. Exact duplicate triplets are removed. The final prompt separates source-backed extracted relations from unverified semantic bridges and requests a JSON answer with citations and missing information.

| Parameter | Current value |
| --- | --- |
| Embedding model | all-MiniLM-L6-v2 |
| Retrieved nodes per sub-question | 15 |
| Maximum retained triplets per perspective | 20 |
| Relevance threshold | 0.35 |
| Minimum selection fallback | 3 |
| Question weight | 0.5 |
| Primary generation model | gemini-3.5-flash-lite |

## Repository structure

```text
.
├── data/
│   ├── raw/                 # Corpus
│   ├── auto/                # Automatic extraction artifacts
│   ├── processed/           # Manual graph and embeddings
│   ├── processed_llm/       # LLM graph and embeddings
│   ├── processed_merged/    # Merged graph and embeddings
│   └── questions.json       # Evaluation questions and references
├── src/
│   ├── corpus_graph.py
│   ├── llm_extraction.py
│   ├── build_auto.py
│   ├── retrieval_reorg.py
│   ├── perspectives_answer.py
│   ├── contracts.py
│   ├── comparaison.py
│   └── comparer_reponses.py
├── tests/                  # Unit tests and experimental scripts
├── results/                # Graphs, perspectives, triplets, answers and metrics
├── .env.example
├── requirements.txt
└── README.md
```

## Getting started

Python 3.13 was used for the local integration experiments. Run commands from the repository root.

```bash
git clone https://github.com/AlaeAbdelouahab/ReGraphRAG-Implementation.git
cd ReGraphRAG-Implementation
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

Install dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
```

Copy `.env.example` to `.env` and configure `GEMINI_API_KEY` with your own Gemini API key. Never commit `.env`. The first embedding-model load requires network access unless the model is already cached. Gemini generation requires internet access and available API quota. Model availability may vary by account.

### Run the pipeline

```bash
python -m src.perspectives_answer q1
```

Use `q1` through `q6` to select a question. Existing perspective JSON files are reused when available. The prepared graph artifacts allow execution without repeating automatic triplet extraction.

Outputs are written to `results/perspectives/`, `results/resumes/`, `results/triplets/` and `results/reponses/`.

### Run experiments

```bash
python tests/ablation_m2.py
python tests/benchmark_rag.py --questions q1
python tests/benchmark_rag.py
python -m src.comparer_reponses
python -m pytest tests/ -v
```

The benchmark uses cached perspectives by default; `--fresh` enables fresh perspective generation. The response comparison script appends rows to its CSV, so archive or remove an old evaluation CSV before repeating it if duplicate rows are unwanted.

## Experimental results

### M2 structural ablation

The same 17 cached perspectives from six questions were evaluated on the merged graph. Counts are summed across perspectives, not unique corpus-wide counts. Times are mean cumulative local processing times per perspective, excluding LLM generation and initial model loading.

| Metric | Retrieval only | + Dijkstra | + Semantic bridges |
| --- | ---: | ---: | ---: |
| Connected perspective graphs | 0/17 | 7/17 | 17/17 |
| Total components | 123 | 28 | 17 |
| Node occurrences | 424 | 510 | 510 |
| Original edge occurrences | 336 | 517 | 517 |
| Original relation occurrences | 431 | 660 | 660 |
| Semantic bridge occurrences | 0 | 0 | 11 |
| Mean time (ms) | 97.29 | 588.77 | 589.97 |

Dijkstra reduced the number of components by 77.2% and increased original relation occurrences by 53.1%. Semantic bridges connected all remaining fragments. Connectivity is a structural property, not proof of factual relevance. Bridge similarities ranged from approximately 0.633 to 0.774.

### Architecture benchmark

Three variants were evaluated on the same corpus with Gemini 3.5 Flash Lite and a common generation instruction and maximum context budget of 10,000 characters:

- **Naive RAG:** vector retrieval over text chunks (100 words, 20-word overlap).
- **Simplified GraphRAG:** question-based node retrieval and triplet selection without multi-perspective expansion or graph reorganization. This is a local baseline, not the full Microsoft GraphRAG system.
- **ReGraphRAG:** multi-perspective retrieval, graph reorganization and query-aware reranking, using cached perspectives.

All 18 answer generations completed. Quality metrics are averaged over the five questions with reference answers; context and latency metrics cover all six questions.

| Metric | Naive RAG | Simplified GraphRAG | ReGraphRAG |
| --- | ---: | ---: | ---: |
| Mean semantic similarity | 0.8568 | 0.7691 | 0.8217 |
| Keyword recall | 76.93% | 38.70% | 45.13% |
| Reference-source recall | 100% | 80% | 100% |
| Reference-source precision | 100% | 75% | 77% |
| Mean context (characters) | 9,910.3 | 595.3 | 1,523.5 |
| Mean retrieval time (s) | 0.0339 | 0.1314 | 1.4782 |
| Mean generation time (s) | 3.7716 | 4.9728 | 3.3668 |
| Mean total time (s) | 3.8055 | 5.1043 | 4.8450 |

ReGraphRAG improved mean similarity and keyword recall over the simplified graph baseline, with reference-source recall increasing from 80% to 100%. On Q3 (multi-document IPv4 packet traversal), similarity increased from 0.4563 to 0.7882. Naive RAG achieved the highest overall similarity and lexical coverage. ReGraphRAG used 84.6% fewer context characters than Naive RAG, illustrating a quality–context-size trade-off rather than universal superiority.

The actual context sizes differ despite the common maximum. Character counts are not token counts. Latencies include API variability and retries (including a 503 retry in the graph baseline), exclude offline indexing and model warmup, and do not include fresh perspective generation in the cached experiment.

### Reranking diagnostic

On Q1, both essential verdict-effect relations were retrieved from the merged graph but excluded by the original top-10 selection. Increasing the cap to 20 while keeping retrieval k=15 recovered a satisfactory answer in the observed run. This is an exploratory tuning result on one evaluation question, not evidence of an optimal general setting.

### Test status

The integrated pipeline ran successfully on all six questions. The last recorded unit-test run before final parameter tuning reported 24 passed, 13 failed and 1 skipped. The remaining failures concern inconsistencies between M3 tests and the current implementation; they have not been resolved or revalidated. Experimental success does not imply that the complete unit-test suite passes.

## Limitations and future work

- Small corpus and only five reference answers; no claim of statistical significance or general superiority.
- Automatic extraction may omit details, introduce errors or produce redundant relations.
- Semantic bridges are unverified hypotheses; connectivity does not guarantee relevance.
- Exact triplet deduplication does not eliminate paraphrases or inverse-relation redundancy.
- Reference-source precision measures agreement with annotated sources, not whether every claim is supported by its citation.
- Embedding similarity and keyword recall are proxies, not factual accuracy. Human evaluation fields remain unfilled.
- Q6 lacks a complete reference because the corpus does not detail the IPv6 receive path; all variants acknowledged missing evidence.
- Cached perspectives and a single generation per configuration limit latency and robustness conclusions.
- The implementation is inspired by ReGraphRAG and is not a claim of exact paper reproduction.

Future work includes larger corpora, independent evaluation questions, semantic deduplication, improved relevance selection, provenance auditing, fresh-perspective latency measurement and alignment of the remaining unit tests.

## References and acknowledgments

- ReGraphRAG — research approach motivating this academic implementation.
- UltraDomain dataset, computer science subset — source of the selected passages.
- Rami Rosen, *Linux Kernel Networking: Implementation and Theory* — underlying technical text.
- Sentence Transformers, NetworkX and Google Gemini API — implementation tools.

This repository is an academic proof of concept. Consult the original dataset and software terms before redistributing source material or using the project beyond its academic context.
