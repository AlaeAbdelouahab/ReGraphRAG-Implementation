# ReGraphRAG — implémentation réduite (module Graphes et réseaux complexes)

Reproduction pédagogique de **ReGraphRAG** (Kim et al., *Findings of EMNLP 2025*, pp. 5426-5443)
sur un petit corpus technique (IPv4, IPv6, ICMP, Netfilter, multicast). Équipe de trois,
sprint de neuf jours. Le but n'est pas de reproduire les scores de l'article.

## Pipeline

```
documents -> graphe de connaissances (M1) -> embeddings
question  -> perspectives + sous-questions (M3, LLM)
          -> retrieval Top-K par sous-question (M2)
          -> réorganisation : chemins Dijkstra + ponts cosinus (M2)
          -> triplets -> reranking par la question originale (M3)
          -> prompt -> réponse (M3)
```

| Module | Rôle | Fichier |
|---|---|---|
| M1 | Corpus, extraction, graphe, embeddings | `src/corpus_graph.py` |
| M2 | Retrieval et réorganisation du graphe | `src/retrieval_reorg.py` |
| M3 | Perspectives, triplets, reranking, réponse | `src/perspectives_answer.py` |
| Commun | Formats partagés | `src/contracts.py` |

## Installation

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell ; Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env              # puis renseigner GEMINI_API_KEY (jamais versionné)
```

Dépendances attendues : networkx, numpy, sentence-transformers, python-dotenv,
google-genai, matplotlib, pytest.

## Utilisation

```bash
python src/perspectives_answer.py q5              # pipeline M3 complet, variante « article »
python src/perspectives_answer.py q5 --sans-tri   # variante C : mêmes triplets, sans reranking
python convertir_perspectives.py                  # perspectives au format du guide
python visualiser_sauvegardes.py all              # figures des sous-graphes sauvegardés
python comparer_reponses.py                       # réponses contre expected_answer
pytest -q                                         # tests (sans réseau ni LLM)
RUN_INTEGRATION=1 pytest -q                       # + test d'intégration avec M2 (lent)
```

Si l'API LLM est indisponible, le script passe en **mode dégradé** : le prompt et le contexte
ordonné sont sauvegardés et affichés, sans réponse générée.

## Fichiers produits

| Chemin | Contenu |
|---|---|
| `results/article/perspectives/` | perspectives et sous-questions par question |
| `results/article/resumes/` | |V|, |E|, ponts, composantes par perspective |
| `results/article/triplets/` | triplets avant et après ordonnancement |
| `results/article/prompts/` | prompt exact envoyé au LLM |
| `results/article/reponses/` | réponses (JSON : variante, mode, texte) |
| `results/answers.csv` | journal : question, contexte, variante, réponse, durée, évaluation |
| `results/figures/` | sous-graphes (faits en trait plein, ponts sémantiques en pointillés rouges) |
| `results/comparaison_reponses.csv` | comparaison avec `expected_answer` et grille humaine |
| `data/processed/perspectives_guide.json` | perspectives au format du guide (`perspective_id`, `title`, `subqueries`) |

## Choix de l'article respectés (partie M3)

- 4 perspectives, 3 sous-questions par perspective, prompt de l'annexe A.2 (exemples complétés par l'équipe).
- Top-30 nœuds par sous-question.
- Reranking : tous les triplets sont triés par cosinus avec la question originale, aucun n'est supprimé.
- Format `[Perspective]: <Node_i> is connected to <Node_j> with {Edge} relation.`, doublons sous `[Across all]`.
- Prompt de réponse de l'annexe A.3 (markdown, un titre par perspective).

## Écarts avec l'article

| Article | Ici |
|---|---|
| GPT-4o-mini | Gemini |
| text-embedding-3-small | all-MiniLM-L6-v2 |
| Ultradomain (textbooks, milliers de tokens par document) | petit corpus IPv4/IPv6 |
| Évaluation par LLM juge (annexe A.4) | comparaison avec réponses attendues et grille humaine 0-2 |
| Relations avec descriptions | relations en mots clés (`is_used_for`) + descriptions des nœuds |
| — | ajouts de l'équipe : source `[source: dX]`, ponts sémantiques marqués « proposed link » |

## Résultats

À compléter après l'évaluation (J6-J7) : tableau des variantes A (sans réorganisation),
B (avec), C (sans reranking), grille humaine, temps d'exécution.

## Limites

- Un lien sémantique rapproche deux entités ; il ne prouve pas une relation factuelle.
- Dijkstra ne relie pas des composantes réellement déconnectées du graphe d'origine.
- Corpus réduit : certains faits attendus (ex. `solicited-node`) en sont absents.
- L'article observe lui-même que le reranking n'améliore pas toujours les résultats (Table 2, §5.4).

## Répartition

M1 : graphe de connaissances. M2 : retrieval et réorganisation. M3 : perspectives, reranking, réponse.
(à compléter avec les noms)