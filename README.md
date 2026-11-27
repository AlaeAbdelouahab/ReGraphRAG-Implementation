# ReGraphRAG-Implementation
Academic implementation of ReGraphRAG for the Complex Networks Modeling course.
# M1 - Corpus, graphe initial et embeddings

Cette partie transforme un petit corpus informatique en un graphe de connaissances `G_global` et en embeddings de ses nœuds. M2 (retrieval et réorganisation) et M3 (perspectives et réponse) s'appuient sur ces fichiers.

## Corpus

- Source : dataset Hugging Face `TommyChien/UltraDomain`, sous-ensemble `cs` (informatique).
- Livre retenu : *Linux Kernel Networking* (contexte `bbca0f0d`).
- **7 passages** de 500 mots environ (`data/raw/documents.json`), identifiés `d2` à `d8`. L'identifiant `d1` n'existe plus (passage écarté lors de la sélection ; **[raison à préciser]**). Les identifiants ne sont pas renumérotés : les triplets et les questions s'y réfèrent.
- Les passages sont filtrés pour exclure le code, les glossaires, les index et les tables des matières.

| Passage | Contenu |
|---|---|
| `d2` | préface : parcours de l'auteur, public visé, début de la structure du livre |
| `d3` | structure du livre (chapitres 7 à 14), conventions, auteur et relecteur |
| `d4` | objectif du livre, Linux, rôle du noyau réseau |
| `d5` | parcours d'un paquet : hooks netfilter, IPsec, TTL, multicast |
| `d6` | structure `sk_buff`, `eth_type_trans()`, en-têtes L2/L3/L4 |
| `d7` | `net_device`, `ip_rcv()`, IPv4 contre IPv6, protocoles de transport |
| `d8` | sockets locales, adresse MAC, ARP et NDISC, netlink, sans-fil |

## Méthode

1. **Triplets écrits et vérifiés à la main** (`data/triplets_manual.json`) : `head`, `relation`, `tail`, `doc_id`, avec une description courte tirée du texte. Chaque triplet renvoie au passage où le fait est écrit. Aucune extraction automatique n'a été utilisée.
2. **Fusion des doublons** : l'identifiant d'un nœud est son nom normalisé (minuscules, sans accents ni ponctuation). Les synonymes sont regroupés par `data/aliases.json`.
3. **Graphe** : `networkx.Graph`, non orienté. Un nœud porte `name`, `description`, `source_ids`. Une arête porte `relation`, `source_ids`, `edge_type = "original"`, `weight = 1.0`.
4. **Embeddings** : modèle `sentence-transformers/all-MiniLM-L6-v2`, texte encodé « nom. description », vecteurs de dimension 384 normalisés (le produit scalaire est la similarité cosinus).

## Résultats

| Mesure | Valeur |
|---|---|
| Documents | 7 |
| Nœuds | 117 |
| Arêtes | 125 |
| Composantes connexes | 6 (tailles 91, 14, 4, 4, 2, 2) |

Figure : `results/graph_initial.png`. Statistiques : `results/corpus_stats.csv`.

## Fichiers produits (`data/processed/`)

| Fichier | Contenu |
|---|---|
| `nodes.json` | liste de nœuds `{node_id, name, description, source_ids}` |
| `edges.json` | liste d'arêtes `{source, target, relation, source_ids, edge_type, weight}` |
| `embeddings.npy` | matrice `(117, 384)` ; la ligne `i` correspond au nœud `i` de `nodes.json` |
| `graph_meta.json` | modèle d'embedding, orientation, liste `node_ids` (mapping nœud → ligne) |

## Questions de test

`data/questions.json` : 5 questions en anglais (2 sur un seul passage, 3 multi-documents), chacune avec une réponse attendue et les `supporting_doc_ids`.

## Utilisation par M2 et M3

```python
from src.corpus_graph import load_graph_and_embeddings
G, emb, node_index = load_graph_and_embeddings()
vecteur = emb[node_index["ipv4_header"]]      # embedding du nœud "IPv4 header"
```

- `weight` est le coût utilisé par Dijkstra : 1.0 par saut.
- `edge_type = "original"` désigne un fait extrait d'un document. M2 ajoutera `"semantic_bridge"` pour les liens créés par similarité cosinus.
- Les questions doivent être en anglais : le modèle d'embedding et le corpus sont en anglais.

## Reproduire

```powershell
python -m src.corpus_graph prepare --jsonl <chemin>\cs.jsonl --context-id bbca0f0d
python -m src.corpus_graph build
python -m pytest tests/
```
Le corpus existant (`data/raw/documents.json`) est rechargé tel quel par `prepare` : ne le supprime pas, sous peine de décaler les `doc_id` des triplets.

## Adaptation par rapport à l'article

L'article construit son graphe avec une extraction assistée par un LLM sur un corpus beaucoup plus grand. Ici, le corpus est réduit à 7 passages d'un seul livre et les triplets sont écrits à la main. Le graphe est donc plus petit, plus propre et plus homogène que celui de l'article.

## Audit de qualité (à compléter)

10 arêtes tirées au hasard, vérifiées dans le passage cité.

| # | Arête | Passage | Correcte (oui/non) | Remarque |
|---|---|---|---|---|
| 1 | | | | |

Résultat : ... / 10 correctes. Erreurs observées : ...

## Limites

- Corpus réduit : un seul livre, 7 passages, un seul domaine (réseau Linux).
- Trois passages (`d2`, `d3`, `d4`) sont surtout descriptifs (structure du livre, préface) : ils apportent des entités sur l'organisation du livre plutôt que sur des mécanismes.
- Extraction manuelle : pas de mesure de qualité d'une extraction automatique.
- Fusion des doublons limitée à une petite liste d'alias.
- Des nœuds génériques (`kernel`, `userspace`, `packet`) deviennent des hubs.