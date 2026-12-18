# Held-out R-GCN link prediction

Held-out link prediction: R-GCN message passing uses train edges only. Val/test positives were not in that graph. Nodes are still transductive (all nodes seen at train). This is NOT the 0.95 reconstruction figure from frozen full-graph embeddings.

- Node features are in/out degree and relation-diversity counts recomputed on the train graph only (log1p-scaled); no material properties or text are used. Each node also has a trainable embedding, learned from train edges only.
- Positives are held-out triples of a given relation. Parallel triples about the same entity under other relations may remain in the train graph, so this is unseen-triple, not unseen-entity, prediction.
- Negatives replace one endpoint of a real edge with another endpoint observed for that relation, with known true edges filtered out. This is pairwise discrimination, not filtered ranking (MRR/Hits).

| Split | R-GCN ROC-AUC | R-GCN AP | Degree ROC-AUC |
|---|---|---|---|
| Test, untrained control | 0.600 | 0.560 | — |
| Train (reconstruction on train edges) | 1.000 | — | 0.754 |
| Val (held-out) | 0.882 | — | 0.753 |
| **Test (held-out)** | **0.878** | **0.871** | 0.758 |

## Test ROC-AUC by relation

| Relation | Held-out positives | ROC-AUC | AP |
|---|---|---|---|
| `parameters/C68553/ncit_concept` | 1,745 | 0.813 | 0.802 |
| `parameters/C42614/npo_concept` | 1,484 | 0.963 | 0.973 |
| `parameters/C68553/obo_concept` | 1,121 | 0.748 | 0.749 |
| `parameters/C42614/ncit_concept` | 932 | 0.897 | 0.888 |
| `result/C68553/obo_concept` | 585 | 0.922 | 0.909 |
| `parameters/C25704/ncit_concept` | 442 | 0.767 | 0.759 |
| `assay/C42614/ncit_concept` | 402 | 0.962 | 0.971 |
| `parameters/C42614/obo_concept` | 383 | 0.935 | 0.943 |
| `assay/C42614/npo_concept` | 373 | 0.885 | 0.895 |
| `result/C42614/npo_concept` | 292 | 0.966 | 0.966 |
| `parameters/C25704/other_concept` | 224 | 0.953 | 0.944 |
| `parameters/C25704/obo_concept` | 149 | 0.815 | 0.789 |
| `result/C42614/ncit_concept` | 115 | 0.788 | 0.739 |

## Relations excluded from scoring

A held-out test on these cannot measure prediction quality.

| Relation | Edges | Edges per destination | Reason |
|---|---|---|---|
| `parameters/OBI_0000070/blank_node` | 83,233 | 1.0 | destinations are private to one source (blank-node bag) |
| `parameters/type/npo_concept` | 83,233 | 83233.0 | only 1 distinct destination(s): constant target |
| `result/OBI_0000070/blank_node` | 24,693 | 1.0 | destinations are private to one source (blank-node bag) |
| `result/type/other_concept` | 24,693 | 24693.0 | only 1 distinct destination(s): constant target |
| `assay/C93400/blank_node` | 22,329 | 1.0 | destinations are private to one source (blank-node bag) |
| `assay/NPO_1853/blank_node` | 22,329 | 1.0 | destinations are private to one source (blank-node bag) |
| `assay/type/obo_concept` | 22,329 | 22329.0 | only 1 distinct destination(s): constant target |
| `assay/C25372/ncit_concept` | 6,234 | 3117.0 | only 2 distinct destination(s): constant target |
| `result/C71478/npo_concept` | 1,874 | 1874.0 | only 1 distinct destination(s): constant target |
| `result/C71478/ncit_concept` | 1,153 | 576.5 | only 2 distinct destination(s): constant target |
| `material/ENM_8000292/blank_node` | 1,122 | 1.0 | destinations are private to one source (blank-node bag) |
| `material/NPO_1915/blank_node` | 1,122 | 1.0 | destinations are private to one source (blank-node bag) |

Do not replace the manuscript 0.95 reconstruction number with this table unless you adopt comment 1(a).
