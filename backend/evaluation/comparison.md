# ReliableRAG evaluation (top-K = 5)

## all (n = 18)

| Metric | standard | reliable | reliable_wide | Delta (reliable - standard) |
|---|---|---|---|---|
| Version Accuracy (top-1) | 0.444 | 0.944 | 1.000 | +0.500 |
| Retrieval Accuracy (Hit@K) | 0.889 | 0.889 | 1.000 | +0.000 |
| Precision@K | 0.200 | 0.200 | 0.489 | +0.000 |
| Recall@K | 0.889 | 0.889 | 1.000 | +0.000 |
| MRR | 0.576 | 0.889 | 0.926 | +0.313 |
| nDCG@K | 0.654 | 0.889 | 0.944 | +0.235 |
| Outdated Retrieval Rate | 0.772 | 0.772 | 0.133 | +0.000 |
| Top-1 Outdated Rate | 0.556 | 0.056 | 0.000 | -0.500 |
| Hit@K (topical) | 0.944 | 0.944 | 1.000 | +0.000 |
| Precision@K (topical) | 0.911 | 0.911 | 0.600 | +0.000 |
| Recall@K (topical) | 0.944 | 0.944 | 1.000 | +0.000 |
| MRR (topical) | 0.944 | 0.944 | 0.926 | +0.000 |
| nDCG@K (topical) | 0.944 | 0.944 | 0.944 | +0.000 |

## version_sensitive (n = 5)

| Metric | standard | reliable | reliable_wide | Delta (reliable - standard) |
|---|---|---|---|---|
| Version Accuracy (top-1) | 0.600 | 1.000 | 1.000 | +0.400 |
| Retrieval Accuracy (Hit@K) | 1.000 | 1.000 | 1.000 | +0.000 |
| Precision@K | 0.240 | 0.240 | 0.680 | +0.000 |
| Recall@K | 1.000 | 1.000 | 1.000 | +0.000 |
| MRR | 0.717 | 1.000 | 1.000 | +0.283 |
| nDCG@K | 0.786 | 1.000 | 1.000 | +0.214 |
| Outdated Retrieval Rate | 0.760 | 0.760 | 0.080 | +0.000 |
| Top-1 Outdated Rate | 0.400 | 0.000 | 0.000 | -0.400 |
| Hit@K (topical) | 1.000 | 1.000 | 1.000 | +0.000 |
| Precision@K (topical) | 1.000 | 1.000 | 0.760 | +0.000 |
| Recall@K (topical) | 1.000 | 1.000 | 1.000 | +0.000 |
| MRR (topical) | 1.000 | 1.000 | 1.000 | +0.000 |
| nDCG@K (topical) | 1.000 | 1.000 | 1.000 | +0.000 |

## stable (n = 13)

| Metric | standard | reliable | reliable_wide | Delta (reliable - standard) |
|---|---|---|---|---|
| Version Accuracy (top-1) | 0.385 | 0.923 | 1.000 | +0.538 |
| Retrieval Accuracy (Hit@K) | 0.846 | 0.846 | 1.000 | +0.000 |
| Precision@K | 0.185 | 0.185 | 0.415 | +0.000 |
| Recall@K | 0.846 | 0.846 | 1.000 | +0.000 |
| MRR | 0.522 | 0.846 | 0.897 | +0.324 |
| nDCG@K | 0.603 | 0.846 | 0.923 | +0.243 |
| Outdated Retrieval Rate | 0.777 | 0.777 | 0.154 | +0.000 |
| Top-1 Outdated Rate | 0.615 | 0.077 | 0.000 | -0.538 |
| Hit@K (topical) | 0.923 | 0.923 | 1.000 | +0.000 |
| Precision@K (topical) | 0.877 | 0.877 | 0.538 | +0.000 |
| Recall@K (topical) | 0.923 | 0.923 | 1.000 | +0.000 |
| MRR (topical) | 0.923 | 0.923 | 0.897 | +0.000 |
| nDCG@K (topical) | 0.923 | 0.923 | 0.923 | +0.000 |

Strict metrics count a chunk as relevant only if its page matches AND it comes
from the expected version; '(topical)' metrics ignore the version.
Hallucination / citation metrics are citation-level proxies, not a judgement
of every sentence. Outdated rates ignore unversioned collections.
