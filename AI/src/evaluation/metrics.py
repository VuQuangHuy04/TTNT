import math
from typing import Iterable, Set

def precision_at_k(recommended: list[int], ground_truth: set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    rec_k = recommended[:k]
    hits = sum(1 for item in rec_k if item in ground_truth)
    return hits / float(k)

def recall_at_k(recommended: list[int], ground_truth: set[int], k: int) -> float:
    if not ground_truth or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    hits = sum(1 for item in rec_k if item in ground_truth)
    return hits / float(len(ground_truth))

def ndcg_at_k(recommended: list[int], ground_truth: set[int], k: int) -> float:
    if not ground_truth or k <= 0:
        return 0.0

    rec_k = recommended[:k]
    dcg = 0.0
    for rank_idx, item in enumerate(rec_k, start=1):
        if item in ground_truth:
            dcg += 1.0 / math.log2(rank_idx + 1)

    if dcg == 0.0:
        return 0.0

    ideal_hits = min(k, len(ground_truth))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))

    return dcg / idcg if idcg > 0.0 else 0.0

def map_at_k(recommended: list[int], ground_truth: set[int], k: int) -> float:
    if not ground_truth or k <= 0:
        return 0.0

    rec_k = recommended[:k]
    running_hits = 0
    precision_sum = 0.0

    for rank_idx, item in enumerate(rec_k, start=1):
        if item in ground_truth:
            running_hits += 1
            precision_sum += running_hits / float(rank_idx)

    if running_hits == 0:
        return 0.0

    denominator = min(k, len(ground_truth))
    return precision_sum / float(denominator)

def hit_rate_at_k(recommended: list[int], ground_truth: set[int], k: int) -> float:
    if not ground_truth or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    return 1.0 if any(item in ground_truth for item in rec_k) else 0.0

def mrr_at_k(recommended: list[int], ground_truth: set[int], k: int) -> float:
    if not ground_truth or k <= 0:
        return 0.0
    rec_k = recommended[:k]
    for rank_idx, item in enumerate(rec_k, start=1):
        if item in ground_truth:
            return 1.0 / float(rank_idx)
    return 0.0

def calculate_catalog_coverage(all_recommended: Iterable[list[int]], total_unique_items: int) -> float:
    if total_unique_items <= 0:
        return 0.0
    distinct_recs = set()
    for recs in all_recommended:
        distinct_recs.update(recs)
    return len(distinct_recs) / float(total_unique_items)

