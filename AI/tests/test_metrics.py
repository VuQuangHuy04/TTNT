import math
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    map_at_k,
    hit_rate_at_k,
    mrr_at_k,
    calculate_catalog_coverage,
)

def test_metrics_perfect_ranking():
    rec = [1, 2, 3, 4, 5]
    gt = {1, 2, 3}

    assert precision_at_k(rec, gt, 3) == 1.0
    assert recall_at_k(rec, gt, 3) == 1.0
    assert ndcg_at_k(rec, gt, 3) == 1.0
    assert map_at_k(rec, gt, 3) == 1.0
    assert hit_rate_at_k(rec, gt, 3) == 1.0
    assert mrr_at_k(rec, gt, 3) == 1.0

def test_metrics_no_hits():
    rec = [10, 20, 30]
    gt = {1, 2, 3}

    assert precision_at_k(rec, gt, 3) == 0.0
    assert recall_at_k(rec, gt, 3) == 0.0
    assert ndcg_at_k(rec, gt, 3) == 0.0
    assert map_at_k(rec, gt, 3) == 0.0
    assert hit_rate_at_k(rec, gt, 3) == 0.0
    assert mrr_at_k(rec, gt, 3) == 0.0

def test_metrics_partial_ranking():
    rec = [10, 2, 30, 4, 50]
    gt = {2, 4}

    assert precision_at_k(rec, gt, 5) == 2.0 / 5.0
    assert recall_at_k(rec, gt, 5) == 2.0 / 2.0
    assert hit_rate_at_k(rec, gt, 5) == 1.0
    assert mrr_at_k(rec, gt, 5) == 1.0 / 2.0

    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    idcg = 1.0 + 1.0 / math.log2(3)
    assert math.isclose(ndcg_at_k(rec, gt, 5), dcg / idcg, rel_tol=1e-5)

    assert math.isclose(map_at_k(rec, gt, 5), 0.5, rel_tol=1e-5)

def test_coverage():
    recs = [[1, 2, 3], [3, 4, 5], [1, 5, 6]]
    assert calculate_catalog_coverage(recs, total_unique_items=12) == 6 / 12

if __name__ == "__main__":
    test_metrics_perfect_ranking()
    test_metrics_no_hits()
    test_metrics_partial_ranking()
    test_coverage()
    print("Mọi bài kiểm tra tính toán thang đo đều vượt qua hoàn hảo!")
