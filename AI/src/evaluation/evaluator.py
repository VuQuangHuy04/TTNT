from pathlib import Path
import time
import numpy as np
import pandas as pd

from .metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    map_at_k,
    hit_rate_at_k,
    mrr_at_k,
    calculate_catalog_coverage,
)
from ..models.base import BaseRecommender

class RecSysEvaluator:
    def __init__(
        self,
        ground_truth: dict,
        k_list: list[int] = None,
        eval_target: str = "all",
        sample_users: int = 2000,
        random_state: int = 42,
    ):
        self.ground_truth = ground_truth
        self.k_list = sorted(k_list) if k_list else [5, 10, 20]
        self.max_k = max(self.k_list)
        self.eval_target = eval_target
        self.random_state = random_state

        valid_users = [
            uid for uid, targets in ground_truth.items()
            if len(targets.get(self.eval_target, set())) > 0
        ]

        if sample_users is not None and str(sample_users).lower() != "all" and int(sample_users) < len(valid_users):
            rng = np.random.RandomState(self.random_state)
            self.eval_users = rng.choice(valid_users, size=int(sample_users), replace=False).tolist()
        else:
            self.eval_users = valid_users

        self.num_eval_users = len(self.eval_users)

    def evaluate_model(
        self,
        model: BaseRecommender,
        filter_already_liked: bool = True,
        eval_mode: str = "benchmark",
        user_cart_items: dict[int, set[int]] = None,
        user_purchased_items: dict[int, set[int]] = None,
        item_repeat_penalties: dict[int, float] = None,
        verbose: bool = True,
    ) -> dict:
        if eval_mode not in ("benchmark", "serving"):
            raise ValueError(f"eval_mode không hợp lệ: {eval_mode}")

        if verbose:
            print(
                f"\n--- Đang đánh giá mô hình: [{model.name}] trên {self.num_eval_users:,} warm users "
                f"(Target: {self.eval_target} | Mode: {eval_mode}) ---"
            )

        start_time = time.time()
        if eval_mode == "serving":
            user_recommendations = model.recommend_batch_with_behavior(
                self.eval_users,
                top_k=self.max_k,
                user_cart_items=user_cart_items,
                user_purchased_items=user_purchased_items,
                item_repeat_penalties=item_repeat_penalties,
            )
        else:
            user_recommendations = model.recommend_batch(
                self.eval_users,
                top_k=self.max_k,
                filter_already_liked=filter_already_liked,
            )
        total_time = time.time() - start_time
        latency_ms_per_user = (total_time / max(1, self.num_eval_users)) * 1000.0

        metrics_sum = {
            k: {
                "Precision": 0.0,
                "Recall": 0.0,
                "NDCG": 0.0,
                "MAP": 0.0,
                "HitRate": 0.0,
                "MRR": 0.0,
            }
            for k in self.k_list
        }

        all_rec_items_top_k = {k: [] for k in self.k_list}

        for uid in self.eval_users:
            gt_items = self.ground_truth[uid][self.eval_target]
            recs_with_scores = user_recommendations.get(uid, [])
            rec_items = [item_id for (item_id, _) in recs_with_scores]

            for k in self.k_list:
                rec_k = rec_items[:k]
                all_rec_items_top_k[k].append(rec_k)

                metrics_sum[k]["Precision"] += precision_at_k(rec_k, gt_items, k)
                metrics_sum[k]["Recall"] += recall_at_k(rec_k, gt_items, k)
                metrics_sum[k]["NDCG"] += ndcg_at_k(rec_k, gt_items, k)
                metrics_sum[k]["MAP"] += map_at_k(rec_k, gt_items, k)
                metrics_sum[k]["HitRate"] += hit_rate_at_k(rec_k, gt_items, k)
                metrics_sum[k]["MRR"] += mrr_at_k(rec_k, gt_items, k)

        results = {
            "model": model.name,
            "eval_users": self.num_eval_users,
            "latency_ms_per_user": latency_ms_per_user,
        }

        n = float(self.num_eval_users)
        for k in self.k_list:
            coverage = calculate_catalog_coverage(
                all_rec_items_top_k[k],
                total_unique_items=getattr(model, "num_items", 212853),
            )
            results[f"Precision@{k}"] = metrics_sum[k]["Precision"] / n
            results[f"Recall@{k}"] = metrics_sum[k]["Recall"] / n
            results[f"NDCG@{k}"] = metrics_sum[k]["NDCG"] / n
            results[f"MAP@{k}"] = metrics_sum[k]["MAP"] / n
            results[f"HitRate@{k}"] = metrics_sum[k]["HitRate"] / n
            results[f"MRR@{k}"] = metrics_sum[k]["MRR"] / n
            results[f"Coverage@{k}"] = coverage

        if verbose:
            k_main = 10 if 10 in self.k_list else self.k_list[0]
            print(
                f"[{model.name}] K={k_main} | "
                f"Precision: {results[f'Precision@{k_main}']:.4f} | "
                f"Recall: {results[f'Recall@{k_main}']:.4f} | "
                f"NDCG: {results[f'NDCG@{k_main}']:.4f} | "
                f"MAP: {results[f'MAP@{k_main}']:.4f} | "
                f"HitRate: {results[f'HitRate@{k_main}']:.4f} | "
                f"Latency: {latency_ms_per_user:.2f}ms/user"
            )

        return results

    def compare_models(
        self,
        models: list[BaseRecommender],
        filter_already_liked: bool = True,
        verbose: bool = True,
    ) -> pd.DataFrame:
        rows = []
        for model in models:
            res = self.evaluate_model(
                model, filter_already_liked=filter_already_liked, verbose=verbose
            )
            rows.append(res)
        df_results = pd.DataFrame(rows)
        return df_results

