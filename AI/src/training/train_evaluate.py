import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import numpy as np
import pandas as pd
from scipy import sparse
import pickle

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models import (
    PopularityRecommender,
    ItemKNNRecommender,
    UserKNNRecommender,
    ContentBasedRecommender,
    ImplicitALSRecommender,
    BPRMFRecommender,
    NeuralCFRecommender,
)
from src.models.base import build_item_repeat_penalties
from src.evaluation.evaluator import RecSysEvaluator

DATA_DIR = ROOT_DIR / "data" / "processed"

def _load_serving_context(eval_users: list[int]):
    eval_user_set = {int(u) for u in eval_users}
    user_cart_items = {}
    user_purchased_items = {}
    item_repeat_penalties = {}

    inter_path = DATA_DIR / "train_interactions.csv"
    if inter_path.exists():
        for chunk in pd.read_csv(
            inter_path,
            usecols=["user_idx", "item_idx", "addtocart_count", "transaction_count"],
            chunksize=500_000,
        ):
            sub = chunk[
                chunk["user_idx"].isin(eval_user_set)
                & ((chunk["transaction_count"] > 0) | (chunk["addtocart_count"] > 0))
            ]
            for row in sub.itertuples(index=False):
                u_idx = int(row.user_idx)
                i_idx = int(row.item_idx)
                if int(row.transaction_count) > 0:
                    user_purchased_items.setdefault(u_idx, set()).add(i_idx)
                elif int(row.addtocart_count) > 0:
                    user_cart_items.setdefault(u_idx, set()).add(i_idx)

    map_path = DATA_DIR / "id_mappings.pkl"
    cat_path = DATA_DIR / "products_catalog.csv"
    if map_path.exists() and cat_path.exists():
        with open(map_path, "rb") as f:
            item2idx = pickle.load(f).get("item2idx", {})
        cat_df = pd.read_csv(cat_path, usecols=["itemid", "category_name"])
        catalog_dict = cat_df.set_index("itemid").to_dict(orient="index")
        item_repeat_penalties = build_item_repeat_penalties(item2idx, catalog_dict)

    return user_cart_items, user_purchased_items, item_repeat_penalties

def get_safe_output_dir():
    default_dir = ROOT_DIR / "results"
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
        test_file = default_dir / ".write_test"
        with open(test_file, "w") as f:
            f.write("test")
        test_file.unlink()
        return default_dir
    except Exception:
        return Path(tempfile.gettempdir())

def run_benchmark(
    selected_models=None,
    sample_users=2000,
    eval_target="all",
    eval_mode="benchmark",
    factors=32,
    epochs=5,
    save_models=False,
    verbose=True,
):
    if eval_mode not in ("benchmark", "serving"):
        raise ValueError(f"eval_mode không hợp lệ: {eval_mode}")

    start_all = time.time()
    out_dir = get_safe_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("\n" + "#" * 80)
        print("KHỞI CHẠY THỰC NGHIỆM ĐÁNH GIÁ 7 MÔ HÌNH HỆ THỐNG GỢI Ý")
        print("#" * 80)
        print(f"- Số user đánh giá tập Test: {sample_users}")
        print(f"- Mục tiêu đánh giá: {eval_target} | Chế độ đánh giá: {eval_mode}")
        print(f"- Số chiều tiềm ẩn (Factors): {factors} | Số Epochs: {epochs}")

    train_matrix_file = DATA_DIR / "train_user_item_matrix.npz"
    feat_matrix_file = DATA_DIR / "item_features_matrix.npz"
    gt_file = DATA_DIR / "test_ground_truth.pkl"

    if not train_matrix_file.exists() or not gt_file.exists():
        raise FileNotFoundError("Thiếu dữ liệu tiền xử lý. Hãy chạy run_pipeline.py trước.")

    if verbose:
        print("\nĐang nạp ma trận huấn luyện và Ground Truth...")
    train_matrix = sparse.load_npz(train_matrix_file)
    feat_matrix = sparse.load_npz(feat_matrix_file) if feat_matrix_file.exists() else None

    with open(gt_file, "rb") as f:
        ground_truth = pickle.load(f)

    if verbose:
        print(f"Ma trận huấn luyện: {train_matrix.shape[0]:,} users x {train_matrix.shape[1]:,} items (Non-zeros: {train_matrix.nnz:,})")
        print(f"Tập Ground Truth: {len(ground_truth):,} Warm Users")

    all_models_dict = {
        "Popularity": PopularityRecommender(),
        "ItemKNN": ItemKNNRecommender(shrinkage=10.0),
        "UserKNN": UserKNNRecommender(n_neighbors=50),
        "ContentBased": ContentBasedRecommender(),
        "ImplicitALS": ImplicitALSRecommender(factors=factors, iterations=3, alpha=20.0),
        "BPR-MF": BPRMFRecommender(factors=factors, epochs=epochs, batch_size=4096, lr=0.005),
        "NeuralCF": NeuralCFRecommender(latent_dim_gmf=16, latent_dim_mlp=16, epochs=epochs, batch_size=4096),
    }

    if selected_models:
        chosen_names = [m.strip() for m in selected_models.split(",")]
        models_to_run = [all_models_dict[name] for name in chosen_names if name in all_models_dict]
    else:
        models_to_run = list(all_models_dict.values())

    evaluator = RecSysEvaluator(
        ground_truth=ground_truth,
        k_list=[5, 10, 20],
        eval_target=eval_target,
        sample_users=sample_users,
        random_state=42,
    )

    user_cart_items, user_purchased_items, item_repeat_penalties = (
        _load_serving_context(evaluator.eval_users)
        if eval_mode == "serving"
        else (None, None, None)
    )

    results_list = []

    for idx, model in enumerate(models_to_run, 1):
        if verbose:
            print("\n" + "=" * 70)
            print(f"[{idx}/{len(models_to_run)}] MÔ HÌNH: {model.name}")
            print("=" * 70)

        t_train_start = time.time()
        if isinstance(model, ContentBasedRecommender):
            model.fit(train_matrix, feature_matrix=feat_matrix)
        else:
            model.fit(train_matrix, verbose=verbose)
        train_duration = time.time() - t_train_start

        if verbose:
            print(f"-> Thời gian huấn luyện [{model.name}]: {train_duration:.2f}s")

        eval_res = evaluator.evaluate_model(
            model=model,
            filter_already_liked=True,
            eval_mode=eval_mode,
            user_cart_items=user_cart_items,
            user_purchased_items=user_purchased_items,
            item_repeat_penalties=item_repeat_penalties,
            verbose=verbose,
        )
        eval_res["train_time_sec"] = train_duration
        results_list.append(eval_res)

        if save_models:
            save_path = out_dir / f"{model.name.lower()}_model.pkl"
            try:
                model.save(save_path)
                if verbose:
                    print(f"Đã lưu mô hình tại: {save_path}")
            except Exception as e:
                if verbose:
                    print(f"Không thể lưu mô hình: {e}")

    df_results = pd.DataFrame(results_list)

    main_cols = [
        "model", "train_time_sec", "latency_ms_per_user",
        "Precision@5", "Recall@5", "NDCG@5", "MAP@5", "HitRate@5",
        "Precision@10", "Recall@10", "NDCG@10", "MAP@10", "HitRate@10", "MRR@10", "Coverage@10",
        "Precision@20", "Recall@20", "NDCG@20", "MAP@20", "HitRate@20",
    ]
    cols_to_use = [c for c in main_cols if c in df_results.columns]
    df_results = df_results[cols_to_use]

    prefix = "serving" if eval_mode == "serving" else "benchmark"
    csv_path = out_dir / f"{prefix}_results.csv"
    json_path = out_dir / f"{prefix}_results.json"
    df_results.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_list, f, indent=2, ensure_ascii=False)

    total_time = time.time() - start_all

    if verbose:
        print("\n" + "#" * 80)
        print("TỔNG HỢP KẾT QUẢ ĐỐI ĐẦU 7 MÔ HÌNH TRÊN 5 THANG ĐO (BENCHMARK TOP-10):")
        print("#" * 80)
        top10_cols = ["model", "Precision@10", "Recall@10", "NDCG@10", "MAP@10", "HitRate@10", "train_time_sec", "latency_ms_per_user"]
        print(df_results[[c for c in top10_cols if c in df_results.columns]].to_string(index=False))
        print("\n" + "=" * 80)
        print(f"HOÀN THÀNH TOÀN BỘ THỰC NGHIỆM TRONG {total_time:.2f} GIÂY!")
        print(f"Đã lưu kết quả tại: {csv_path} và {json_path}")
        print("=" * 80)

    return df_results, results_list

def main():
    parser = argparse.ArgumentParser(description="Chạy Benchmark 7 mô hình gợi ý RecSys")
    parser.add_argument("--models", type=str, default=None, help="Danh sách mô hình cần chạy cách nhau bằng dấu phẩy")
    parser.add_argument("--sample-users", type=str, default="2000", help="Số lượng warm users để đánh giá (mặc định 2000, hoặc 'all')")
    parser.add_argument("--eval-target", type=str, default="all", choices=["all", "purchases"], help="Mục tiêu đánh giá")
    parser.add_argument("--eval-mode", type=str, default="benchmark", choices=["benchmark", "serving"], help="Chế độ đánh giá")
    parser.add_argument("--factors", type=int, default=32, help="Số chiều latent factors cho ALS, BPR")
    parser.add_argument("--epochs", type=int, default=5, help="Số epochs cho BPR, NeuralCF")
    parser.add_argument("--save-models", action="store_true", help="Lưu trọng số mô hình sau khi train")

    args = parser.parse_args()
    sample_users = None if args.sample_users.lower() == "all" else int(args.sample_users)

    run_benchmark(
        selected_models=args.models,
        sample_users=sample_users,
        eval_target=args.eval_target,
        eval_mode=args.eval_mode,
        factors=args.factors,
        epochs=args.epochs,
        save_models=args.save_models,
        verbose=True,
    )

if __name__ == "__main__":
    main()

