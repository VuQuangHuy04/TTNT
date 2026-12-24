import argparse
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.training.train_evaluate import run_benchmark

def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark 7 Mô hình Gợi ý Sản phẩm Thương mại Điện tử",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Danh sách mô hình cần chạy (mặc định chạy cả 7 mô hình: Popularity,ItemKNN,UserKNN,ContentBased,ImplicitALS,BPR-MF,NeuralCF)",
    )
    parser.add_argument(
        "--sample-users",
        type=str,
        default="2000",
        help="Số lượng warm users để đánh giá ('2000' để benchmark nhanh hoặc 'all' để đánh giá toàn bộ 23k warm users)",
    )
    parser.add_argument(
        "--eval-target",
        type=str,
        default="all",
        choices=["all", "purchases"],
        help="Mục tiêu đánh giá: 'all' (mọi tương tác test) hoặc 'purchases' (chỉ giao dịch mua test)",
    )
    parser.add_argument(
        "--eval-mode",
        type=str,
        default="benchmark",
        choices=["benchmark", "serving"],
        help="Chế độ đánh giá: 'benchmark' (lọc toàn bộ Train để đo Novelty) hoặc 'serving' (phân tầng hành vi thực tế)",
    )
    parser.add_argument(
        "--factors",
        type=int,
        default=32,
        help="Số chiều vector tiềm ẩn cho các mô hình phân rã ma trận (ALS, BPR)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Số epoch huấn luyện cho BPR-MF và NeuralCF",
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Lưu trọng số các mô hình sau khi huấn luyện",
    )
    return parser.parse_args()

def main():
    args = parse_args()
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

