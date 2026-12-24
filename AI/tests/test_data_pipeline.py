import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"

def test_data_files_exist():
    required_files = [
        "cleaned_events.csv",
        "train_events.csv",
        "test_events.csv",
        "train_interactions.csv",
        "train_user_item_matrix.npz",
        "id_mappings.pkl",
        "test_ground_truth.pkl",
    ]
    for fname in required_files:
        fpath = DATA_DIR / fname
        assert fpath.exists(), f"Thiếu tệp dữ liệu: {fname}"
    print("    [OK] Tất cả các tệp tiền xử lý cốt lõi đều tồn tại.")

def test_id_mappings_bijection():
    with open(DATA_DIR / "id_mappings.pkl", "rb") as f:
        mappings = pickle.load(f)

    user2idx = mappings["user2idx"]
    idx2user = mappings["idx2user"]
    item2idx = mappings["item2idx"]
    idx2item = mappings["idx2item"]

    assert len(user2idx) == len(idx2user), "Số lượng user2idx và idx2user không khớp"
    assert len(item2idx) == len(idx2item), "Số lượng item2idx và idx2item không khớp"

    for u_raw, u_idx in list(user2idx.items())[:1000]:
        assert idx2user[u_idx] == u_raw, f"Lỗi ánh xạ user: {u_raw} != {idx2user[u_idx]}"

    for i_raw, i_idx in list(item2idx.items())[:1000]:
        assert idx2item[i_idx] == i_raw, f"Lỗi ánh xạ item: {i_raw} != {idx2item[i_idx]}"

    print(f"    [OK] ID Mappings hoàn toàn song ánh ({len(user2idx):,} users, {len(item2idx):,} items).")

def test_matrix_properties():
    mat = sparse.load_npz(DATA_DIR / "train_user_item_matrix.npz")
    assert mat.dtype == np.float32, f"Sai kiểu dữ liệu ma trận: {mat.dtype} (yêu cầu float32)"
    assert mat.shape[0] > 0 and mat.shape[1] > 0, "Ma trận rỗng"
    assert mat.nnz > 0, "Ma trận không có phần tử khác không"
    assert (mat.data > 0).all(), "Điểm tin cậy tương tác phải dương"

    print(f"    [OK] Ma trận tương tác CSR hợp lệ: shape {mat.shape}, nnz {mat.nnz:,}, dtype {mat.dtype}.")

def test_temporal_split_integrity():
    train_df = pd.read_csv(DATA_DIR / "train_events.csv", usecols=["timestamp", "event_time"])
    test_df = pd.read_csv(DATA_DIR / "test_events.csv", usecols=["timestamp", "event_time"])

    max_train_ts = train_df["timestamp"].max()
    min_test_ts = test_df["timestamp"].min()

    assert max_train_ts <= min_test_ts, (
        f"Lỗi rò rỉ dữ liệu theo thời gian (Data Leakage): max_train_ts ({max_train_ts}) > min_test_ts ({min_test_ts})"
    )
    print(f"    [OK] Temporal Split chuẩn xác: Train timestamp <= {max_train_ts} < Test timestamp >= {min_test_ts}.")

def test_ground_truth_integrity():
    with open(DATA_DIR / "test_ground_truth.pkl", "rb") as f:
        gt = pickle.load(f)

    assert len(gt) > 0, "Ground truth rỗng"
    for uid, data in list(gt.items())[:500]:
        assert "all" in data and "purchases" in data
        assert isinstance(data["all"], set)
        assert isinstance(data["purchases"], set)
        assert data["purchases"].issubset(data["all"]), "Purchases phải là tập con của All interactions"

    print(f"    [OK] Test Ground Truth hợp lệ với {len(gt):,} Warm Users.")

def main():
    print("\nKiểm thử tính toàn vẹn của Dữ liệu & Pipeline:")
    test_data_files_exist()
    test_id_mappings_bijection()
    test_matrix_properties()
    test_temporal_split_integrity()
    test_ground_truth_integrity()
    print("\nTất cả kiểm thử tính toàn vẹn dữ liệu đã hoàn thành xuất sắc!\n")

if __name__ == "__main__":
    main()

