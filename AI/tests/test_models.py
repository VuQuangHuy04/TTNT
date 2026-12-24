import sys
from pathlib import Path
import numpy as np
from scipy import sparse

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parents[1]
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

def create_synthetic_data(num_users=30, num_items=20, num_features=8):
    rng = np.random.RandomState(42)
    density = 0.15
    mask = rng.rand(num_users, num_items) < density
    for u in range(num_users):
        mask[u, rng.randint(0, num_items)] = True
    for i in range(num_items):
        mask[rng.randint(0, num_users), i] = True

    data = rng.uniform(1.0, 5.0, size=mask.sum()).astype(np.float32)
    rows, cols = np.where(mask)
    train_matrix = sparse.csr_matrix((data, (rows, cols)), shape=(num_users, num_items), dtype=np.float32)

    cat_indices = rng.randint(0, num_features, size=num_items)
    feat_data = np.ones(num_items, dtype=np.float32)
    feat_matrix = sparse.csr_matrix(
        (feat_data, (np.arange(num_items), cat_indices)),
        shape=(num_items, num_features),
        dtype=np.float32,
    )

    return train_matrix, feat_matrix

def run_all_model_tests():
    import tempfile
    train_matrix, feat_matrix = create_synthetic_data()
    save_path = Path(tempfile.gettempdir()) / "tmp_test_model.pkl"

    models = [
        PopularityRecommender(),
        ItemKNNRecommender(),
        UserKNNRecommender(n_neighbors=5),
        ContentBasedRecommender(),
        ImplicitALSRecommender(factors=8, iterations=2),
        BPRMFRecommender(factors=8, epochs=2, batch_size=32),
        NeuralCFRecommender(latent_dim_gmf=8, latent_dim_mlp=8, epochs=2, batch_size=32),
    ]

    for model in models:
        print(f"--> Kiểm thử mô hình: {model.name}...")
        if isinstance(model, ContentBasedRecommender):
            model.fit(train_matrix, feature_matrix=feat_matrix)
        else:
            model.fit(train_matrix, verbose=False)

        recs = model.recommend(user_idx=0, top_k=3, filter_already_liked=True)
        assert isinstance(recs, list), f"{model.name} recommend không trả về list"
        assert len(recs) <= 3, f"{model.name} trả về vượt quá top_k"
        if len(recs) > 0:
            iid, score = recs[0]
            assert isinstance(iid, int), f"{model.name} item_id không phải int"
            assert isinstance(score, float), f"{model.name} score không phải float"

        batch_recs = model.recommend_batch([0, 1], top_k=3, filter_already_liked=True)
        assert isinstance(batch_recs, dict), f"{model.name} batch_recs không phải dict"
        assert 0 in batch_recs and 1 in batch_recs

        model.save(save_path)
        loaded = model.__class__.load(save_path)
        assert loaded.name == model.name
        if save_path.exists():
            save_path.unlink()

        print(f"    [OK] {model.name} vượt qua tất cả kiểm thử!")

    print("\nTất cả 7 mô hình đã vượt qua toàn bộ các kiểm thử đơn vị thành công!")

def test_behavior_aware_scoring():
    mat = sparse.csr_matrix(
        np.array([
            [1.0, 2.0, 3.0, 4.0, 0.0],
            [5.0, 5.0, 5.0, 5.0, 1.0],
        ], dtype=np.float32)
    )
    pop = PopularityRecommender().fit(mat)
    recs = pop.recommend_with_behavior(
        user_idx=0,
        top_k=5,
        cart_items={1},
        purchased_items={2, 3},
        item_repeat_penalties={2: 0.65, 3: 0.10},
        cart_boost=1.15,
    )
    score_map = dict(recs)
    assert 0 in score_map and score_map[0] == 6.0
    assert abs(score_map[1] - 7.0 * 1.15) < 1e-4
    assert abs(score_map[2] - 8.0 * 0.65) < 1e-4
    assert abs(score_map[3] - 9.0 * 0.10) < 1e-4
    assert recs[0][0] == 1
    assert recs[-1][0] == 3
    print("    [OK] Cơ chế phân tầng hành vi (recommend_with_behavior) hoạt động chính xác!")

if __name__ == "__main__":
    run_all_model_tests()
    test_behavior_aware_scoring()
