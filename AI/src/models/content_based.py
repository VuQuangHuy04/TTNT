from pathlib import Path
import numpy as np
import torch
from scipy import sparse
from sklearn.preprocessing import normalize

from .base import BaseRecommender

class ContentBasedRecommender(BaseRecommender):
    def __init__(self, feature_matrix_path: str | Path = None):
        super().__init__(name="ContentBased")
        self.feature_matrix_path = feature_matrix_path
        self.item_features_norm = None
        self.fallback_popular_items = None

    def fit(self, train_matrix: sparse.csr_matrix, feature_matrix: sparse.csr_matrix = None, **kwargs):
        self.train_matrix = train_matrix
        self.num_users, self.num_items = train_matrix.shape

        if feature_matrix is None:
            if self.feature_matrix_path is not None and Path(self.feature_matrix_path).exists():
                feat = sparse.load_npz(self.feature_matrix_path)
            else:
                default_path = Path("data/processed/item_features_matrix.npz")
                if default_path.exists():
                    feat = sparse.load_npz(default_path)
                else:
                    raise FileNotFoundError("Không tìm thấy ma trận đặc trưng item_features_matrix.npz")
        else:
            feat = feature_matrix

        if feat.shape[0] != self.num_items:
            raise ValueError(f"Feature matrix có {feat.shape[0]} items, khác với train {self.num_items} items")

        self.item_features_norm = normalize(feat, norm="l2", axis=1).astype(np.float32)

        csc = train_matrix.tocsc()
        pop_scores = np.array(csc.sum(axis=0)).ravel()
        self.fallback_popular_items = np.argsort(-pop_scores)[:100].astype(np.int32)

        self.is_fitted = True
        return self

    def recommend(
        self,
        user_idx: int,
        top_k: int = 10,
        filter_already_liked: bool = True,
    ) -> list[tuple[int, float]]:
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit().")

        batch_result = self.recommend_batch(
            [user_idx], top_k=top_k, filter_already_liked=filter_already_liked
        )
        return batch_result.get(user_idx, [])

    def recommend_batch(
        self,
        user_indices: list[int] | np.ndarray,
        top_k: int = 10,
        filter_already_liked: bool = True,
        batch_size: int = 256,
    ) -> dict[int, list[tuple[int, float]]]:
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit().")

        user_indices = np.array(user_indices, dtype=np.int32)
        total = len(user_indices)
        results = {}

        for start_idx in range(0, total, batch_size):
            end_idx = min(start_idx + batch_size, total)
            batch_uids = user_indices[start_idx:end_idx]

            batch_train = self.train_matrix[batch_uids]

            profiles = batch_train.dot(self.item_features_norm).toarray()
            profiles_norm = normalize(profiles, norm="l2", axis=1).astype(np.float32)

            scores_t = self.item_features_norm.dot(profiles_norm.T)
            scores = scores_t.T.astype(np.float32)

            if filter_already_liked:
                for row_i, uid in enumerate(batch_uids):
                    interacted = self._get_interacted_items(int(uid))
                    if interacted:
                        scores[row_i, list(interacted)] = -1e9

            scores_tensor = torch.from_numpy(scores)
            topk_vals, topk_indices = torch.topk(scores_tensor, k=top_k, dim=1)

            topk_vals = topk_vals.numpy()
            topk_indices = topk_indices.numpy()

            for row_i, uid in enumerate(batch_uids):
                uid = int(uid)
                u_res = []
                for k in range(top_k):
                    iid = int(topk_indices[row_i, k])
                    score = float(topk_vals[row_i, k])
                    if score > -1e8 and score > 0:
                        u_res.append((iid, score))

                if len(u_res) < top_k:
                    interacted = self._get_interacted_items(uid)
                    added = {r[0] for r in u_res} | interacted
                    for f_item in self.fallback_popular_items:
                        f_item = int(f_item)
                        if f_item not in added:
                            u_res.append((f_item, 0.0))
                            if len(u_res) >= top_k:
                                break
                results[uid] = u_res

        return results

