from pathlib import Path
import numpy as np
import torch
from scipy import sparse
from sklearn.preprocessing import normalize

from .base import BaseRecommender

class ItemKNNRecommender(BaseRecommender):
    def __init__(self, shrinkage: float = 10.0, top_k_neighbors: int = 100):
        super().__init__(name="ItemKNN")
        self.shrinkage = float(shrinkage)
        self.top_k_neighbors = int(top_k_neighbors)
        self.norm_mat_csr = None
        self.norm_mat_csc = None

    def fit(self, train_matrix: sparse.csr_matrix, **kwargs):
        self.train_matrix = train_matrix
        self.num_users, self.num_items = train_matrix.shape

        norm_mat = normalize(train_matrix, norm="l2", axis=0)
        self.norm_mat_csr = norm_mat.tocsr().astype(np.float32)
        self.norm_mat_csc = norm_mat.tocsc().astype(np.float32)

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

            affinity = batch_train.dot(self.norm_mat_csc.T)

            scores_sparse = affinity.dot(self.norm_mat_csr)
            scores = scores_sparse.toarray()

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
                u_res = []
                for k in range(top_k):
                    iid = int(topk_indices[row_i, k])
                    score = float(topk_vals[row_i, k])
                    if score > -1e8 and score > 0:
                        u_res.append((iid, score))
                    elif score > -1e8:
                        u_res.append((iid, 0.0))
                results[int(uid)] = u_res

        return results

