from pathlib import Path
import numpy as np
from scipy import sparse

from .base import BaseRecommender

class PopularityRecommender(BaseRecommender):
    def __init__(self):
        super().__init__(name="Popularity")
        self.item_scores = None
        self.sorted_items = None

    def fit(self, train_matrix: sparse.csr_matrix, **kwargs):
        self.train_matrix = train_matrix
        self.num_users, self.num_items = train_matrix.shape

        csc_matrix = train_matrix.tocsc()
        scores = np.array(csc_matrix.sum(axis=0)).ravel().astype(np.float32)
        self.item_scores = scores

        self.sorted_items = np.argsort(-scores).astype(np.int32)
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

        interacted = self._get_interacted_items(user_idx) if filter_already_liked else set()

        recommendations = []
        for item_idx in self.sorted_items:
            item_idx = int(item_idx)
            if item_idx not in interacted:
                recommendations.append((item_idx, float(self.item_scores[item_idx])))
                if len(recommendations) >= top_k:
                    break

        return recommendations

    def recommend_batch(
        self,
        user_indices: list[int] | np.ndarray,
        top_k: int = 10,
        filter_already_liked: bool = True,
    ) -> dict[int, list[tuple[int, float]]]:
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit().")

        results = {}
        buffer_size = top_k + 50
        candidate_items = self.sorted_items[:buffer_size]

        for uid in user_indices:
            uid = int(uid)
            interacted = self._get_interacted_items(uid) if filter_already_liked else set()
            recs = []
            for iid in candidate_items:
                iid = int(iid)
                if iid not in interacted:
                    recs.append((iid, float(self.item_scores[iid])))
                    if len(recs) >= top_k:
                        break
            if len(recs) < top_k:
                for iid in self.sorted_items[buffer_size:]:
                    iid = int(iid)
                    if iid not in interacted:
                        recs.append((iid, float(self.item_scores[iid])))
                        if len(recs) >= top_k:
                            break
            results[uid] = recs

        return results

