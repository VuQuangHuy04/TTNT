from pathlib import Path
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from .base import BaseRecommender

class UserKNNRecommender(BaseRecommender):
    def __init__(self, n_neighbors: int = 50, min_similarity: float = 0.0):
        super().__init__(name="UserKNN")
        self.n_neighbors = int(n_neighbors)
        self.min_similarity = float(min_similarity)
        self.norm_rows_csr = None
        self.norm_cols_csc = None
        self.fallback_popular_items = None

    def fit(self, train_matrix: sparse.csr_matrix, **kwargs):
        self.train_matrix = train_matrix
        self.num_users, self.num_items = train_matrix.shape

        norm_rows = normalize(train_matrix, norm="l2", axis=1).astype(np.float32)
        self.norm_rows_csr = norm_rows.tocsr()
        self.norm_cols_csc = norm_rows.tocsc()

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

        if user_idx >= self.num_users:
            return [(int(i), 0.0) for i in self.fallback_popular_items[:top_k]]

        r_u = self.norm_rows_csr.getrow(user_idx)
        interacted_items = set(r_u.indices)

        if not interacted_items:
            return [(int(i), 0.0) for i in self.fallback_popular_items[:top_k]]

        cand_users = np.unique(self.norm_cols_csc[:, list(interacted_items)].indices)
        cand_users = cand_users[cand_users != user_idx]

        if len(cand_users) == 0:
            recs = []
            for iid in self.fallback_popular_items:
                if iid not in interacted_items:
                    recs.append((int(iid), 0.0))
                    if len(recs) >= top_k:
                        break
            return recs

        sub_users = self.norm_rows_csr[cand_users]
        sims = (sub_users.dot(r_u.T)).toarray().ravel()

        if self.min_similarity > 0:
            valid_mask = sims >= self.min_similarity
            cand_users = cand_users[valid_mask]
            sims = sims[valid_mask]

        if len(sims) == 0:
            recs = []
            for iid in self.fallback_popular_items:
                if iid not in interacted_items:
                    recs.append((int(iid), 0.0))
                    if len(recs) >= top_k:
                        break
            return recs

        if len(sims) > self.n_neighbors:
            top_part = np.argpartition(sims, -self.n_neighbors)[-self.n_neighbors:]
            top_neighbors = cand_users[top_part]
            top_weights = sims[top_part]
        else:
            top_neighbors = cand_users
            top_weights = sims

        nbr_mat = self.train_matrix[top_neighbors]
        agg_scores = np.array(nbr_mat.T.dot(top_weights)).ravel()

        if filter_already_liked:
            agg_scores[list(interacted_items)] = -1e9

        if np.all(agg_scores <= 0):
            recs = []
            for iid in self.fallback_popular_items:
                if iid not in interacted_items:
                    recs.append((int(iid), 0.0))
                    if len(recs) >= top_k:
                        break
            return recs

        top_k_indices = np.argpartition(agg_scores, -top_k)[-top_k:]
        sorted_top = top_k_indices[np.argsort(-agg_scores[top_k_indices])]

        recommendations = []
        for iid in sorted_top:
            sc = float(agg_scores[iid])
            if sc > -1e8:
                recommendations.append((int(iid), max(0.0, sc)))

        if len(recommendations) < top_k:
            added = {r[0] for r in recommendations} | interacted_items
            for f_item in self.fallback_popular_items:
                f_item = int(f_item)
                if f_item not in added:
                    recommendations.append((f_item, 0.0))
                    if len(recommendations) >= top_k:
                        break

        return recommendations

