from pathlib import Path
import time
import numpy as np
import torch
from scipy import sparse

from .base import BaseRecommender

class ImplicitALSRecommender(BaseRecommender):
    def __init__(
        self,
        factors: int = 32,
        regularization: float = 0.05,
        alpha: float = 20.0,
        iterations: int = 5,
        random_state: int = 42,
    ):
        super().__init__(name="ImplicitALS")
        self.factors = int(factors)
        self.regularization = float(regularization)
        self.alpha = float(alpha)
        self.iterations = int(iterations)
        self.random_state = int(random_state)

        self.user_factors = None
        self.item_factors = None

    def fit(self, train_matrix: sparse.csr_matrix, verbose: bool = True, **kwargs):
        self.train_matrix = train_matrix
        self.num_users, self.num_items = train_matrix.shape

        rng = np.random.RandomState(self.random_state)
        self.user_factors = (rng.randn(self.num_users, self.factors) * 0.05).astype(np.float32)
        self.item_factors = (rng.randn(self.num_items, self.factors) * 0.05).astype(np.float32)

        conf_diff_csr = train_matrix.copy()
        conf_diff_csr.data = (conf_diff_csr.data * self.alpha).astype(np.float32)
        conf_diff_csc = conf_diff_csr.tocsc()

        lambda_eye = self.regularization * np.eye(self.factors, dtype=np.float32)

        if verbose:
            print(f"[{self.name}] Bắt đầu huấn luyện {self.iterations} vòng lặp (factors={self.factors}, lambda={self.regularization}, alpha={self.alpha})...")

        for it in range(self.iterations):
            start_iter = time.time()

            Y = self.item_factors
            YtY = Y.T @ Y + lambda_eye
            YtY_inv = np.linalg.inv(YtY).astype(np.float32)

            user_nnz = np.diff(conf_diff_csr.indptr)
            single_users = np.where(user_nnz == 1)[0]
            multi_users = np.where(user_nnz > 1)[0]

            if len(single_users) > 0:
                s_ptrs = conf_diff_csr.indptr[single_users]
                s_items = conf_diff_csr.indices[s_ptrs]
                s_diffs = conf_diff_csr.data[s_ptrs]
                s_confs = s_diffs + 1.0

                Y_s = Y[s_items]
                V_s = Y_s @ YtY_inv
                denom_s = 1.0 + s_diffs * np.sum(V_s * Y_s, axis=1)
                self.user_factors[single_users] = (s_confs[:, None] * V_s) / denom_s[:, None]

            for u in multi_users:
                start_p = conf_diff_csr.indptr[u]
                end_p = conf_diff_csr.indptr[u + 1]
                u_items = conf_diff_csr.indices[start_p:end_p]
                u_diffs = conf_diff_csr.data[start_p:end_p]
                u_confs = u_diffs + 1.0

                Y_u = Y[u_items]
                A = YtY + (Y_u.T * u_diffs) @ Y_u
                b = (Y_u.T * u_confs).sum(axis=1)
                self.user_factors[u] = np.linalg.solve(A, b)

            X = self.user_factors
            XtX = X.T @ X + lambda_eye
            XtX_inv = np.linalg.inv(XtX).astype(np.float32)

            item_nnz = np.diff(conf_diff_csc.indptr)
            single_items = np.where(item_nnz == 1)[0]
            multi_items = np.where(item_nnz > 1)[0]

            if len(single_items) > 0:
                s_ptrs = conf_diff_csc.indptr[single_items]
                s_users = conf_diff_csc.indices[s_ptrs]
                s_diffs = conf_diff_csc.data[s_ptrs]
                s_confs = s_diffs + 1.0

                X_s = X[s_users]
                V_s = X_s @ XtX_inv
                denom_s = 1.0 + s_diffs * np.sum(V_s * X_s, axis=1)
                self.item_factors[single_items] = (s_confs[:, None] * V_s) / denom_s[:, None]

            for i in multi_items:
                start_p = conf_diff_csc.indptr[i]
                end_p = conf_diff_csc.indptr[i + 1]
                i_users = conf_diff_csc.indices[start_p:end_p]
                i_diffs = conf_diff_csc.data[start_p:end_p]
                i_confs = i_diffs + 1.0

                X_i = X[i_users]
                A = XtX + (X_i.T * i_diffs) @ X_i
                b = (X_i.T * i_confs).sum(axis=1)
                self.item_factors[i] = np.linalg.solve(A, b)

            elapsed = time.time() - start_iter
            if verbose:
                print(f"[{self.name}] Vòng lặp {it + 1}/{self.iterations} hoàn thành trong {elapsed:.2f}s")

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
        batch_size: int = 512,
    ) -> dict[int, list[tuple[int, float]]]:
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit().")

        user_indices = np.array(user_indices, dtype=np.int32)
        total = len(user_indices)
        results = {}

        item_tensor = torch.from_numpy(self.item_factors)

        for start_idx in range(0, total, batch_size):
            end_idx = min(start_idx + batch_size, total)
            batch_uids = user_indices[start_idx:end_idx]

            batch_user_vecs = torch.from_numpy(self.user_factors[batch_uids])
            scores = torch.matmul(batch_user_vecs, item_tensor.T)

            if filter_already_liked:
                scores_np = scores.numpy()
                for row_i, uid in enumerate(batch_uids):
                    interacted = self._get_interacted_items(int(uid))
                    if interacted:
                        scores_np[row_i, list(interacted)] = -1e9
                scores = torch.from_numpy(scores_np)

            topk_vals, topk_indices = torch.topk(scores, k=top_k, dim=1)
            topk_vals = topk_vals.numpy()
            topk_indices = topk_indices.numpy()

            for row_i, uid in enumerate(batch_uids):
                uid = int(uid)
                u_res = []
                for k in range(top_k):
                    iid = int(topk_indices[row_i, k])
                    sc = float(topk_vals[row_i, k])
                    if sc > -1e8:
                        u_res.append((iid, sc))
                results[uid] = u_res

        return results

