from pathlib import Path
import time
import numpy as np
import torch
from scipy import sparse

from .base import BaseRecommender

class BPRMFRecommender(BaseRecommender):
    def __init__(
        self,
        factors: int = 32,
        lr: float = 0.05,
        weight_decay: float = 0.005,
        epochs: int = 5,
        batch_size: int = 8192,
        random_state: int = 42,
    ):
        super().__init__(name="BPR-MF")
        self.factors = int(factors)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.random_state = int(random_state)

        self.user_factors = None
        self.item_factors = None

    def fit(self, train_matrix: sparse.csr_matrix, verbose: bool = True, **kwargs):
        self.train_matrix = train_matrix
        self.num_users, self.num_items = train_matrix.shape

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        user_emb = (torch.randn(self.num_users, self.factors) * 0.05).float()
        item_emb = (torch.randn(self.num_items, self.factors) * 0.05).float()

        u_indices, i_indices = train_matrix.nonzero()
        u_indices = torch.tensor(u_indices, dtype=torch.long)
        i_indices = torch.tensor(i_indices, dtype=torch.long)
        num_samples = len(u_indices)

        if verbose:
            print(f"[{self.name}] Huấn luyện {self.epochs} epochs ({num_samples:,} cặp dương, batch_size={self.batch_size})...")

        lr = self.lr
        reg = self.weight_decay

        for epoch in range(self.epochs):
            start_epoch = time.time()
            total_loss = 0.0
            num_batches = 0

            perm = torch.randperm(num_samples)

            for b_start in range(0, num_samples, self.batch_size):
                b_end = min(b_start + self.batch_size, num_samples)
                chunk = perm[b_start:b_end]

                bu = u_indices[chunk]
                bp = i_indices[chunk]
                bn = torch.randint(0, self.num_items, (len(bu),), dtype=torch.long)

                xu = user_emb[bu]
                yi = item_emb[bp]
                yj = item_emb[bn]

                diff = yi - yj
                x_uij = (xu * diff).sum(dim=-1)
                sigmoid_neg = torch.sigmoid(-x_uij)

                batch_loss = -torch.log(torch.sigmoid(x_uij) + 1e-8).mean().item()
                total_loss += batch_loss
                num_batches += 1

                coeff = sigmoid_neg.unsqueeze(-1)

                user_emb[bu] += lr * (coeff * diff - reg * xu)
                item_emb[bp] += lr * (coeff * xu - reg * yi)
                item_emb[bn] += lr * (-coeff * xu - reg * yj)

            avg_loss = total_loss / max(1, num_batches)
            elapsed = time.time() - start_epoch
            if verbose:
                print(f"[{self.name}] Epoch {epoch + 1}/{self.epochs} - BPR Loss: {avg_loss:.4f} ({elapsed:.2f}s)")

        self.user_factors = user_emb.numpy()
        self.item_factors = item_emb.numpy()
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
