from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
from scipy import sparse

from .base import BaseRecommender

class _NeuMFNet(nn.Module):
    def __init__(self, num_users: int, num_items: int, latent_dim_gmf: int = 16, latent_dim_mlp: int = 16):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.dim_gmf = latent_dim_gmf
        self.dim_mlp = latent_dim_mlp

        self.user_embed_gmf = nn.Embedding(num_users, latent_dim_gmf, sparse=True)
        self.item_embed_gmf = nn.Embedding(num_items, latent_dim_gmf, sparse=True)
        self.user_embed_mlp = nn.Embedding(num_users, latent_dim_mlp, sparse=True)
        self.item_embed_mlp = nn.Embedding(num_items, latent_dim_mlp, sparse=True)

        self.mlp = nn.Sequential(
            nn.Linear(latent_dim_mlp * 2, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
        )

        self.predict_layer = nn.Linear(latent_dim_gmf + 16, 1)

        nn.init.normal_(self.user_embed_gmf.weight, std=0.05)
        nn.init.normal_(self.item_embed_gmf.weight, std=0.05)
        nn.init.normal_(self.user_embed_mlp.weight, std=0.05)
        nn.init.normal_(self.item_embed_mlp.weight, std=0.05)
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.predict_layer.weight)
        nn.init.zeros_(self.predict_layer.bias)

    def forward(self, u_idx, i_idx):
        u_gmf = self.user_embed_gmf(u_idx)
        i_gmf = self.item_embed_gmf(i_idx)
        phi_gmf = u_gmf * i_gmf

        u_mlp = self.user_embed_mlp(u_idx)
        i_mlp = self.item_embed_mlp(i_idx)
        phi_mlp = torch.cat([u_mlp, i_mlp], dim=-1)
        phi_mlp = self.mlp(phi_mlp)

        fusion = torch.cat([phi_gmf, phi_mlp], dim=-1)
        logits = self.predict_layer(fusion).squeeze(-1)
        return torch.sigmoid(logits)

class NeuralCFRecommender(BaseRecommender):
    def __init__(
        self,
        latent_dim_gmf: int = 16,
        latent_dim_mlp: int = 16,
        lr: float = 0.01,
        epochs: int = 3,
        batch_size: int = 8192,
        random_state: int = 42,
    ):
        super().__init__(name="NeuralCF")
        self.latent_dim_gmf = int(latent_dim_gmf)
        self.latent_dim_mlp = int(latent_dim_mlp)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.random_state = int(random_state)

        self.net = None
        self.fallback_popular_items = None

    def fit(self, train_matrix: sparse.csr_matrix, verbose: bool = True, **kwargs):
        self.train_matrix = train_matrix
        self.num_users, self.num_items = train_matrix.shape

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        u_pos, i_pos = train_matrix.nonzero()
        u_pos = torch.tensor(u_pos, dtype=torch.long)
        i_pos = torch.tensor(i_pos, dtype=torch.long)
        num_pos = len(u_pos)

        csc = train_matrix.tocsc()
        pop_scores = np.array(csc.sum(axis=0)).ravel()
        self.fallback_popular_items = np.argsort(-pop_scores)[:100].astype(np.int32)

        self.net = _NeuMFNet(
            self.num_users, self.num_items, self.latent_dim_gmf, self.latent_dim_mlp
        )

        embedding_params = [
            self.net.user_embed_gmf.weight,
            self.net.item_embed_gmf.weight,
            self.net.user_embed_mlp.weight,
            self.net.item_embed_mlp.weight,
        ]
        dense_params = list(self.net.mlp.parameters()) + list(self.net.predict_layer.parameters())

        optimizer_sparse = torch.optim.SparseAdam(embedding_params, lr=self.lr)
        optimizer_dense = torch.optim.Adam(dense_params, lr=self.lr)
        criterion = nn.BCELoss()

        if verbose:
            print(f"[{self.name}] Huấn luyện {self.epochs} epochs ({num_pos:,} mẫu dương, batch_size={self.batch_size})...")

        self.net.train()
        for epoch in range(self.epochs):
            start_epoch = time.time()
            total_loss = 0.0
            num_batches = 0

            perm = torch.randperm(num_pos)

            for b_start in range(0, num_pos, self.batch_size):
                b_end = min(b_start + self.batch_size, num_pos)
                chunk = perm[b_start:b_end]

                b_u_pos = u_pos[chunk]
                b_i_pos = i_pos[chunk]
                b_i_neg = torch.randint(0, self.num_items, (len(b_u_pos),), dtype=torch.long)

                batch_u = torch.cat([b_u_pos, b_u_pos], dim=0)
                batch_i = torch.cat([b_i_pos, b_i_neg], dim=0)
                batch_y = torch.cat(
                    [torch.ones(len(b_u_pos)), torch.zeros(len(b_u_pos))], dim=0
                )

                optimizer_sparse.zero_grad()
                optimizer_dense.zero_grad()

                preds = self.net(batch_u, batch_i)
                loss = criterion(preds, batch_y)
                loss.backward()

                optimizer_sparse.step()
                optimizer_dense.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / max(1, num_batches)
            elapsed = time.time() - start_epoch
            if verbose:
                print(f"[{self.name}] Epoch {epoch + 1}/{self.epochs} - BCE Loss: {avg_loss:.4f} ({elapsed:.2f}s)")

        self.net.eval()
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
        batch_size: int = 128,
    ) -> dict[int, list[tuple[int, float]]]:
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit().")

        self.net.eval()
        user_indices = np.array(user_indices, dtype=np.int32)
        total = len(user_indices)
        results = {}

        with torch.no_grad():
            i_gmf_all = self.net.item_embed_gmf.weight
            w_gmf = self.net.predict_layer.weight[0, :self.latent_dim_gmf]

            for start_idx in range(0, total, batch_size):
                end_idx = min(start_idx + batch_size, total)
                batch_uids = user_indices[start_idx:end_idx]

                b_u_tensor = torch.tensor(batch_uids, dtype=torch.long)
                u_gmf = self.net.user_embed_gmf(b_u_tensor)

                gmf_logits = torch.matmul(u_gmf * w_gmf, i_gmf_all.T)
                scores = torch.sigmoid(gmf_logits + self.net.predict_layer.bias[0])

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
