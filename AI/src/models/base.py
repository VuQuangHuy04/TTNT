from abc import ABC, abstractmethod
import pickle
from pathlib import Path
import numpy as np
from scipy import sparse

REPEAT_PURCHASE_CATEGORIES = {
    "Mỹ phẩm & Chăm sóc Sắc đẹp",
    "Bách hóa & Đời sống",
    "Mẹ, Bé & Đồ chơi",
    "Sách & Văn phòng phẩm",
    "Thời trang Nam",
    "Thời trang Nữ",
    "Giày dép & Túi xách",
}
REPEAT_PURCHASE_PENALTY = 0.65
DURABLE_PURCHASE_PENALTY = 0.10
CART_BOOST_FACTOR = 1.15

def build_item_repeat_penalties(item2idx: dict, catalog_dict: dict | None = None) -> dict[int, float]:
    penalties = {}
    catalog = catalog_dict or {}
    for raw_id, i_idx in item2idx.items():
        prod = catalog.get(int(raw_id), {})
        cat_name = str(prod.get("category_name") or "")
        penalties[int(i_idx)] = (
            REPEAT_PURCHASE_PENALTY
            if cat_name in REPEAT_PURCHASE_CATEGORIES
            else DURABLE_PURCHASE_PENALTY
        )
    return penalties

class BaseRecommender(ABC):
    def __init__(self, name: str = "BaseRecommender"):
        self.name = name
        self.is_fitted = False
        self.num_users = 0
        self.num_items = 0
        self.train_matrix = None

    @abstractmethod
    def fit(self, train_matrix: sparse.csr_matrix, **kwargs):
        pass

    def _get_interacted_items(self, user_idx: int) -> set:
        if self.train_matrix is None or user_idx >= self.train_matrix.shape[0]:
            return set()
        start = self.train_matrix.indptr[user_idx]
        end = self.train_matrix.indptr[user_idx + 1]
        return set(self.train_matrix.indices[start:end])

    @abstractmethod
    def recommend(
        self,
        user_idx: int,
        top_k: int = 10,
        filter_already_liked: bool = True,
    ) -> list[tuple[int, float]]:
        pass

    def recommend_batch(
        self,
        user_indices: list[int] | np.ndarray,
        top_k: int = 10,
        filter_already_liked: bool = True,
    ) -> dict[int, list[tuple[int, float]]]:
        results = {}
        for uid in user_indices:
            results[int(uid)] = self.recommend(
                int(uid), top_k=top_k, filter_already_liked=filter_already_liked
            )
        return results

    def recommend_with_behavior(
        self,
        user_idx: int,
        top_k: int = 10,
        cart_items: set[int] | None = None,
        purchased_items: set[int] | None = None,
        item_repeat_penalties: dict[int, float] | None = None,
        cart_boost: float = 1.15,
        default_purchase_penalty: float = 0.15,
    ) -> list[tuple[int, float]]:
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit().")

        purchased = purchased_items or set()
        cart = (cart_items or set()) - purchased
        penalties = item_repeat_penalties or {}

        candidate_k = min(
            self.num_items,
            max(top_k * 8, top_k + len(purchased) + len(cart) + 40),
        )
        candidates = self.recommend(
            user_idx,
            top_k=candidate_k,
            filter_already_liked=False,
        )

        reranked = []
        for item_idx, base_score in candidates:
            score = float(base_score)
            if item_idx in purchased:
                penalty = float(penalties.get(item_idx, default_purchase_penalty))
                score *= penalty
            elif item_idx in cart:
                score *= float(cart_boost)
            reranked.append((int(item_idx), score))

        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked[:top_k]

    def recommend_batch_with_behavior(
        self,
        user_indices: list[int] | np.ndarray,
        top_k: int = 10,
        user_cart_items: dict[int, set[int]] | None = None,
        user_purchased_items: dict[int, set[int]] | None = None,
        item_repeat_penalties: dict[int, float] | None = None,
        cart_boost: float = CART_BOOST_FACTOR,
        default_purchase_penalty: float = DURABLE_PURCHASE_PENALTY,
    ) -> dict[int, list[tuple[int, float]]]:
        if not self.is_fitted:
            raise RuntimeError("Mô hình chưa được fit().")

        cart_map = user_cart_items or {}
        purch_map = user_purchased_items or {}
        penalties = item_repeat_penalties or {}

        max_extra = 0
        for uid in user_indices:
            u = int(uid)
            c_len = len(purch_map.get(u, ())) + len(cart_map.get(u, ()))
            if c_len > max_extra:
                max_extra = c_len

        candidate_k = min(self.num_items, max(top_k * 8, top_k + max_extra + 40))
        batch_candidates = self.recommend_batch(
            user_indices,
            top_k=candidate_k,
            filter_already_liked=False,
        )

        results = {}
        for uid in user_indices:
            u = int(uid)
            purchased = purch_map.get(u, set())
            cart = cart_map.get(u, set()) - purchased
            reranked = []
            for item_idx, base_score in batch_candidates.get(u, []):
                score = float(base_score)
                if item_idx in purchased:
                    score *= float(penalties.get(item_idx, default_purchase_penalty))
                elif item_idx in cart:
                    score *= float(cart_boost)
                reranked.append((int(item_idx), score))
            reranked.sort(key=lambda x: x[1], reverse=True)
            results[u] = reranked[:top_k]

        return results

    def save(self, filepath: str | Path):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, filepath: str | Path):
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file mô hình: {path}")
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model

