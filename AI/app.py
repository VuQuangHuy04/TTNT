import argparse
from datetime import datetime, timezone
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
from pathlib import Path
import pickle
import sys
import threading
import urllib.parse
import webbrowser
import numpy as np
import pandas as pd
from scipy import sparse

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent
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
from src.models.base import (
    CART_BOOST_FACTOR,
    DURABLE_PURCHASE_PENALTY,
    build_item_repeat_penalties,
)

DATA_DIR = ROOT_DIR / "data" / "processed"
CRAWLED_DIR = ROOT_DIR / "data" / "crawled"
IMAGES_DIR = CRAWLED_DIR / "images"

EVENT_WEIGHTS = {
    "view": 1.0,
    "like": 2.0,
    "addtocart": 3.0,
    "transaction": 5.0,
}

EVENT_COUNT_COLS = {
    "view": "view_count",
    "like": "like_count",
    "addtocart": "addtocart_count",
    "transaction": "transaction_count",
}

class RecSysAppService:

    def __init__(self, use_full_dataset: bool = False):
        self.use_full_dataset = use_full_dataset
        self.is_demo_mode = False
        self.is_ready = False
        self._lock = threading.RLock()

        self.mappings = None
        self.user2idx = {}
        self.idx2user = {}
        self.item2idx = {}
        self.idx2item = {}
        self.sample_users = {"purchasers": [], "warm_users": []}

        self.metadata_df = None
        self.catalog_df = None
        self.catalog_dict = {}
        self.user_item_records = {}
        self.user_purchased_items = {}
        self.user_cart_items = {}
        self.item_repeat_penalties = {}
        self.ground_truth = {}
        self.train_matrix = None
        self.feat_matrix = None
        self.models = {}
        self.benchmark_data = []
        self.interaction_logs = []

    def initialize(self):
        with self._lock:
            print("\n[AppService] Đang nạp tài nguyên hệ thống...")
            demo_matrix_file = DATA_DIR / "demo_matrix.npz"
            demo_map_file = DATA_DIR / "demo_mappings.pkl"

            if not self.use_full_dataset and demo_matrix_file.exists() and demo_map_file.exists():
                self.is_demo_mode = True
                map_path = demo_map_file
                mat_path = demo_matrix_file
                feat_path = DATA_DIR / "demo_features.npz"
                gt_path = DATA_DIR / "demo_ground_truth.pkl"
                inter_path = DATA_DIR / "demo_interactions.csv"
                print("[AppService] Chế độ Demo cục bộ (500-1000 sản phẩm đã cào về máy).")
            else:
                self.is_demo_mode = False
                map_path = DATA_DIR / "id_mappings.pkl"
                mat_path = DATA_DIR / "train_user_item_matrix.npz"
                feat_path = DATA_DIR / "item_features_matrix.npz"
                gt_path = DATA_DIR / "test_ground_truth.pkl"
                inter_path = DATA_DIR / "train_interactions.csv"
                print("[AppService] Chế độ Full RetailRocket Dataset.")

            with open(map_path, "rb") as f:
                self.mappings = pickle.load(f)
            self.user2idx = {int(k): int(v) for k, v in self.mappings["user2idx"].items()}
            self.idx2user = {int(k): int(v) for k, v in self.mappings["idx2user"].items()}
            self.item2idx = {int(k): int(v) for k, v in self.mappings["item2idx"].items()}
            self.idx2item = {int(k): int(v) for k, v in self.mappings["idx2item"].items()}
            if "sample_users" in self.mappings:
                self.sample_users = self.mappings["sample_users"]

            meta_file = DATA_DIR / "item_metadata.csv"
            if meta_file.exists():
                self.metadata_df = pd.read_csv(meta_file).set_index("itemid")

            self._load_catalog()
            self._build_item_repeat_penalties()
            self._load_user_item_interactions(inter_path)

            if gt_path.exists():
                with open(gt_path, "rb") as f:
                    self.ground_truth = pickle.load(f)

            self.train_matrix = sparse.load_npz(mat_path).tocsr()
            if feat_path.exists():
                self.feat_matrix = sparse.load_npz(feat_path).tocsr()

            self._load_interaction_logs()

            self.models = {}
            self.models["Popularity"] = PopularityRecommender().fit(self.train_matrix)

            res_paths = [ROOT_DIR / "results" / "benchmark_results.json"]
            for rp in res_paths:
                if rp.exists():
                    try:
                        with open(rp, "r", encoding="utf-8") as f:
                            self.benchmark_data = json.load(f)
                        break
                    except Exception:
                        pass

            self.is_ready = True
            print(
                f"[AppService] Sẵn sàng! ({len(self.catalog_dict):,} sản phẩm | "
                f"{len(self.user2idx):,} users | {self.train_matrix.nnz:,} tương tác)\n"
            )

    def _load_catalog(self):
        cat_csv = DATA_DIR / "products_catalog.csv"
        cat_pkl = DATA_DIR / "products_catalog.pkl"

        if cat_csv.exists():
            df = pd.read_csv(cat_csv)
            for col in ("view_count", "like_count", "addtocart_count", "transaction_count"):
                if col not in df.columns:
                    df[col] = 0
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
            if "interaction_score" not in df.columns:
                df["interaction_score"] = 0.0
            df["interaction_score"] = pd.to_numeric(df["interaction_score"], errors="coerce").fillna(0.0).astype(float)
            if "local_image" not in df.columns:
                df["local_image"] = ""
            df["local_image"] = df["local_image"].fillna("").astype(str)
            self.catalog_df = df
            self.catalog_dict = df.set_index("itemid").to_dict(orient="index")
            print(f"[AppService] Đã nạp {len(self.catalog_dict):,} sản phẩm từ {cat_csv.name}.")
        elif cat_pkl.exists():
            with open(cat_pkl, "rb") as f:
                cat_data = pickle.load(f)
            self.catalog_df = cat_data.get("df")
            self.catalog_dict = cat_data.get("dict", {})
            print(f"[AppService] Đã nạp {len(self.catalog_dict):,} sản phẩm từ {cat_pkl.name}.")

    def _build_item_repeat_penalties(self):
        self.item_repeat_penalties = build_item_repeat_penalties(self.item2idx, self.catalog_dict)

    def _load_user_item_interactions(self, inter_path: Path):
        self.user_purchased_items = {}
        self.user_cart_items = {}
        if not inter_path.exists():
            return

        if not self.is_demo_mode:
            for chunk in pd.read_csv(
                inter_path,
                usecols=["user_idx", "item_idx", "addtocart_count", "transaction_count"],
                chunksize=500_000,
            ):
                sub = chunk[(chunk["transaction_count"] > 0) | (chunk["addtocart_count"] > 0)]
                for row in sub.itertuples(index=False):
                    u_idx = int(row.user_idx)
                    i_idx = int(row.item_idx)
                    if int(row.transaction_count) > 0:
                        self.user_purchased_items.setdefault(u_idx, set()).add(i_idx)
                    elif int(row.addtocart_count) > 0:
                        self.user_cart_items.setdefault(u_idx, set()).add(i_idx)
            return

        df = pd.read_csv(inter_path)
        if "like_count" not in df.columns:
            df["like_count"] = 0
        self.user_item_records = {}
        for row in df.itertuples(index=False):
            u_idx = int(row.user_idx)
            i_idx = int(row.item_idx)
            tx_cnt = int(row.transaction_count)
            cart_cnt = int(row.addtocart_count)
            key = (int(row.visitorid), int(row.itemid))
            self.user_item_records[key] = {
                "visitorid": int(row.visitorid),
                "itemid": int(row.itemid),
                "user_idx": u_idx,
                "item_idx": i_idx,
                "view_count": int(row.view_count),
                "like_count": int(row.like_count),
                "addtocart_count": cart_cnt,
                "transaction_count": tx_cnt,
                "interaction_score": float(row.interaction_score),
                "log_interaction_score": float(row.log_interaction_score),
            }
            if tx_cnt > 0:
                self.user_purchased_items.setdefault(u_idx, set()).add(i_idx)
            elif cart_cnt > 0:
                self.user_cart_items.setdefault(u_idx, set()).add(i_idx)

    def _load_interaction_logs(self):
        log_path = DATA_DIR / "user_interaction_logs.csv"
        if log_path.exists():
            try:
                log_df = pd.read_csv(log_path)
                self.interaction_logs = log_df.tail(50).iloc[::-1].to_dict(orient="records")
            except Exception:
                self.interaction_logs = []

    def get_model(self, model_name: str):
        valid_names = [
            "Popularity", "ItemKNN", "UserKNN",
            "ContentBased", "ImplicitALS", "BPR-MF", "NeuralCF",
        ]
        if model_name not in valid_names:
            return None

        with self._lock:
            if model_name not in self.models:
                print(f"[AppService] Đang huấn luyện / nạp mô hình: [{model_name}]...")
                if model_name == "Popularity":
                    self.models[model_name] = PopularityRecommender().fit(self.train_matrix)
                elif model_name == "ItemKNN":
                    self.models[model_name] = ItemKNNRecommender(shrinkage=10.0).fit(self.train_matrix)
                elif model_name == "UserKNN":
                    self.models[model_name] = UserKNNRecommender(n_neighbors=50).fit(self.train_matrix)
                elif model_name == "ContentBased":
                    self.models[model_name] = ContentBasedRecommender().fit(
                        self.train_matrix, feature_matrix=self.feat_matrix
                    )
                elif model_name == "ImplicitALS":
                    self.models[model_name] = ImplicitALSRecommender(
                        factors=32, iterations=2, alpha=20.0
                    ).fit(self.train_matrix, verbose=False)
                elif model_name == "BPR-MF":
                    self.models[model_name] = BPRMFRecommender(
                        factors=32, epochs=2, batch_size=4096
                    ).fit(self.train_matrix, verbose=False)
                elif model_name == "NeuralCF":
                    self.models[model_name] = NeuralCFRecommender(
                        latent_dim_gmf=16, latent_dim_mlp=16, epochs=2, batch_size=4096
                    ).fit(self.train_matrix, verbose=False)

            return self.models.get(model_name)

    def get_sample_users(self):
        if self.sample_users.get("purchasers") or self.sample_users.get("warm_users"):
            return self.sample_users

        warm_purchase_uids = []
        for u_idx, data in self.ground_truth.items():
            if len(data.get("purchases", set())) > 0 and u_idx in self.idx2user:
                warm_purchase_uids.append(self.idx2user[u_idx])
                if len(warm_purchase_uids) >= 6:
                    break

        random_warm_uids = []
        for u_idx in list(self.ground_truth.keys())[:6]:
            if u_idx in self.idx2user:
                random_warm_uids.append(self.idx2user[u_idx])

        return {"purchasers": warm_purchase_uids, "warm_users": random_warm_uids}

    def _get_item_metadata(self, raw_id: int):
        raw_id = int(raw_id)
        meta = {
            "category_id": "N/A",
            "parent_category_id": "N/A",
            "root_category_id": "N/A",
            "available": True,
            "name": f"Sản phẩm #{raw_id}",
            "short_name": f"Sản phẩm #{raw_id}",
            "image_url": "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='300' height='200'><rect width='100%25' height='100%25' fill='%23f1f5f9'/><text x='50%25' y='50%25' dominant-baseline='middle' text-anchor='middle' fill='%2364748b' font-family='sans-serif' font-size='16'>Ch%C6%B0a%20c%C3%A0o%20%E1%BA%A3nh</text></svg>",
            "fallback_image_url": "",
            "price": 250000,
            "original_price": 250000,
            "discount_rate": 0,
            "brand": "Chính hãng",
            "rating": 4.5,
            "review_count": 0,
            "category_name": "Bách hóa & Đời sống",
            "source": "local",
            "view_count": 0,
            "like_count": 0,
            "addtocart_count": 0,
            "transaction_count": 0,
            "interaction_score": 0.0,
        }

        if self.metadata_df is not None and raw_id in self.metadata_df.index:
            row = self.metadata_df.loc[raw_id]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            meta["category_id"] = int(row["categoryid"]) if pd.notna(row.get("categoryid")) else "N/A"
            meta["parent_category_id"] = int(row["parent_categoryid"]) if pd.notna(row.get("parent_categoryid")) else "N/A"
            meta["root_category_id"] = int(row["root_categoryid"]) if pd.notna(row.get("root_categoryid")) else "N/A"
            meta["available"] = bool(row.get("available", 1))

        prod = self.catalog_dict.get(raw_id)
        if prod:
            local_img = str(prod.get("local_image") or "").strip()
            remote_img = str(prod.get("image_url") or "").strip()
            meta["image_url"] = f"/{local_img}" if local_img else remote_img
            meta["fallback_image_url"] = remote_img
            meta["name"] = str(prod.get("name", meta["name"]))
            meta["short_name"] = str(prod.get("short_name", meta["short_name"]))
            meta["price"] = int(prod.get("price", meta["price"]))
            meta["original_price"] = int(prod.get("original_price", meta["price"]))
            meta["discount_rate"] = int(prod.get("discount_rate", 0))
            meta["brand"] = str(prod.get("brand", meta["brand"]))
            meta["rating"] = float(prod.get("rating", meta["rating"]))
            meta["review_count"] = int(prod.get("review_count", 0))
            meta["category_name"] = str(prod.get("category_name", meta["category_name"]))
            meta["source"] = str(prod.get("source", "crawled"))
            meta["view_count"] = int(prod.get("view_count", 0))
            meta["like_count"] = int(prod.get("like_count", 0))
            meta["addtocart_count"] = int(prod.get("addtocart_count", 0))
            meta["transaction_count"] = int(prod.get("transaction_count", 0))
            meta["interaction_score"] = round(float(prod.get("interaction_score", 0.0)), 2)

        return meta

    def get_user_history(self, visitor_id: int):
        with self._lock:
            if visitor_id not in self.user2idx:
                return {
                    "found": False,
                    "visitor_id": visitor_id,
                    "message": "Người dùng mới (Cold-Start User) chưa có lịch sử. Hãy thử bấm Xem/Thích/Giỏ/Mua trên bất kỳ sản phẩm nào để hệ thống ghi nhận dữ liệu ngay!",
                }

            u_idx = self.user2idx[visitor_id]
            start = self.train_matrix.indptr[u_idx]
            end = self.train_matrix.indptr[u_idx + 1]

            train_item_indices = self.train_matrix.indices[start:end]
            train_scores = self.train_matrix.data[start:end]

            recent_order = {}
            for log in self.interaction_logs:
                if int(log.get("visitorid", -1)) == visitor_id:
                    lid = int(log["itemid"])
                    if lid not in recent_order:
                        recent_order[lid] = len(recent_order)

            train_items = []
            for i_idx, sc in zip(train_item_indices, train_scores):
                raw_id = self.idx2item[int(i_idx)]
                meta = self._get_item_metadata(raw_id)
                ui_rec = self.user_item_records.get((visitor_id, raw_id), {})
                is_recent = raw_id in recent_order
                train_items.append({
                    "item_id": raw_id,
                    "item_idx": int(i_idx),
                    "score": round(float(sc), 2),
                    "is_recent": is_recent,
                    "_recent_rank": recent_order.get(raw_id, 999999),
                    "user_view_count": int(ui_rec.get("view_count", 0)),
                    "user_like_count": int(ui_rec.get("like_count", 0)),
                    "user_addtocart_count": int(ui_rec.get("addtocart_count", 0)),
                    "user_transaction_count": int(ui_rec.get("transaction_count", 0)),
                    **meta,
                })

            train_items.sort(key=lambda x: (0 if x["is_recent"] else 1, x["_recent_rank"], -x["score"]))
            for it in train_items:
                it.pop("_recent_rank", None)

            test_data = self.ground_truth.get(u_idx, {"all": set(), "purchases": set()})
            test_items = []
            for i_idx in test_data["all"]:
                raw_id = self.idx2item[int(i_idx)]
                meta = self._get_item_metadata(raw_id)
                test_items.append({
                    "item_id": raw_id,
                    "item_idx": int(i_idx),
                    "is_purchase": i_idx in test_data["purchases"],
                    **meta,
                })

            return {
                "found": True,
                "visitor_id": visitor_id,
                "user_idx": u_idx,
                "train_items": train_items,
                "test_items": test_items,
            }

    def _generate_recommendations(self, model, u_idx: int, top_k: int):
        purchased = self.user_purchased_items.get(u_idx, set())
        cart = self.user_cart_items.get(u_idx, set())
        return model.recommend_with_behavior(
            u_idx,
            top_k=top_k,
            cart_items=cart,
            purchased_items=purchased,
            item_repeat_penalties=self.item_repeat_penalties,
            cart_boost=CART_BOOST_FACTOR,
            default_purchase_penalty=DURABLE_PURCHASE_PENALTY,
        )

    def _format_recommendations(self, visitor_id: int, u_idx: int, raw_recs, default_reason: str = None):
        test_data = (
            self.ground_truth.get(u_idx, {"all": set(), "purchases": set()})
            if u_idx != -1
            else {"all": set(), "purchases": set()}
        )
        purchased = self.user_purchased_items.get(u_idx, set()) if u_idx != -1 else set()
        cart = (self.user_cart_items.get(u_idx, set()) - purchased) if u_idx != -1 else set()

        viewed_items = set()
        if u_idx != -1 and self.train_matrix is not None and u_idx < self.train_matrix.shape[0]:
            start = self.train_matrix.indptr[u_idx]
            end = self.train_matrix.indptr[u_idx + 1]
            viewed_items = set(int(x) for x in self.train_matrix.indices[start:end])

        recommendations = []
        for rank, (i_idx, score) in enumerate(raw_recs, 1):
            i_idx = int(i_idx)
            raw_id = self.idx2item[i_idx]
            meta = self._get_item_metadata(raw_id)

            behavior_state = "new"
            behavior_note = ""
            if i_idx in purchased:
                penalty = self.item_repeat_penalties.get(i_idx, DURABLE_PURCHASE_PENALTY)
                if penalty >= 0.5:
                    behavior_state = "purchased_repeat"
                    behavior_note = f"Đã từng mua - Cho phép mua lại (x{penalty:.2f})"
                else:
                    behavior_state = "purchased_durable"
                    behavior_note = f"Đã mua gần đây - Giảm ưu tiên (x{penalty:.2f})"
            elif i_idx in cart:
                behavior_state = "in_cart"
                behavior_note = f"Đang trong giỏ hàng - Nhắc mua (x{CART_BOOST_FACTOR:.2f})"
            elif i_idx in viewed_items:
                behavior_state = "viewed"
                behavior_note = "Đã xem trước đây - Giữ cơ hội chốt mua"

            entry = {
                "rank": rank,
                "item_id": raw_id,
                "item_idx": i_idx,
                "predicted_score": round(float(score), 4),
                "behavior_state": behavior_state,
                "behavior_note": behavior_note,
                "is_hit_in_test": i_idx in test_data["all"],
                "is_purchase_in_test": i_idx in test_data["purchases"],
                **meta,
            }
            if default_reason is not None:
                entry["reason"] = default_reason
            recommendations.append(entry)
        return recommendations

    def recommend(self, visitor_id: int, model_name: str = "ItemKNN", top_k: int = 8):
        with self._lock:
            model = self.get_model(model_name)
            if model is None:
                return {"error": f"Mô hình {model_name} không hợp lệ."}

            if visitor_id not in self.user2idx:
                pop_model = self.get_model("Popularity")
                raw_recs = pop_model.recommend(0, top_k=top_k, filter_already_liked=False)
                is_cold = True
                u_idx = -1
            else:
                u_idx = self.user2idx[visitor_id]
                raw_recs = self._generate_recommendations(model, u_idx, top_k)
                is_cold = False

            recommendations = self._format_recommendations(visitor_id, u_idx, raw_recs)

            return {
                "visitor_id": visitor_id,
                "user_idx": u_idx,
                "model": model_name,
                "is_cold_start": is_cold,
                "top_k": top_k,
                "is_updated": False,
                "recommendations": recommendations,
            }

    def record_interaction(self, visitor_id: int, item_id: int, event_type: str):
        event_type = str(event_type).lower().strip()
        if event_type not in EVENT_WEIGHTS:
            raise ValueError(f"Sự kiện không hợp lệ: {event_type}")

        visitor_id = int(visitor_id)
        item_id = int(item_id)
        if item_id not in self.item2idx or item_id not in self.catalog_dict:
            raise ValueError(f"Không tìm thấy sản phẩm mã #{item_id} trong kho dữ liệu.")

        with self._lock:
            prod = self.catalog_dict[item_id]
            count_col = EVENT_COUNT_COLS[event_type]
            prev_stats = {
                "view_count": int(prod.get("view_count", 0)),
                "like_count": int(prod.get("like_count", 0)),
                "addtocart_count": int(prod.get("addtocart_count", 0)),
                "transaction_count": int(prod.get("transaction_count", 0)),
                "interaction_score": float(prod.get("interaction_score", 0.0)),
            }

            prod[count_col] = int(prod.get(count_col, 0)) + 1
            prod["interaction_score"] = round(
                prod["view_count"] * EVENT_WEIGHTS["view"]
                + prod["like_count"] * EVENT_WEIGHTS["like"]
                + prod["addtocart_count"] * EVENT_WEIGHTS["addtocart"]
                + prod["transaction_count"] * EVENT_WEIGHTS["transaction"],
                2,
            )

            if self.catalog_df is not None:
                mask = self.catalog_df["itemid"] == item_id
                if mask.any():
                    self.catalog_df.loc[mask, count_col] = prod[count_col]
                    self.catalog_df.loc[mask, "interaction_score"] = prod["interaction_score"]

            user_added = False
            if visitor_id not in self.user2idx:
                new_u_idx = len(self.user2idx)
                self.user2idx[visitor_id] = new_u_idx
                self.idx2user[new_u_idx] = visitor_id
                user_added = True

            u_idx = self.user2idx[visitor_id]
            i_idx = self.item2idx[item_id]

            if self.is_demo_mode:
                key = (visitor_id, item_id)
                rec = self.user_item_records.get(key)
                if rec is None:
                    rec = {
                        "visitorid": visitor_id,
                        "itemid": item_id,
                        "user_idx": u_idx,
                        "item_idx": i_idx,
                        "view_count": 0,
                        "like_count": 0,
                        "addtocart_count": 0,
                        "transaction_count": 0,
                        "interaction_score": 0.0,
                        "log_interaction_score": 0.0,
                    }
                    self.user_item_records[key] = rec

                rec[count_col] += 1
                rec["interaction_score"] = (
                    rec["view_count"] * EVENT_WEIGHTS["view"]
                    + rec["like_count"] * EVENT_WEIGHTS["like"]
                    + rec["addtocart_count"] * EVENT_WEIGHTS["addtocart"]
                    + rec["transaction_count"] * EVENT_WEIGHTS["transaction"]
                )
                rec["log_interaction_score"] = float(np.log1p(rec["interaction_score"]))

                all_recs = list(self.user_item_records.values())
                u_arr = np.fromiter((r["user_idx"] for r in all_recs), dtype=np.int32, count=len(all_recs))
                i_arr = np.fromiter((r["item_idx"] for r in all_recs), dtype=np.int32, count=len(all_recs))
                v_arr = np.fromiter((r["log_interaction_score"] for r in all_recs), dtype=np.float32, count=len(all_recs))
                self.train_matrix = sparse.csr_matrix(
                    (v_arr, (u_arr, i_arr)),
                    shape=(len(self.user2idx), len(self.item2idx)),
                    dtype=np.float32,
                )
            else:
                lil = self.train_matrix.tolil()
                if user_added:
                    lil.resize((len(self.user2idx), len(self.item2idx)))
                curr_log = float(lil[u_idx, i_idx])
                curr_raw = float(np.expm1(curr_log))
                lil[u_idx, i_idx] = float(np.log1p(curr_raw + EVENT_WEIGHTS[event_type]))
                self.train_matrix = lil.tocsr().astype(np.float32)

            if event_type == "transaction":
                self.user_purchased_items.setdefault(u_idx, set()).add(i_idx)
                if u_idx in self.user_cart_items:
                    self.user_cart_items[u_idx].discard(i_idx)
            elif event_type == "addtocart":
                if i_idx not in self.user_purchased_items.get(u_idx, set()):
                    self.user_cart_items.setdefault(u_idx, set()).add(i_idx)

            self.models = {}
            self.models["Popularity"] = PopularityRecommender().fit(self.train_matrix)

            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            log_entry = {
                "timestamp": now_str,
                "visitorid": visitor_id,
                "itemid": item_id,
                "product_name": prod.get("short_name", f"SP #{item_id}"),
                "event": event_type,
                "view_count": prod["view_count"],
                "like_count": prod["like_count"],
                "addtocart_count": prod["addtocart_count"],
                "transaction_count": prod["transaction_count"],
                "interaction_score": prod["interaction_score"],
            }
            self.interaction_logs.insert(0, log_entry)
            self.interaction_logs = self.interaction_logs[:50]

            self._persist_to_disk(log_entry, user_added=user_added)

            return {
                "ok": True,
                "visitor_id": visitor_id,
                "item_id": item_id,
                "event": event_type,
                "changed_column": count_col,
                "previous_stats": prev_stats,
                "item_stats": {
                    "view_count": prod["view_count"],
                    "like_count": prod["like_count"],
                    "addtocart_count": prod["addtocart_count"],
                    "transaction_count": prod["transaction_count"],
                    "interaction_score": prod["interaction_score"],
                },
                "log_entry": log_entry,
            }

    def _persist_to_disk(self, log_entry: dict, user_added: bool = False):
        if self.catalog_df is not None:
            self.catalog_df.to_csv(DATA_DIR / "products_catalog.csv", index=False, encoding="utf-8-sig")
            with open(DATA_DIR / "products_catalog.pkl", "wb") as f:
                pickle.dump({
                    "df": self.catalog_df,
                    "dict": self.catalog_dict,
                    "crawled_count": len(self.catalog_df),
                }, f, protocol=pickle.HIGHEST_PROTOCOL)

            crawled_csv = CRAWLED_DIR / "crawled_products.csv"
            crawled_json = CRAWLED_DIR / "crawled_products.json"
            if CRAWLED_DIR.exists():
                self.catalog_df.to_csv(crawled_csv, index=False, encoding="utf-8-sig")
                records_clean = self.catalog_df.where(pd.notna(self.catalog_df), None).to_dict(orient="records")
                with open(crawled_json, "w", encoding="utf-8") as f:
                    json.dump(records_clean, f, ensure_ascii=False, indent=2)

        if self.is_demo_mode:
            sparse.save_npz(DATA_DIR / "demo_matrix.npz", self.train_matrix)
            if self.user_item_records:
                inter_df = pd.DataFrame(list(self.user_item_records.values()))
                inter_df.to_csv(DATA_DIR / "demo_interactions.csv", index=False)
            if user_added:
                with open(DATA_DIR / "demo_mappings.pkl", "wb") as f:
                    pickle.dump({
                        "user2idx": self.user2idx,
                        "idx2user": self.idx2user,
                        "item2idx": self.item2idx,
                        "idx2item": self.idx2item,
                        "num_users": len(self.user2idx),
                        "num_items": len(self.item2idx),
                        "sample_users": self.sample_users,
                    }, f, protocol=pickle.HIGHEST_PROTOCOL)

        log_path = DATA_DIR / "user_interaction_logs.csv"
        write_header = not log_path.exists()
        pd.DataFrame([log_entry]).to_csv(
            log_path, mode="a", header=write_header, index=False, encoding="utf-8-sig"
        )

    def update_recommend(
        self,
        visitor_id: int,
        model_name: str = "ItemKNN",
        top_k: int = 8,
        new_events: list = None,
    ):
        with self._lock:
            visitor_id = int(visitor_id)
            item_event_map = {}
            for ev in (new_events or []):
                raw_id = int(ev.get("item_id"))
                ev_type = str(ev.get("event", "view")).lower()
                item_event_map[raw_id] = ev_type

            model = self.get_model(model_name)
            if model is None:
                return {"error": f"Mô hình {model_name} không hợp lệ."}

            if visitor_id not in self.user2idx:
                pop_model = self.get_model("Popularity")
                raw_recs = pop_model.recommend(0, top_k=top_k, filter_already_liked=False)
                is_cold = True
                u_idx = -1
            else:
                u_idx = self.user2idx[visitor_id]
                raw_recs = self._generate_recommendations(model, u_idx, top_k)
                is_cold = False

            reason = "Gợi ý được cập nhật theo hồ sơ tương tác mới nhất của bạn"
            for ev_id, ev_type in reversed(list(item_event_map.items())):
                ev_name = self.catalog_dict.get(ev_id, {}).get("short_name", f"Sản phẩm #{ev_id}")
                action_text = {
                    "addtocart": "bạn đã thêm vào giỏ",
                    "like": "bạn đã yêu thích",
                    "transaction": "bạn đã mua",
                    "view": "bạn vừa xem",
                }.get(ev_type, "bạn vừa tương tác")
                reason = f"Cập nhật theo hành vi {action_text} \"{ev_name}\""
                break

            recommendations = self._format_recommendations(
                visitor_id, u_idx, raw_recs, default_reason=reason
            )

            return {
                "visitor_id": visitor_id,
                "user_idx": u_idx,
                "model": model_name,
                "is_cold_start": is_cold,
                "top_k": top_k,
                "is_updated": True,
                "recommendations": recommendations,
            }

    def get_catalog(self, query="", category="", sort_by="like_count", limit=48, offset=0):
        with self._lock:
            if self.catalog_df is None or self.catalog_df.empty:
                return {"items": [], "total": 0, "summary": {}, "categories": [], "logs": []}

            df = self.catalog_df
            summary = {
                "total_products": int(len(df)),
                "total_views": int(df["view_count"].sum()),
                "total_likes": int(df["like_count"].sum()),
                "total_addtocarts": int(df["addtocart_count"].sum()),
                "total_transactions": int(df["transaction_count"].sum()),
                "total_score": round(float(df["interaction_score"].sum()), 1),
            }
            categories = sorted(df["category_name"].dropna().unique().tolist())

            filtered = df
            if category:
                filtered = filtered[filtered["category_name"] == category]
            if query:
                q_low = query.strip().lower()
                mask = (
                    filtered["name"].astype(str).str.lower().str.contains(q_low, regex=False)
                    | filtered["brand"].astype(str).str.lower().str.contains(q_low, regex=False)
                    | filtered["itemid"].astype(str).str.contains(q_low, regex=False)
                )
                filtered = filtered[mask]

            sort_map = {
                "like_count": ("like_count", False),
                "view_count": ("view_count", False),
                "addtocart_count": ("addtocart_count", False),
                "transaction_count": ("transaction_count", False),
                "interaction_score": ("interaction_score", False),
                "price_asc": ("price", True),
                "price_desc": ("price", False),
            }
            col, asc = sort_map.get(sort_by, ("like_count", False))
            filtered = filtered.sort_values(col, ascending=asc)

            total_filtered = int(len(filtered))
            page_df = filtered.iloc[offset : offset + limit]

            items = []
            for row in page_df.itertuples(index=False):
                raw_id = int(row.itemid)
                items.append({
                    "item_id": raw_id,
                    **self._get_item_metadata(raw_id),
                })

            return {
                "items": items,
                "total": total_filtered,
                "summary": summary,
                "categories": categories,
                "logs": self.interaction_logs[:20],
            }

HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RetailRocket E-Commerce Recommender System (AI / RecSys)</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #2563eb;
            --primary-hover: #1d4ed8;
            --bg: #f8fafc;
            --card-bg: #ffffff;
            --text-main: #0f172a;
            --text-muted: #64748b;
            --border: #e2e8f0;
            --success: #16a34a;
            --warning: #f59e0b;
            --danger: #dc2626;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', sans-serif; }
        body { background: var(--bg); color: var(--text-main); line-height: 1.5; padding: 24px; }
        .container { max-width: 1300px; margin: 0 auto; }
        header { background: linear-gradient(135deg, #1e293b, #0f172a); color: white; padding: 26px 32px; border-radius: 16px; margin-bottom: 20px; box-shadow: 0 10px 25px -5px rgba(0,0,0,0.1); }
        header h1 { font-size: 25px; font-weight: 700; margin-bottom: 6px; }
        header p { color: #94a3b8; font-size: 14px; }

        .toast {
            position: fixed; bottom: 24px; right: 24px; z-index: 9999;
            background: #0f172a; color: white; padding: 12px 18px; border-radius: 10px;
            box-shadow: 0 10px 25px rgba(0,0,0,0.22); font-size: 13.5px;
            display: none; max-width: 460px; border-left: 4px solid #22c55e;
        }

        .nav-tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; border-bottom: 2px solid var(--border); padding-bottom: 8px; }
        .tab-btn { background: none; border: none; padding: 10px 18px; font-size: 14.5px; font-weight: 600; color: var(--text-muted); cursor: pointer; border-radius: 8px; transition: all 0.2s; }
        .tab-btn.active { background: var(--primary); color: white; }

        .tab-content { display: none; }
        .tab-content.active { display: block; }

        .grid-layout { display: grid; grid-template-columns: 350px 1fr; gap: 24px; }
        @media (max-width: 900px) { .grid-layout { grid-template-columns: 1fr; } }

        .card { background: var(--card-bg); border-radius: 12px; border: 1px solid var(--border); padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); margin-bottom: 20px; }
        .card h2 { font-size: 17px; font-weight: 700; margin-bottom: 14px; display: flex; align-items: center; justify-content: space-between; gap: 8px; }

        .form-group { margin-bottom: 14px; }
        .form-group label { display: block; font-size: 12px; font-weight: 600; color: var(--text-muted); margin-bottom: 5px; text-transform: uppercase; letter-spacing: 0.5px; }
        .form-control { width: 100%; padding: 9px 13px; border: 1px solid var(--border); border-radius: 8px; font-size: 14px; outline: none; transition: border-color 0.2s; background: white; }
        .form-control:focus { border-color: var(--primary); }

        .btn { display: inline-flex; align-items: center; justify-content: center; width: 100%; background: var(--primary); color: white; padding: 10px 16px; border-radius: 8px; font-size: 14px; font-weight: 600; border: none; cursor: pointer; transition: all 0.2s; }
        .btn:hover { background: var(--primary-hover); }
        .btn-update { background: #059669; }
        .btn-update:hover { background: #047857; }
        .btn-reset { background: #f1f5f9; color: #475569; border: 1px solid var(--border); margin-top: 8px; }
        .btn-reset:hover { background: #e2e8f0; }

        .badge { display: inline-block; padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 600; }
        .badge-success { background: #dcfce7; color: #166534; }
        .badge-warning { background: #fef3c7; color: #92400e; }
        .badge-blue { background: #dbeafe; color: #1e40af; }

        .quick-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
        .pill { background: #f1f5f9; padding: 4px 10px; border-radius: 16px; font-size: 11.5px; font-weight: 500; cursor: pointer; border: 1px solid var(--border); transition: all 0.2s; }
        .pill:hover { background: #e2e8f0; }

        .rec-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(255px, 1fr));
            gap: 16px;
        }
        .product-card {
            background: white;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 12px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            transition: all 0.2s;
            box-shadow: 0 1px 3px rgba(0,0,0,0.03);
            position: relative;
        }
        .product-card:hover {
            border-color: var(--primary);
            transform: translateY(-2px);
            box-shadow: 0 8px 18px rgba(0,0,0,0.08);
        }
        .product-img {
            width: 100%;
            height: 165px;
            object-fit: contain;
            border-radius: 6px;
            margin-bottom: 8px;
            background: #f8fafc;
        }
        .product-rank-tag {
            position: absolute;
            top: 16px;
            left: 16px;
            background: rgba(15, 23, 42, 0.85);
            color: white;
            font-size: 11px;
            font-weight: 700;
            padding: 2px 7px;
            border-radius: 4px;
        }
        .product-source-tag {
            position: absolute;
            top: 16px;
            right: 16px;
            background: rgba(37, 99, 235, 0.9);
            color: white;
            font-size: 10px;
            font-weight: 600;
            padding: 2px 6px;
            border-radius: 4px;
            text-transform: uppercase;
        }
        .product-cat {
            font-size: 11px;
            color: #475569;
            background: #f1f5f9;
            padding: 2px 6px;
            border-radius: 4px;
            display: inline-block;
            margin-bottom: 4px;
        }
        .product-title {
            font-size: 13.5px;
            font-weight: 600;
            color: var(--text-main);
            margin: 4px 0;
            line-height: 1.35;
            height: 38px;
            overflow: hidden;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
        }
        .product-price {
            font-size: 15px;
            font-weight: 700;
            color: var(--danger);
            margin: 4px 0;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .product-submeta {
            font-size: 11px;
            color: var(--text-muted);
            display: flex;
            justify-content: space-between;
            margin-bottom: 6px;
        }
        .live-stats-strip {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 4px;
            background: #f8fafc;
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 5px 4px;
            margin: 6px 0;
            font-size: 11px;
            text-align: center;
        }
        .live-stat-cell strong { display: block; font-size: 12px; color: var(--text-main); }
        .live-stat-cell span { font-size: 10px; color: var(--text-muted); }
        .live-stat-cell.highlight { background: #dcfce7; border-radius: 4px; }

        .reason-badge {
            font-size: 11.5px;
            color: #047857;
            background: #ecfdf5;
            border: 1px solid #a7f3d0;
            border-radius: 5px;
            padding: 4px 7px;
            margin: 4px 0;
            line-height: 1.3;
        }
        .status-badge {
            font-size: 11.5px;
            font-weight: 700;
            text-align: center;
            border-radius: 5px;
            padding: 4px;
            margin: 4px 0;
        }
        .badge-status-view { background: #f1f5f9; color: #475569; border: 1px solid #cbd5e1; }
        .badge-status-like { background: #ffe4e6; color: #e11d48; border: 1px solid #fecdd3; }
        .badge-status-addtocart { background: #dbeafe; color: #1d4ed8; border: 1px solid #bfdbfe; }
        .badge-status-transaction { background: #dcfce7; color: #15803d; border: 1px solid #bbf7d0; }

        .event-btn-row {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 4px;
            margin-top: 6px;
            padding-top: 8px;
            border-top: 1px solid var(--border);
        }
        .event-icon-btn {
            padding: 6px 0;
            border-radius: 6px;
            border: 1px solid var(--border);
            background: #f8fafc;
            font-size: 13px;
            cursor: pointer;
            transition: all 0.15s;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 2px;
        }
        .event-icon-btn:hover { background: #e2e8f0; }
        .event-icon-btn span { font-size: 10px; font-weight: 600; color: #475569; }
        .event-icon-btn.active { background: var(--primary); color: white; border-color: var(--primary-hover); }
        .event-icon-btn.active span { color: white; }

        .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 14px; margin-bottom: 18px; }
        .kpi-box { background: white; border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
        .kpi-box .kpi-label { font-size: 11.5px; color: var(--text-muted); font-weight: 600; text-transform: uppercase; }
        .kpi-box .kpi-val { font-size: 22px; font-weight: 700; color: var(--text-main); margin-top: 4px; }

        .filter-bar { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; align-items: center; }
        .filter-bar .form-control { width: auto; flex: 1; min-width: 180px; }

        .table-responsive { overflow-x: auto; }
        table { width: 100%; border-collapse: collapse; font-size: 13px; }
        th, td { padding: 9px 11px; text-align: left; border-bottom: 1px solid var(--border); }
        th { background: #f8fafc; font-weight: 600; color: var(--text-muted); }
        tr:hover td { background: #f8fafc; }

        .mini-btn {
            border: 1px solid var(--border); background: #f8fafc; border-radius: 5px;
            padding: 3px 7px; cursor: pointer; font-size: 12px; margin-right: 2px;
        }
        .mini-btn:hover { background: #e2e8f0; }

        .history-list { max-height: 290px; overflow-y: auto; }
        .history-item { font-size: 12.5px; padding: 7px 0; border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; gap: 6px; }
    </style>
</head>
<body>
    <div id="liveToast" class="toast"></div>
    <div class="container">
        <header>
            <h1>Hệ Thống Gợi Ý Sản Phẩm Thương Mại Điện Tử (RetailRocket RecSys)</h1>
            <p>Bài tập lớn Trí tuệ Nhân tạo: 7 Mô hình Gợi ý - Kho 800 Sản phẩm lưu cục bộ - Cập nhật & Lưu trực tiếp tương tác vào dữ liệu.</p>
        </header>

        <div class="nav-tabs">
            <button class="tab-btn active" onclick="switchTab('tab-recommend', this)">Trải Nghiệm Gợi Ý (Playground)</button>
            <button class="tab-btn" onclick="switchTab('tab-catalog', this)">Kho Sản Phẩm & Số Liệu Live</button>
            <button class="tab-btn" onclick="switchTab('tab-benchmark', this)">Bảng So Sánh 7 Model (Benchmark)</button>
            <button class="tab-btn" onclick="switchTab('tab-architecture', this)">Kiến Trúc & 5 Thang Đo</button>
        </div>

        <div id="tab-recommend" class="tab-content active">
            <div class="grid-layout">
                <div>
                    <div class="card">
                        <h2>Tham Số Gợi Ý</h2>
                        <div class="form-group">
                            <label>Visitor ID (Mã khách hàng)</label>
                            <input type="number" id="inputUserId" class="form-control" value="152963">
                            <div class="quick-pills" id="quickUserPills">
                                <span style="font-size: 11px; color: var(--text-muted); width: 100%;">Đang tải User mẫu...</span>
                            </div>
                        </div>

                        <div class="form-group">
                            <label>Chọn Mô Hình (7 Models)</label>
                            <select id="selectModel" class="form-control">
                                <option value="ItemKNN" selected>2. ItemKNN (Lọc cộng tác Item-based)</option>
                                <option value="Popularity">1. Popularity (Baseline Phổ biến nhất)</option>
                                <option value="UserKNN">3. UserKNN (Lọc cộng tác User-based)</option>
                                <option value="ContentBased">4. ContentBased (Dựa trên danh mục)</option>
                                <option value="ImplicitALS">5. ImplicitALS (Phân rã ma trận)</option>
                                <option value="BPR-MF">6. BPR-MF (Xếp hạng Bayesian Ranking)</option>
                                <option value="NeuralCF">7. NeuralCF (Deep Learning NeuMF)</option>
                            </select>
                        </div>

                        <div class="form-group">
                            <label>Số lượng sản phẩm (Top-K)</label>
                            <select id="selectTopK" class="form-control">
                                <option value="4">Top 4</option>
                                <option value="8" selected>Top 8</option>
                                <option value="12">Top 12</option>
                                <option value="16">Top 16</option>
                            </select>
                        </div>

                        <div class="form-group">
                            <div style="background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; font-size: 12px; color: var(--text-muted); line-height: 1.5;">
                                <strong style="color: var(--text-main);">Cơ chế phân tầng hành vi:</strong><br>
                                - Mới Xem/Thích: giữ nguyên để nhắc mua<br>
                                - Trong giỏ hàng: ưu tiên nhắc mua (x1.15)<br>
                                - Đã mua: giảm điểm theo ngành hàng (tiêu dùng x0.65 cho phép mua lại, hàng bền x0.10)
                            </div>
                        </div>

                        <button class="btn" onclick="executeRecommendation()">Nhận Gợi Ý Sản Phẩm</button>
                        <button class="btn btn-update" id="btnUpdateRec" onclick="executeUpdateRecommendation()" style="margin-top: 8px;">
                            Cập nhật Đề xuất (theo dữ liệu mới)
                        </button>
                        <button class="btn btn-reset" onclick="resetSessionState()">Làm mới giao diện</button>
                    </div>

                    <div class="card">
                        <h2>Lịch Sử Tương Tác Của User</h2>
                        <div id="userHistoryBox" class="history-list">
                            <p style="color: var(--text-muted); font-size: 13px;">Nhấn "Nhận Gợi Ý" để nạp lịch sử.</p>
                        </div>
                    </div>
                </div>

                <div>
                    <div class="card">
                        <h2>
                            <span id="resultsHeading">Danh Sách Gợi Ý Top-K</span>
                            <span id="modelBadge" class="badge badge-blue">ItemKNN</span>
                        </h2>
                        <div style="font-size: 12.5px; color: var(--text-muted); margin-bottom: 14px;" id="instructionText">
                            Khi bấm <b>Xem, Thích, Giỏ, Mua</b> trên bất kỳ sản phẩm nào, hệ thống sẽ <b>tăng số liệu và lưu ngay vào dữ liệu trên máy</b> (CSV/PKL/JSON/NPZ). Sau đó bấm <b>"Cập nhật Đề xuất"</b> để mô hình tính toán lại.
                        </div>
                        <div id="recommendationResults">
                            <p style="color: var(--text-muted); padding: 40px 0; text-align: center;">Đang tải dữ liệu...</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <div id="tab-catalog" class="tab-content">
            <div class="kpi-grid" id="catalogKpiGrid">
                <div class="kpi-box"><div class="kpi-label">Sản phẩm lưu cục bộ</div><div class="kpi-val" id="kpiTotalProducts">-</div></div>
                <div class="kpi-box"><div class="kpi-label">Tổng Lượt Xem (view_count)</div><div class="kpi-val" id="kpiTotalViews">-</div></div>
                <div class="kpi-box"><div class="kpi-label">Tổng Yêu Thích (like_count)</div><div class="kpi-val" style="color:#e11d48;" id="kpiTotalLikes">-</div></div>
                <div class="kpi-box"><div class="kpi-label">Tổng Thêm Giỏ (addtocart)</div><div class="kpi-val" style="color:#2563eb;" id="kpiTotalCarts">-</div></div>
                <div class="kpi-box"><div class="kpi-label">Tổng Lượt Mua (transaction)</div><div class="kpi-val" style="color:#16a34a;" id="kpiTotalTx">-</div></div>
            </div>

            <div class="card">
                <h2>
                    <span>Kho Sản Phẩm Đã Cào Lưu Trên Máy (Live Database)</span>
                    <div style="display:flex; gap:8px;">
                        <button class="pill" id="btnViewCards" onclick="setCatalogMode('cards')" style="background:var(--primary); color:white;">Dạng Thẻ</button>
                        <button class="pill" id="btnViewTable" onclick="setCatalogMode('table')">Bảng Số Liệu CSV</button>
                    </div>
                </h2>

                <div class="filter-bar">
                    <input type="text" id="catalogSearch" class="form-control" placeholder="Tìm theo tên sản phẩm, thương hiệu hoặc mã ID..." oninput="debouncedLoadCatalog()">
                    <select id="catalogCategory" class="form-control" onchange="loadCatalog(0)">
                        <option value="">-- Tất cả danh mục --</option>
                    </select>
                    <select id="catalogSort" class="form-control" onchange="loadCatalog(0)">
                        <option value="like_count">Sắp xếp: Yêu thích nhiều nhất</option>
                        <option value="view_count">Sắp xếp: Lượt xem nhiều nhất</option>
                        <option value="addtocart_count">Sắp xếp: Thêm giỏ nhiều nhất</option>
                        <option value="transaction_count">Sắp xếp: Mua nhiều nhất</option>
                        <option value="interaction_score">Sắp xếp: Điểm tương tác cao nhất</option>
                        <option value="price_asc">Sắp xếp: Giá tăng dần</option>
                        <option value="price_desc">Sắp xếp: Giá giảm dần</option>
                    </select>
                </div>

                <div id="catalogContainer">Đang tải danh mục...</div>
                <div style="display:flex; justify-content:space-between; align-items:center; margin-top:14px;">
                    <span id="catalogPageInfo" style="font-size:13px; color:var(--text-muted);"></span>
                    <div style="display:flex; gap:8px;">
                        <button class="pill" onclick="changeCatalogPage(-1)">Trang trước</button>
                        <button class="pill" onclick="changeCatalogPage(1)">Trang sau</button>
                    </div>
                </div>
            </div>

            <div class="card">
                <h2>Nhật Ký Tương Tác Đã Ghi Vào File (`user_interaction_logs.csv`)</h2>
                <div class="table-responsive">
                    <table>
                        <thead>
                            <tr>
                                <th>Thời gian (UTC)</th>
                                <th>User ID</th>
                                <th>Mã SP</th>
                                <th>Tên sản phẩm</th>
                                <th>Hành động</th>
                                <th>view_count</th>
                                <th>like_count</th>
                                <th>addtocart_count</th>
                                <th>transaction_count</th>
                                <th>interaction_score</th>
                            </tr>
                        </thead>
                        <tbody id="logsTableBody">
                            <tr><td colspan="10" style="text-align:center; color:var(--text-muted);">Chưa có tương tác trực tiếp mới.</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        <div id="tab-benchmark" class="tab-content">
            <div class="card">
                <h2>Bảng Tổng Hợp So Sánh 7 Mô Hình  (5 Thang Đo @ K=10)</h2>
                <div class="table-responsive">
                    <table id="benchmarkTable">
                        <thead>
                            <tr>
                                <th>Thứ hạng</th>
                                <th>Mô hình</th>
                                <th>Precision@10</th>
                                <th>Recall@10</th>
                                <th>NDCG@10</th>
                                <th>MAP@10</th>
                                <th>HitRate@10</th>
                                <th>Thời gian Train</th>
                                <th>Độ trễ suy luận</th>
                            </tr>
                        </thead>
                        <tbody id="benchmarkTableBody">
                            <tr><td colspan="9" style="text-align: center; color: var(--text-muted);">Đang tải dữ liệu thực nghiệm...</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>

        <div id="tab-architecture" class="tab-content">
            <div class="card">
                <h2>Quy Trình Dữ Liệu & Tương Tác Thời Gian Thực</h2>
                <ul style="margin-left: 20px; font-size: 14px; line-height: 1.8;">
                    <li><strong>Bước 1 - Thu thập & Lưu trữ Cục bộ (Web Crawler):</strong> Cào 500–1000 sản phẩm thực tế (Tiki.vn, DummyJSON, FakeStore), tải toàn bộ hình ảnh về <code>data/crawled/images/</code> và lưu bảng sản phẩm tại <code>data/crawled/crawled_products.csv</code>, <code>crawled_products.json</code> và <code>data/processed/products_catalog.csv</code>.</li>
                    <li><strong>Bước 2 - Tiền xử lý dữ liệu 5 bước:</strong> Làm sạch sự kiện, Temporal Split 80/20 chống Data Leakage, tính điểm Implicit Feedback có nén log1p, mã hóa ID liên tục [0, N-1] và xuất ma trận thưa CSR.</li>
                    <li><strong>Bước 3 - Tách biệt Benchmark học thuật & Serving thực tế:</strong> Đánh giá Benchmark ngoại tuyến giữ nguyên lọc sản phẩm ở Train để so sánh công bằng khả năng gợi ý món mới. Trong khi đó ở chế độ Serving thực tế (Playground/CLI), hệ thống áp dụng cơ chế phân tầng hành vi: giữ lại sản phẩm mới Xem/Thích, ưu tiên nhắc mua giỏ hàng (x1.15) và chỉ giảm điểm sản phẩm đã mua theo ngành hàng (hàng tiêu dùng x0.65 cho phép mua lại, hàng bền lâu x0.10). Mọi thao tác gọi API <code>POST /api/interact</code> để lưu ngay xuống đĩa.</li>
                </ul>
            </div>

            <div class="card">
                <h2>Chi Tiết 5 Thang Đo Đánh Giá AI/RecSys</h2>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; margin-top: 10px;">
                    <div style="border: 1px solid var(--border); border-radius: 8px; padding: 14px;">
                        <h3 style="font-size: 14.5px; color: var(--primary);">1. Precision@K</h3>
                        <p style="font-size: 12.5px; color: var(--text-muted); margin-top: 4px;">Tỷ lệ sản phẩm gợi ý đúng trong danh sách Top-K.</p>
                    </div>
                    <div style="border: 1px solid var(--border); border-radius: 8px; padding: 14px;">
                        <h3 style="font-size: 14.5px; color: var(--primary);">2. Recall@K</h3>
                        <p style="font-size: 12.5px; color: var(--text-muted); margin-top: 4px;">Tỷ lệ tìm được sản phẩm user thực sự quan tâm trong tương lai.</p>
                    </div>
                    <div style="border: 1px solid var(--border); border-radius: 8px; padding: 14px;">
                        <h3 style="font-size: 14.5px; color: var(--primary);">3. NDCG@K</h3>
                        <p style="font-size: 12.5px; color: var(--text-muted); margin-top: 4px;">Thang đo xếp hạng có trọng số vị trí (Discounted Gain).</p>
                    </div>
                    <div style="border: 1px solid var(--border); border-radius: 8px; padding: 14px;">
                        <h3 style="font-size: 14.5px; color: var(--primary);">4. MAP@K</h3>
                        <p style="font-size: 12.5px; color: var(--text-muted); margin-top: 4px;">Mean Average Precision tích lũy độ chính xác theo thứ hạng.</p>
                    </div>
                    <div style="border: 1px solid var(--border); border-radius: 8px; padding: 14px;">
                        <h3 style="font-size: 14.5px; color: var(--primary);">5. HitRate@K</h3>
                        <p style="font-size: 12.5px; color: var(--text-muted); margin-top: 4px;">Tỷ lệ người dùng nhận được ít nhất 1 gợi ý trúng đích.</p>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        let userInteractions = {};
        let currentRecommendations = null;
        let catalogMode = 'cards';
        let catalogOffset = 0;
        const catalogLimit = 24;
        let catalogTotal = 0;
        let catalogTimer = null;
        let toastTimer = null;

        function showToast(msg) {
            const t = document.getElementById('liveToast');
            t.innerHTML = msg;
            t.style.display = 'block';
            clearTimeout(toastTimer);
            toastTimer = setTimeout(() => { t.style.display = 'none'; }, 3800);
        }

        function switchTab(tabId, btnEl) {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            if (btnEl) btnEl.classList.add('active');
            document.getElementById(tabId).classList.add('active');
            if (tabId === 'tab-benchmark') loadBenchmark();
            if (tabId === 'tab-catalog') loadCatalog(catalogOffset);
        }

        function setUserId(uid) {
            document.getElementById('inputUserId').value = uid;
            userInteractions = {};
            executeRecommendation();
        }

        function formatPrice(val) {
            return new Intl.NumberFormat('vi-VN').format(val || 250000) + ' đ';
        }

        function formatNum(val) {
            return new Intl.NumberFormat('vi-VN').format(val || 0);
        }

        async function loadSampleUsers() {
            try {
                const res = await fetch('/api/sample_users');
                const data = await res.json();
                const box = document.getElementById('quickUserPills');
                let html = '<span style="font-size: 11px; color: var(--text-muted); width: 100%;">Chọn nhanh User giàu tương tác:</span>';
                const purchasers = data.purchasers || [];
                const warms = data.warm_users || [];

                purchasers.slice(0, 3).forEach(uid => {
                    html += `<span class="pill" onclick="setUserId(${uid})">${uid} (Mua)</span>`;
                });
                warms.slice(0, 2).forEach(uid => {
                    if (!purchasers.includes(uid)) {
                        html += `<span class="pill" onclick="setUserId(${uid})">${uid} (Xem/Giỏ)</span>`;
                    }
                });
                html += `<span class="pill" onclick="setUserId(99999999)">99999999 (Cold-Start)</span>`;
                box.innerHTML = html;

                if (purchasers.length > 0) {
                    document.getElementById('inputUserId').value = purchasers[0];
                }
            } catch (e) {
                console.error(e);
            }
        }

        async function onEventClick(itemId, eventType, sourceContext = 'playground') {
            const uid = parseInt(document.getElementById('inputUserId').value.trim()) || 152963;
            try {
                const res = await fetch('/api/interact', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ user_id: uid, item_id: itemId, event: eventType })
                });
                const data = await res.json();
                if (!data.ok) {
                    alert('Lỗi lưu tương tác: ' + (data.error || 'Unknown'));
                    return;
                }

                userInteractions[itemId] = eventType;
                const count = Object.keys(userInteractions).length;
                document.getElementById('btnUpdateRec').innerText = `Cập nhật Đề xuất (${count} tương tác đã lưu)`;

                if (currentRecommendations && currentRecommendations.recommendations) {
                    currentRecommendations.recommendations.forEach(r => {
                        if (r.item_id === itemId) {
                            Object.assign(r, data.item_stats);
                        }
                    });
                    renderRecommendations(currentRecommendations, itemId, data.changed_column);
                }

                const historyRes = await fetch(`/api/user_history?user_id=${uid}`);
                const historyData = await historyRes.json();
                renderHistory(historyData);

                if (sourceContext === 'catalog' || document.getElementById('tab-catalog').classList.contains('active')) {
                    loadCatalog(catalogOffset);
                }

                const evLabels = {
                    'view': 'Xem',
                    'like': 'Yêu thích',
                    'addtocart': 'Thêm giỏ',
                    'transaction': 'Mua hàng'
                };
                const col = data.changed_column;
                const prevVal = data.previous_stats[col];
                const newVal = data.item_stats[col];
                showToast(
                    `Đã lưu <b>${evLabels[eventType]}</b> cho SP #${itemId} vào dữ liệu!<br>` +
                    `Cột <code>${col}</code>: <b>${formatNum(prevVal)} -> ${formatNum(newVal)}</b> | Điểm: <b>${data.item_stats.interaction_score}</b>`
                );
            } catch (err) {
                alert('Lỗi kết nối server khi lưu tương tác: ' + err);
            }
        }

        function resetSessionState() {
            userInteractions = {};
            document.getElementById('btnUpdateRec').innerText = 'Cập nhật Đề xuất (theo dữ liệu mới)';
            executeRecommendation();
        }

        async function executeRecommendation() {
            const uid = document.getElementById('inputUserId').value.trim();
            const model = document.getElementById('selectModel').value;
            const topK = document.getElementById('selectTopK').value;

            document.getElementById('modelBadge').innerText = model;
            const resContainer = document.getElementById('recommendationResults');
            resContainer.innerHTML = '<p style="text-align: center; color: var(--primary); padding: 30px;">Đang tính toán gợi ý...</p>';

            try {
                const [historyRes, recRes] = await Promise.all([
                    fetch(`/api/user_history?user_id=${uid}`),
                    fetch(`/api/recommend?user_id=${uid}&model=${model}&top_k=${topK}`)
                ]);
                const historyData = await historyRes.json();
                const recData = await recRes.json();
                renderHistory(historyData);
                currentRecommendations = recData;
                renderRecommendations(recData);
            } catch (err) {
                resContainer.innerHTML = `<p style="color: var(--danger); text-align: center;">Lỗi khi gọi API: ${err}</p>`;
            }
        }

        async function executeUpdateRecommendation() {
            const uid = document.getElementById('inputUserId').value.trim();
            const model = document.getElementById('selectModel').value;
            const topK = document.getElementById('selectTopK').value;

            document.getElementById('modelBadge').innerText = model;
            const resContainer = document.getElementById('recommendationResults');
            resContainer.innerHTML = '<p style="text-align: center; color: var(--primary); padding: 30px;">Đang tính toán lại đề xuất từ dữ liệu đã cập nhật...</p>';

            const eventsPayload = Object.entries(userInteractions).map(([itemId, eventType]) => ({
                item_id: parseInt(itemId),
                event: eventType
            }));

            try {
                const res = await fetch('/api/update_recommend', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        user_id: parseInt(uid),
                        model: model,
                        top_k: parseInt(topK),
                        events: eventsPayload
                    })
                });
                const data = await res.json();
                currentRecommendations = data;
                renderRecommendations(data);
            } catch (err) {
                resContainer.innerHTML = `<p style="color: var(--danger); text-align: center;">Lỗi khi cập nhật đề xuất: ${err}</p>`;
            }
        }

        function renderHistory(data) {
            const box = document.getElementById('userHistoryBox');
            if (!data.found) {
                box.innerHTML = `<p style="color: var(--warning); font-size: 13px;">${data.message}</p>`;
                return;
            }
            let html = `<div style="margin-bottom: 8px; font-weight: 600; font-size: 12px; color: var(--primary);">Đã tương tác ${data.train_items.length} sản phẩm (Lưu bền vững):</div>`;
            data.train_items.forEach(item => {
                const tags = [];
                if (item.user_view_count > 0) tags.push(`Xem: ${item.user_view_count}`);
                if (item.user_like_count > 0) tags.push(`Thích: ${item.user_like_count}`);
                if (item.user_addtocart_count > 0) tags.push(`Giỏ: ${item.user_addtocart_count}`);
                if (item.user_transaction_count > 0) tags.push(`Mua: ${item.user_transaction_count}`);
                const fallback = item.fallback_image_url || '';
                const recentTag = item.is_recent ? '<span class="badge badge-success" style="margin-right:4px;">Mới</span>' : '';
                html += `<div class="history-item">
                    <div style="display: flex; align-items: center; gap: 8px; overflow: hidden;">
                        <img src="${item.image_url}" style="width: 34px; height: 34px; object-fit: cover; border-radius: 4px; background:#f1f5f9;" onerror="if(this.src!=='${fallback}'&&'${fallback}'){this.src='${fallback}';}">
                        <div style="overflow:hidden;">
                            <div style="white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 175px; font-weight:500;" title="${item.name}">${recentTag}${item.short_name || 'Item #' + item.item_id}</div>
                            <div style="font-size:10.5px; color:var(--text-muted);">${tags.join(' · ') || 'SP #' + item.item_id}</div>
                        </div>
                    </div>
                    <span class="badge badge-blue">Score: ${item.score}</span>
                </div>`;
            });
            box.scrollTop = 0;
            if (data.test_items && data.test_items.length > 0) {
                html += `<div style="margin-top: 12px; margin-bottom: 6px; font-weight: 600; font-size: 12px; color: var(--success);">Hành vi thực tế ở tập Test (Ground Truth):</div>`;
                data.test_items.forEach(item => {
                    const tag = item.is_purchase ? '<span class="badge badge-success">MUA</span>' : '<span class="badge badge-blue">Xem/Giỏ</span>';
                    html += `<div class="history-item">
                        <span style="white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:210px;">#${item.item_id} - ${item.short_name}</span>
                        ${tag}
                    </div>`;
                });
            }
            box.innerHTML = html;
        }

        function buildProductCardHtml(r, idxLabel, showRank = true, highlightItemId = null, highlightCol = null, sourceContext = 'playground') {
            let badgeHtml = '';
            if (r.is_purchase_in_test) {
                badgeHtml = '<div style="margin-top:4px;"><span class="badge badge-success">Mua Thực Tế ở Test!</span></div>';
            } else if (r.is_hit_in_test) {
                badgeHtml = '<div style="margin-top:4px;"><span class="badge badge-blue">Khớp Tương Tác Test</span></div>';
            }

            const selectedEv = userInteractions[r.item_id];
            let selectedBadgeHtml = '';
            if (selectedEv) {
                const badgeTexts = {
                    'view': 'Đã lưu: Xem (+1 view_count)',
                    'like': 'Đã lưu: Yêu thích (+1 like_count)',
                    'addtocart': 'Đã lưu: Thêm giỏ (+1 addtocart)',
                    'transaction': 'Đã lưu: Mua (+1 transaction)'
                };
                selectedBadgeHtml = `<div class="status-badge badge-status-${selectedEv}">${badgeTexts[selectedEv]}</div>`;
            }

            const behaviorHtml = r.behavior_note
                ? `<div style="margin-top:4px;"><span class="badge ${r.behavior_state === 'in_cart' ? 'badge-warning' : (r.behavior_state === 'purchased_repeat' ? 'badge-blue' : 'badge-status-view')}">${r.behavior_note}</span></div>`
                : '';

            const reasonHtml = r.reason ? `<div class="reason-badge">${r.reason}</div>` : '';
            const fallback = r.fallback_image_url || '';
            const hl = (col) => (highlightItemId === r.item_id && highlightCol === col) ? 'highlight' : '';

            return `
            <div class="product-card">
                ${showRank ? `<span class="product-rank-tag">${idxLabel}</span>` : ''}
                <span class="product-source-tag">${r.source || 'local'}</span>
                <div>
                    <img class="product-img" src="${r.image_url}" alt="${r.name}" onerror="if(this.src!=='${fallback}'&&'${fallback}'){this.src='${fallback}';}">
                    <span class="product-cat">${r.category_name || 'Sản phẩm'}</span>
                    <div class="product-title" title="${r.name}">${r.name}</div>
                    <div class="product-price">
                        ${formatPrice(r.price)}
                        ${r.discount_rate > 0 ? `<span class="badge badge-warning">-${r.discount_rate}%</span>` : ''}
                    </div>
                    <div class="product-submeta">
                        <span>Mã #${r.item_id} · ${r.brand || 'Chính hãng'}</span>
                        <span style="color:#f59e0b; font-weight:600;">★ ${r.rating || 4.5}</span>
                    </div>

                    <div class="live-stats-strip" title="Số liệu được lưu trực tiếp trong CSV/PKL">
                        <div class="live-stat-cell ${hl('view_count')}"><strong>${formatNum(r.view_count)}</strong><span>Xem</span></div>
                        <div class="live-stat-cell ${hl('like_count')}"><strong>${formatNum(r.like_count)}</strong><span>Thích</span></div>
                        <div class="live-stat-cell ${hl('addtocart_count')}"><strong>${formatNum(r.addtocart_count)}</strong><span>Giỏ</span></div>
                        <div class="live-stat-cell ${hl('transaction_count')}"><strong>${formatNum(r.transaction_count)}</strong><span>Mua</span></div>
                    </div>

                    ${badgeHtml}
                    ${behaviorHtml}
                    ${reasonHtml}
                    ${selectedBadgeHtml}
                </div>

                <div class="event-btn-row">
                    <button class="event-icon-btn ${selectedEv === 'view' ? 'active' : ''}" onclick="onEventClick(${r.item_id}, 'view', '${sourceContext}')">
                        <span>Xem</span>
                    </button>
                    <button class="event-icon-btn ${selectedEv === 'like' ? 'active' : ''}" onclick="onEventClick(${r.item_id}, 'like', '${sourceContext}')">
                        <span>Thích</span>
                    </button>
                    <button class="event-icon-btn ${selectedEv === 'addtocart' ? 'active' : ''}" onclick="onEventClick(${r.item_id}, 'addtocart', '${sourceContext}')">
                        <span>Giỏ</span>
                    </button>
                    <button class="event-icon-btn ${selectedEv === 'transaction' ? 'active' : ''}" onclick="onEventClick(${r.item_id}, 'transaction', '${sourceContext}')">
                        <span>Mua</span>
                    </button>
                </div>
            </div>`;
        }

        function renderRecommendations(data, highlightItemId = null, highlightCol = null) {
            const container = document.getElementById('recommendationResults');
            if (!data || data.error) {
                container.innerHTML = `<p style="color: var(--danger);">${data ? data.error : 'Không có dữ liệu'}</p>`;
                return;
            }

            let html = '';
            if (data.is_updated) {
                html += `<div style="background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46; padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; font-size: 13px;">
                    <strong>Đã cập nhật đề xuất theo dữ liệu mới nhất</strong> (Mô hình <b>${data.model}</b> đã chạy lại trên ma trận tương tác vừa lưu).
                </div>`;
            } else if (data.is_cold_start) {
                html += `<div style="background: #fef3c7; border: 1px solid #fde68a; color: #92400e; padding: 10px 14px; border-radius: 8px; margin-bottom: 14px; font-size: 13px;">
                    <strong>Người dùng Cold-Start</strong>: Chưa có lịch sử tương tác. Hãy bấm Xem/Thích/Giỏ/Mua vào sản phẩm bên dưới để hệ thống lưu lịch sử mới cho user này.
                </div>`;
            }

            html += '<div class="rec-grid">';
            data.recommendations.forEach(r => {
                html += buildProductCardHtml(r, `#${r.rank}`, true, highlightItemId, highlightCol, 'playground');
            });
            html += '</div>';
            container.innerHTML = html;
        }

        function debouncedLoadCatalog() {
            clearTimeout(catalogTimer);
            catalogTimer = setTimeout(() => loadCatalog(0), 250);
        }

        function setCatalogMode(mode) {
            catalogMode = mode;
            document.getElementById('btnViewCards').style.background = mode === 'cards' ? 'var(--primary)' : '#f1f5f9';
            document.getElementById('btnViewCards').style.color = mode === 'cards' ? 'white' : '#0f172a';
            document.getElementById('btnViewTable').style.background = mode === 'table' ? 'var(--primary)' : '#f1f5f9';
            document.getElementById('btnViewTable').style.color = mode === 'table' ? 'white' : '#0f172a';
            loadCatalog(catalogOffset);
        }

        function changeCatalogPage(dir) {
            const next = catalogOffset + dir * catalogLimit;
            if (next < 0 || next >= catalogTotal) return;
            loadCatalog(next);
        }

        async function loadCatalog(offset = 0) {
            catalogOffset = offset;
            const q = encodeURIComponent(document.getElementById('catalogSearch').value.trim());
            const cat = encodeURIComponent(document.getElementById('catalogCategory').value);
            const sort = encodeURIComponent(document.getElementById('catalogSort').value);

            try {
                const res = await fetch(`/api/catalog?q=${q}&category=${cat}&sort=${sort}&limit=${catalogLimit}&offset=${offset}`);
                const data = await res.json();
                catalogTotal = data.total || 0;

                const s = data.summary || {};
                document.getElementById('kpiTotalProducts').innerText = formatNum(s.total_products);
                document.getElementById('kpiTotalViews').innerText = formatNum(s.total_views);
                document.getElementById('kpiTotalLikes').innerText = formatNum(s.total_likes);
                document.getElementById('kpiTotalCarts').innerText = formatNum(s.total_addtocarts);
                document.getElementById('kpiTotalTx').innerText = formatNum(s.total_transactions);

                const catSel = document.getElementById('catalogCategory');
                if (catSel.options.length <= 1 && data.categories) {
                    data.categories.forEach(c => {
                        const opt = document.createElement('option');
                        opt.value = c;
                        opt.textContent = c;
                        catSel.appendChild(opt);
                    });
                }

                const container = document.getElementById('catalogContainer');
                if (catalogMode === 'cards') {
                    let html = '<div class="rec-grid">';
                    (data.items || []).forEach((r, i) => {
                        html += buildProductCardHtml(r, `#${offset + i + 1}`, false, null, null, 'catalog');
                    });
                    html += '</div>';
                    container.innerHTML = html;
                } else {
                    let html = `<div class="table-responsive"><table>
                        <thead>
                            <tr>
                                <th>Mã SP</th>
                                <th>Sản phẩm</th>
                                <th>Danh mục</th>
                                <th>Giá</th>
                                <th>view_count</th>
                                <th>like_count</th>
                                <th>addtocart_count</th>
                                <th>transaction_count</th>
                                <th>interaction_score</th>
                                <th>Tương tác nhanh</th>
                            </tr>
                        </thead><tbody>`;
                    (data.items || []).forEach(r => {
                        html += `<tr>
                            <td>#${r.item_id}</td>
                            <td style="max-width:260px;"><strong>${r.short_name}</strong></td>
                            <td>${r.category_name}</td>
                            <td>${formatPrice(r.price)}</td>
                            <td>${formatNum(r.view_count)}</td>
                            <td style="color:#e11d48; font-weight:700;">${formatNum(r.like_count)}</td>
                            <td style="color:#2563eb; font-weight:600;">${formatNum(r.addtocart_count)}</td>
                            <td style="color:#16a34a; font-weight:600;">${formatNum(r.transaction_count)}</td>
                            <td><strong>${formatNum(r.interaction_score)}</strong></td>
                            <td style="white-space:nowrap;">
                                <button class="mini-btn" onclick="onEventClick(${r.item_id}, 'view', 'catalog')" title="Xem">Xem</button>
                                <button class="mini-btn" onclick="onEventClick(${r.item_id}, 'like', 'catalog')" title="Yêu thích">Thích</button>
                                <button class="mini-btn" onclick="onEventClick(${r.item_id}, 'addtocart', 'catalog')" title="Thêm giỏ">Giỏ</button>
                                <button class="mini-btn" onclick="onEventClick(${r.item_id}, 'transaction', 'catalog')" title="Mua">Mua</button>
                            </td>
                        </tr>`;
                    });
                    html += '</tbody></table></div>';
                    container.innerHTML = html;
                }

                const startShow = catalogTotal === 0 ? 0 : offset + 1;
                const endShow = Math.min(offset + catalogLimit, catalogTotal);
                document.getElementById('catalogPageInfo').innerText = `Hiển thị ${startShow}-${endShow} / ${formatNum(catalogTotal)} sản phẩm đã lưu`;

                const logsBody = document.getElementById('logsTableBody');
                const logs = data.logs || [];
                if (logs.length === 0) {
                    logsBody.innerHTML = '<tr><td colspan="10" style="text-align:center; color:var(--text-muted);">Chưa có tương tác trực tiếp mới. Hãy bấm Xem/Thích/Giỏ/Mua trên sản phẩm bất kỳ.</td></tr>';
                } else {
                    logsBody.innerHTML = logs.map(l => `<tr>
                        <td>${l.timestamp}</td>
                        <td>${l.visitorid}</td>
                        <td>#${l.itemid}</td>
                        <td>${l.product_name}</td>
                        <td><span class="badge badge-blue">${l.event}</span></td>
                        <td>${formatNum(l.view_count)}</td>
                        <td style="color:#e11d48; font-weight:700;">${formatNum(l.like_count)}</td>
                        <td>${formatNum(l.addtocart_count)}</td>
                        <td>${formatNum(l.transaction_count)}</td>
                        <td><strong>${l.interaction_score}</strong></td>
                    </tr>`).join('');
                }
            } catch (e) {
                console.error(e);
            }
        }

        async function loadBenchmark() {
            const tbody = document.getElementById('benchmarkTableBody');
            try {
                const res = await fetch('/api/benchmark');
                const data = await res.json();
                if (!data || data.length === 0) {
                    tbody.innerHTML = '<tr><td colspan="9" style="text-align: center; color: var(--text-muted);">Chưa có benchmark_results.json.</td></tr>';
                    return;
                }
                data.sort((a, b) => (b['NDCG@10'] || 0) - (a['NDCG@10'] || 0));
                tbody.innerHTML = data.map((row, idx) => {
                    return `<tr>
                        <td><strong>#${idx + 1}</strong></td>
                        <td><strong>${row.model}</strong></td>
                        <td>${(row['Precision@10'] || 0).toFixed(4)}</td>
                        <td>${(row['Recall@10'] || 0).toFixed(4)}</td>
                        <td><strong>${(row['NDCG@10'] || 0).toFixed(4)}</strong></td>
                        <td>${(row['MAP@10'] || 0).toFixed(4)}</td>
                        <td>${(row['HitRate@10'] || 0).toFixed(4)}</td>
                        <td>${(row.train_time_sec || 0).toFixed(2)}s</td>
                        <td>${(row.latency_ms_per_user || 0).toFixed(2)}ms</td>
                    </tr>`;
                }).join('');
            } catch (e) {
                tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; color: var(--danger);">Lỗi tải bảng benchmark: ${e}</td></tr>`;
            }
        }

        window.addEventListener('DOMContentLoaded', async () => {
            await loadSampleUsers();
            executeRecommendation();
        });
    </script>
</body>
</html>
"""

class RecSysHTTPRequestHandler(BaseHTTPRequestHandler):
    app_service: RecSysAppService = None

    def log_message(self, format, *args):
        return

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
            return

        if path.startswith("/crawled_images/"):
            filename = Path(urllib.parse.unquote(path[len("/crawled_images/"):])).name
            img_path = IMAGES_DIR / filename
            if img_path.exists() and img_path.is_file():
                ext = img_path.suffix.lower()
                ctype = {
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".png": "image/png",
                    ".webp": "image/webp",
                }.get(ext, "image/jpeg")
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(img_path.read_bytes())
                return
            self.send_response(404)
            self.end_headers()
            return

        if path == "/api/recommend":
            try:
                user_id = int(query.get("user_id", [152963])[0])
                model = query.get("model", ["ItemKNN"])[0]
                top_k = int(query.get("top_k", [8])[0])
                result = self.app_service.recommend(
                    visitor_id=user_id,
                    model_name=model,
                    top_k=top_k,
                )
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/user_history":
            try:
                user_id = int(query.get("user_id", [152963])[0])
                self._send_json(self.app_service.get_user_history(user_id))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/catalog":
            try:
                q = query.get("q", [""])[0]
                cat = query.get("category", [""])[0]
                sort_by = query.get("sort", ["like_count"])[0]
                limit = int(query.get("limit", [24])[0])
                offset = int(query.get("offset", [0])[0])
                self._send_json(
                    self.app_service.get_catalog(
                        query=q, category=cat, sort_by=sort_by, limit=limit, offset=offset
                    )
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if path == "/api/benchmark":
            self._send_json(self.app_service.benchmark_data)
            return

        if path == "/api/sample_users":
            self._send_json(self.app_service.get_sample_users())
            return

        self.send_response(404)
        self.end_headers()
        self.wfile.write(b"Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        content_len = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_len).decode("utf-8") if content_len > 0 else "{}"

        if path == "/api/interact":
            try:
                payload = json.loads(post_data)
                uid = int(payload["user_id"])
                item_id = int(payload["item_id"])
                ev = payload["event"]
                result = self.app_service.record_interaction(visitor_id=uid, item_id=item_id, event_type=ev)
                self._send_json(result)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path == "/api/update_recommend":
            try:
                payload = json.loads(post_data)
                uid = int(payload.get("user_id", 152963))
                model = payload.get("model", "ItemKNN")
                top_k = int(payload.get("top_k", 8))
                events = payload.get("events", [])
                result = self.app_service.update_recommend(
                    visitor_id=uid,
                    model_name=model,
                    top_k=top_k,
                    new_events=events,
                )
                self._send_json(result)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        self.send_response(404)
        self.end_headers()
        self.wfile.write(b"Not Found")

    def _send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

def run_cli_mode(app_service, user_id, model_name, top_k):
    res = app_service.recommend(visitor_id=user_id, model_name=model_name, top_k=top_k)
    print(f"\n=======================================================")
    print(f"GỢI Ý TOP-{top_k} SẢN PHẨM CHO VISITOR ID: {user_id} (Model: {model_name})")
    print(f"=======================================================")
    if res.get("is_cold_start"):
        print("[!] Người dùng mới (Cold-Start) -> Tự động chuyển sang gợi ý Phổ biến nhất (Popularity Fallback).")
    for r in res["recommendations"]:
        hit_mark = " [TRÚNG TEST]" if r["is_hit_in_test"] else ""
        beh_mark = f" [{r['behavior_note']}]" if r.get("behavior_note") else ""
        print(
            f"#{r['rank']:2d} | {r['short_name']} (ID: {r['item_id']}) | "
            f"Score: {r['predicted_score']:<8.4f} | Giá: {r['price']:,} đ | "
            f"View:{r['view_count']} Like:{r['like_count']} Cart:{r['addtocart_count']} Buy:{r['transaction_count']}{hit_mark}{beh_mark}"
        )
    print("=======================================================\n")

def main():
    parser = argparse.ArgumentParser(description="RetailRocket Recommender Web & CLI App")
    parser.add_argument("--cli", action="store_true", help="Chạy ở chế độ dòng lệnh CLI thay vì Web Server")
    parser.add_argument("--user", type=int, default=152963, help="Visitor ID để test ở chế độ CLI")
    parser.add_argument("--model", type=str, default="ItemKNN", help="Tên model gợi ý")
    parser.add_argument("--top-k", type=int, default=8, help="Số lượng gợi ý Top-K")
    parser.add_argument("--port", type=int, default=8080, help="Cổng chạy Web Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host chạy Web Server")
    parser.add_argument("--full", action="store_true", help="Dùng toàn bộ RetailRocket dataset thay vì bộ Demo 500-1000 SP")

    args = parser.parse_args()

    service = RecSysAppService(use_full_dataset=args.full)
    service.initialize()

    if args.cli:
        run_cli_mode(service, args.user, args.model, args.top_k)
    else:
        RecSysHTTPRequestHandler.app_service = service
        server_address = (args.host, args.port)
        httpd = HTTPServer(server_address, RecSysHTTPRequestHandler)
        url = f"http://{args.host}:{args.port}"
        print(f"======================================================================")
        print(f"MAY CHU WEB DEMO DANG CHAY TAI: {url}")
        print(f"   Đang tự động mở trình duyệt web...")
        print(f"   Nhấn Ctrl + C để dừng máy chủ.")
        print(f"======================================================================")

        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nĐang dừng máy chủ...")
            httpd.server_close()

if __name__ == "__main__":
    main()
