from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import random
import sys
import time
import numpy as np
import pandas as pd
import requests
from scipy import sparse

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CRAWLED_DIR = PROJECT_ROOT / "data" / "crawled"
IMAGES_DIR = CRAWLED_DIR / "images"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}

TIKI_CATEGORIES = [
    (1789, "Điện thoại & Máy tính bảng"),
    (1846, "Laptop & Thiết bị Văn phòng"),
    (1815, "Âm thanh & Phụ kiện Công nghệ"),
    (915, "Thời trang Nam"),
    (931, "Thời trang Nữ"),
    (1703, "Giày dép & Túi xách"),
    (1882, "Thiết bị Gia dụng & Nhà bếp"),
    (1520, "Mỹ phẩm & Chăm sóc Sắc đẹp"),
    (8322, "Sách & Văn phòng phẩm"),
    (1975, "Thể thao & Dã ngoại"),
    (8371, "Đồng hồ & Trang sức"),
    (2549, "Mẹ, Bé & Đồ chơi"),
]

DUMMYJSON_CAT_MAP = {
    "smartphones": "Điện thoại & Máy tính bảng",
    "tablets": "Điện thoại & Máy tính bảng",
    "laptops": "Laptop & Thiết bị Văn phòng",
    "mobile-accessories": "Âm thanh & Phụ kiện Công nghệ",
    "mens-shirts": "Thời trang Nam",
    "mens-shoes": "Giày dép & Túi xách",
    "mens-watches": "Đồng hồ & Trang sức",
    "womens-dresses": "Thời trang Nữ",
    "womens-shoes": "Giày dép & Túi xách",
    "womens-watches": "Đồng hồ & Trang sức",
    "womens-bags": "Giày dép & Túi xách",
    "womens-jewellery": "Đồng hồ & Trang sức",
    "tops": "Thời trang Nữ",
    "beauty": "Mỹ phẩm & Chăm sóc Sắc đẹp",
    "fragrances": "Mỹ phẩm & Chăm sóc Sắc đẹp",
    "skin-care": "Mỹ phẩm & Chăm sóc Sắc đẹp",
    "furniture": "Nội thất & Không gian sống",
    "home-decoration": "Nội thất & Không gian sống",
    "kitchen-accessories": "Thiết bị Gia dụng & Nhà bếp",
    "sports-accessories": "Thể thao & Dã ngoại",
    "sunglasses": "Đồng hồ & Trang sức",
    "groceries": "Bách hóa & Đời sống",
}

def crawl_tiki_products(target_count=650, verbose=True):
    products = []
    seen_keys = set()
    session = requests.Session()
    session.headers.update(HTTP_HEADERS)

    for page in (1, 2, 3):
        if len(products) >= target_count:
            break
        for cat_id, cat_name in TIKI_CATEGORIES:
            if len(products) >= target_count:
                break
            url = (
                f"https://tiki.vn/api/personalish/v1/blocks/listings"
                f"?limit=40&category={cat_id}&page={page}"
            )
            try:
                res = session.get(url, timeout=12)
                if res.status_code != 200:
                    continue
                items = res.json().get("data", [])
                for p in items:
                    src_id = str(p.get("id", "")).strip()
                    name = str(p.get("name", "")).strip()
                    img = str(p.get("thumbnail_url", "")).strip()
                    if not src_id or not name or not img:
                        continue
                    dedup_key = f"tiki_{src_id}"
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)

                    price = int(p.get("price") or 0)
                    original_price = int(p.get("original_price") or price)
                    if price <= 0:
                        price = 150000

                    qty_sold = p.get("quantity_sold")
                    sold_val = int(qty_sold.get("value", 0)) if isinstance(qty_sold, dict) else 0
                    fav_count = int(p.get("favourite_count") or 0)
                    rating = float(p.get("rating_average") or 4.5)
                    if rating <= 0:
                        rating = 4.5
                    brand = str(p.get("brand_name") or "").strip() or "Chính hãng"
                    short_desc = str(p.get("short_description") or "").strip()
                    if not short_desc:
                        short_desc = (
                            f"{name} - Danh mục {cat_name}, thương hiệu {brand}. "
                            f"Sản phẩm chính hãng, giao nhanh và hỗ trợ đổi trả."
                        )

                    products.append({
                        "source": "tiki",
                        "source_id": src_id,
                        "name": name,
                        "short_name": name[:70] + ("..." if len(name) > 70 else ""),
                        "category_name": cat_name,
                        "brand": brand,
                        "price": price,
                        "original_price": original_price,
                        "discount_rate": int(p.get("discount_rate") or 0),
                        "rating": round(rating, 1),
                        "review_count": int(p.get("review_count") or 0),
                        "quantity_sold": sold_val,
                        "favourite_count": fav_count,
                        "image_url": img,
                        "description": short_desc,
                    })
                    if len(products) >= target_count:
                        break
            except Exception as exc:
                if verbose:
                    print(f"   [Canh bao] Loi cao Tiki danh muc {cat_name} (trang {page}): {exc}")

    if verbose:
        print(f"   -> Tiki.vn: da cao duoc {len(products)} san pham thuc te.")
    return products

def crawl_dummyjson_and_fakestore(limit_dummy=194, verbose=True):
    extra = []
    try:
        res = requests.get(f"https://dummyjson.com/products?limit={limit_dummy}", timeout=12)
        if res.status_code == 200:
            data = res.json().get("products", [])
            for p in data:
                img = p.get("thumbnail") or (p.get("images")[0] if p.get("images") else "")
                title = str(p.get("title") or "").strip()
                if not title or not img:
                    continue
                raw_cat = str(p.get("category") or "general").lower()
                cat_name = DUMMYJSON_CAT_MAP.get(raw_cat, "Bách hóa & Đời sống")
                price_vnd = int(round(float(p.get("price", 30)) * 25000 / 1000.0) * 1000)
                disc = int(round(float(p.get("discountPercentage", 0))))
                orig_price = int(round(price_vnd / max(0.2, 1.0 - disc / 100.0) / 1000.0) * 1000)
                extra.append({
                    "source": "dummyjson",
                    "source_id": str(p.get("id")),
                    "name": title,
                    "short_name": title[:70] + ("..." if len(title) > 70 else ""),
                    "category_name": cat_name,
                    "brand": str(p.get("brand") or "Global Brand"),
                    "price": max(50000, price_vnd),
                    "original_price": max(50000, orig_price),
                    "discount_rate": disc,
                    "rating": round(float(p.get("rating") or 4.5), 1),
                    "review_count": len(p.get("reviews") or []) * 15 + 24,
                    "quantity_sold": int(p.get("stock") or 30),
                    "favourite_count": int(round(float(p.get("rating") or 4.2) * 5)),
                    "image_url": img,
                    "description": str(p.get("description") or title),
                })
            if verbose:
                print(f"   -> DummyJSON: da cao duoc {len(data)} san pham.")
    except Exception as exc:
        if verbose:
            print(f"   [Canh bao] Loi cao DummyJSON: {exc}")

    try:
        res = requests.get("https://fakestoreapi.com/products", timeout=12)
        if res.status_code == 200:
            data = res.json()
            for p in data:
                img = str(p.get("image") or "").strip()
                title = str(p.get("title") or "").strip()
                if not title or not img:
                    continue
                raw_cat = str(p.get("category") or "").lower()
                if "men" in raw_cat and "women" not in raw_cat:
                    cat_name = "Thời trang Nam"
                elif "women" in raw_cat:
                    cat_name = "Thời trang Nữ"
                elif "jewel" in raw_cat:
                    cat_name = "Đồng hồ & Trang sức"
                elif "electr" in raw_cat:
                    cat_name = "Âm thanh & Phụ kiện Công nghệ"
                else:
                    cat_name = "Bách hóa & Đời sống"
                price_vnd = int(round(float(p.get("price", 25)) * 25000 / 1000.0) * 1000)
                rating_obj = p.get("rating") if isinstance(p.get("rating"), dict) else {}
                extra.append({
                    "source": "fakestore",
                    "source_id": str(p.get("id")),
                    "name": title,
                    "short_name": title[:70] + ("..." if len(title) > 70 else ""),
                    "category_name": cat_name,
                    "brand": "Global Authentic",
                    "price": max(50000, price_vnd),
                    "original_price": max(50000, int(price_vnd * 1.15)),
                    "discount_rate": 13,
                    "rating": round(float(rating_obj.get("rate", 4.4)), 1),
                    "review_count": int(rating_obj.get("count", 50)),
                    "quantity_sold": int(rating_obj.get("count", 50)),
                    "favourite_count": max(5, int(rating_obj.get("count", 40) // 4)),
                    "image_url": img,
                    "description": str(p.get("description") or title),
                })
            if verbose:
                print(f"   -> FakeStore: da cao duoc {len(data)} san pham.")
    except Exception as exc:
        if verbose:
            print(f"   [Canh bao] Loi cao FakeStore: {exc}")

    return extra

def crawl_live_ecommerce_data(limit=800, verbose=True):
    target = max(500, min(1000, int(limit))) if limit else 800
    if verbose:
        print(f"[Crawler] Bat dau cao {target} san pham thuc te tu API...")

    tiki_quota = max(350, int(target * 0.8))
    tiki_items = crawl_tiki_products(target_count=tiki_quota, verbose=verbose)
    other_items = crawl_dummyjson_and_fakestore(limit_dummy=194, verbose=verbose)

    combined = tiki_items + other_items
    if len(combined) < target:
        extra_tiki = crawl_tiki_products(target_count=target - len(other_items) + 100, verbose=False)
        seen = {(p["source"], p["source_id"]) for p in combined}
        for p in extra_tiki:
            if (p["source"], p["source_id"]) not in seen:
                combined.append(p)
                seen.add((p["source"], p["source_id"]))

    result = combined[:target]
    if verbose:
        print(f"[Crawler] Tong san pham thuc te thu thap duoc: {len(result)} san pham.")
    return result

def _download_single_image(item_id, image_url, images_dir):
    if not image_url:
        return ""
    ext = ".jpg"
    lower_url = image_url.lower().split("?")[0]
    if lower_url.endswith(".png"):
        ext = ".png"
    elif lower_url.endswith(".webp"):
        ext = ".webp"

    filename = f"{item_id}{ext}"
    dest_path = images_dir / filename
    if dest_path.exists() and dest_path.stat().st_size > 500:
        return f"crawled_images/{filename}"

    try:
        resp = requests.get(image_url, headers={"User-Agent": HTTP_HEADERS["User-Agent"]}, timeout=10)
        if resp.status_code == 200 and len(resp.content) > 500:
            ctype = resp.headers.get("Content-Type", "").lower()
            if "image" in ctype or ext in (".jpg", ".png", ".webp"):
                dest_path.write_bytes(resp.content)
                return f"crawled_images/{filename}"
    except Exception:
        return ""
    return ""

def download_product_images(records, images_dir, max_workers=12, verbose=True):
    images_dir.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"Dang tai va luu {len(records)} hinh anh san pham ve {images_dir}...")

    ok_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {
            executor.submit(_download_single_image, rec["itemid"], rec["image_url"], images_dir): idx
            for idx, rec in enumerate(records)
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            try:
                local_rel = fut.result()
            except Exception:
                local_rel = ""
            records[idx]["local_image"] = local_rel
            if local_rel:
                ok_count += 1

    if verbose:
        print(f"   -> Da luu thanh cong {ok_count}/{len(records)} anh san pham cuc bo.")
    return records

def _select_demo_items_and_users(inter_df, target_count, verbose=True):
    item_stats_df = (
        inter_df.groupby("itemid", as_index=False)
        .agg({
            "view_count": "sum",
            "addtocart_count": "sum",
            "transaction_count": "sum",
            "interaction_score": "sum",
        })
        .sort_values("interaction_score", ascending=False)
    )

    top_items = item_stats_df["itemid"].head(target_count).tolist()
    top_set = set(top_items)

    sub_inter = inter_df[inter_df["itemid"].isin(top_set)]
    user_summary = (
        sub_inter.groupby("visitorid")
        .agg(n_items=("itemid", "nunique"), n_tx=("transaction_count", "sum"))
        .reset_index()
    )
    rich_purchasers = user_summary[(user_summary["n_items"] >= 4) & (user_summary["n_items"] <= 25) & (user_summary["n_tx"] >= 1)]
    rich_browsers = user_summary[(user_summary["n_items"] >= 4) & (user_summary["n_items"] <= 20)]

    sample_purchasers = rich_purchasers.sort_values(["n_tx", "n_items"], ascending=False)["visitorid"].head(5).astype(int).tolist()
    sample_warm = rich_browsers.sort_values("n_items", ascending=False)["visitorid"].head(5).astype(int).tolist()

    if 152963 in set(sub_inter["visitorid"].unique()) and 152963 not in sample_purchasers:
        sample_purchasers = [152963] + sample_purchasers[:4]

    if verbose:
        print(f"Da chon {len(top_items)} san pham RetailRocket (phu {len(sub_inter):,} tuong tac cua {sub_inter['visitorid'].nunique():,} users).")

    return top_items, item_stats_df.set_index("itemid").to_dict(orient="index"), {
        "purchasers": sample_purchasers,
        "warm_users": sample_warm,
    }

def _build_demo_subdataset(
    selected_items,
    records,
    inter_df,
    meta_df,
    sample_users,
    p_dir,
    verbose=True,
):
    selected_set = set(selected_items)
    demo_inter = inter_df[inter_df["itemid"].isin(selected_set)].copy()
    if "like_count" not in demo_inter.columns:
        demo_inter["like_count"] = 0

    unique_users = np.sort(demo_inter["visitorid"].unique())
    unique_items = np.sort(np.array(selected_items, dtype=np.int64))

    user2idx = {int(uid): int(i) for i, uid in enumerate(unique_users)}
    idx2user = {int(i): int(uid) for i, uid in enumerate(unique_users)}
    item2idx = {int(iid): int(i) for i, iid in enumerate(unique_items)}
    idx2item = {int(i): int(iid) for i, iid in enumerate(unique_items)}

    demo_inter["user_idx"] = demo_inter["visitorid"].map(user2idx).astype(np.int32)
    demo_inter["item_idx"] = demo_inter["itemid"].map(item2idx).astype(np.int32)
    demo_inter["log_interaction_score"] = np.log1p(demo_inter["interaction_score"]).astype(np.float32)

    cols = [
        "visitorid", "itemid", "user_idx", "item_idx",
        "view_count", "like_count", "addtocart_count", "transaction_count",
        "interaction_score", "log_interaction_score"
    ]
    demo_inter = demo_inter[cols]

    n_users = len(user2idx)
    n_items = len(item2idx)
    demo_matrix = sparse.csr_matrix(
        (
            demo_inter["log_interaction_score"].values,
            (demo_inter["user_idx"].values, demo_inter["item_idx"].values),
        ),
        shape=(n_users, n_items),
        dtype=np.float32,
    )

    for rec in records:
        rec["item_idx"] = item2idx.get(rec["itemid"], -1)

    cat_names = sorted({r["category_name"] for r in records})
    cat2col = {c: idx for idx, c in enumerate(cat_names)}
    feat_rows, feat_cols = [], []
    for rec in records:
        i_idx = item2idx.get(rec["itemid"])
        if i_idx is not None:
            feat_rows.append(i_idx)
            feat_cols.append(cat2col[rec["category_name"]])
    demo_features = sparse.csr_matrix(
        (np.ones(len(feat_rows), dtype=np.float32), (feat_rows, feat_cols)),
        shape=(n_items, len(cat_names)),
        dtype=np.float32,
    )

    demo_gt = {}
    test_events_path = p_dir / "test_events.csv"
    if test_events_path.exists():
        test_df = pd.read_csv(test_events_path, usecols=["visitorid", "itemid", "event"])
        test_sub = test_df[test_df["visitorid"].isin(user2idx) & test_df["itemid"].isin(item2idx)]
        for row in test_sub.itertuples(index=False):
            u_idx = user2idx[int(row.visitorid)]
            i_idx = item2idx[int(row.itemid)]
            entry = demo_gt.setdefault(u_idx, {"all": set(), "purchases": set()})
            entry["all"].add(i_idx)
            if row.event == "transaction":
                entry["purchases"].add(i_idx)

    sparse.save_npz(p_dir / "demo_matrix.npz", demo_matrix)
    sparse.save_npz(p_dir / "demo_features.npz", demo_features)
    demo_inter.to_csv(p_dir / "demo_interactions.csv", index=False)

    with open(p_dir / "demo_mappings.pkl", "wb") as f:
        pickle.dump({
            "user2idx": user2idx,
            "idx2user": idx2user,
            "item2idx": item2idx,
            "idx2item": idx2item,
            "num_users": n_users,
            "num_items": n_items,
            "sample_users": sample_users,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(p_dir / "demo_ground_truth.pkl", "wb") as f:
        pickle.dump(demo_gt, f, protocol=pickle.HIGHEST_PROTOCOL)

    if verbose:
        print(f"Da tao bo du lieu Demo: {n_users:,} users x {n_items:,} crawled items ({demo_matrix.nnz:,} tuong tac).")
        print(f"   -> Sample Purchasers: {sample_users['purchasers']}")
        print(f"   -> Sample Warm Users: {sample_users['warm_users']}")

def build_and_enrich_product_catalog(
    raw_dir=None,
    processed_dir=None,
    crawl_live=True,
    limit_live=800,
    download_images=True,
    verbose=True,
):
    p_dir = Path(processed_dir) if processed_dir else DATA_DIR
    crawled_dir = PROJECT_ROOT / "data" / "crawled"
    images_dir = crawled_dir / "images"
    p_dir.mkdir(parents=True, exist_ok=True)
    crawled_dir.mkdir(parents=True, exist_ok=True)

    target_count = max(500, min(1000, int(limit_live)))

    if verbose:
        print("\n" + "=" * 72)
        print(f"CÀO & LƯU TRỮ CỤC BỘ {target_count} SẢN PHẨM PHỤC VỤ DEMO (WEB CRAWLER)")
        print("=" * 72)

    train_inter_path = p_dir / "train_interactions.csv"
    if not train_inter_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {train_inter_path}. Hãy chạy run_pipeline.py trước.")

    if verbose:
        print("Dang tai thong ke tuong tac tu train_interactions.csv...")
    inter_df = pd.read_csv(
        train_inter_path,
        usecols=["visitorid", "itemid", "view_count", "addtocart_count", "transaction_count", "interaction_score"],
    )

    meta_path = p_dir / "item_metadata.csv"
    meta_df = pd.read_csv(meta_path).set_index("itemid") if meta_path.exists() else pd.DataFrame()

    selected_items, item_stats, sample_users = _select_demo_items_and_users(
        inter_df, target_count=target_count, verbose=verbose
    )

    crawled_json_path = crawled_dir / "crawled_products.json"
    if crawl_live:
        crawled_pool = crawl_live_ecommerce_data(limit=target_count, verbose=verbose)
    elif crawled_json_path.exists():
        with open(crawled_json_path, "r", encoding="utf-8") as f:
            crawled_pool = json.load(f)
        if verbose:
            print(f"Da nap {len(crawled_pool)} san pham cao san tu {crawled_json_path}")
    else:
        crawled_pool = []

    if not crawled_pool:
        raise RuntimeError("Không thu thập được dữ liệu sản phẩm nào từ Web Crawler hoặc cache cục bộ.")

    n_pairs = min(len(selected_items), len(crawled_pool))
    selected_items = selected_items[:n_pairs]
    crawled_pool = crawled_pool[:n_pairs]

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    records = []

    for idx, (item_id, prod) in enumerate(zip(selected_items, crawled_pool)):
        item_id = int(item_id)
        cat_id = -1
        root_cat_id = -1
        available = 1
        if not meta_df.empty and item_id in meta_df.index:
            mrow = meta_df.loc[item_id]
            if isinstance(mrow, pd.DataFrame):
                mrow = mrow.iloc[0]
            if pd.notna(mrow.get("categoryid")):
                cat_id = int(mrow["categoryid"])
            if pd.notna(mrow.get("root_categoryid")):
                root_cat_id = int(mrow["root_categoryid"])
            available = int(mrow.get("available", 1))

        stats = item_stats.get(item_id, {})
        v_count = int(stats.get("view_count", 0))
        c_count = int(stats.get("addtocart_count", 0))
        t_count = int(stats.get("transaction_count", 0))
        l_count = int(prod.get("favourite_count") or 0)
        if l_count == 0:
            l_count = max(1, v_count // 15)

        score = round(v_count * 1.0 + l_count * 2.0 + c_count * 3.0 + t_count * 5.0, 2)

        records.append({
            "itemid": item_id,
            "item_idx": idx,
            "source": prod["source"],
            "source_id": prod["source_id"],
            "name": prod["name"],
            "short_name": prod["short_name"],
            "category_id": cat_id,
            "root_category_id": root_cat_id,
            "category_name": prod["category_name"],
            "brand": prod["brand"],
            "price": int(prod["price"]),
            "original_price": int(prod.get("original_price", prod["price"])),
            "discount_rate": int(prod.get("discount_rate", 0)),
            "rating": float(prod["rating"]),
            "review_count": int(prod["review_count"]),
            "quantity_sold": int(prod.get("quantity_sold", 0)),
            "image_url": prod["image_url"],
            "local_image": "",
            "description": prod["description"],
            "available": available,
            "view_count": v_count,
            "like_count": l_count,
            "addtocart_count": c_count,
            "transaction_count": t_count,
            "interaction_score": score,
            "crawled_at": now_iso,
        })

    if download_images:
        download_product_images(records, images_dir=images_dir, max_workers=12, verbose=verbose)

    _build_demo_subdataset(
        selected_items=selected_items,
        records=records,
        inter_df=inter_df,
        meta_df=meta_df,
        sample_users=sample_users,
        p_dir=p_dir,
        verbose=verbose,
    )

    catalog_df = pd.DataFrame(records)

    crawled_csv = crawled_dir / "crawled_products.csv"
    crawled_json = crawled_dir / "crawled_products.json"
    catalog_df.to_csv(crawled_csv, index=False, encoding="utf-8-sig")
    with open(crawled_json, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    out_csv = p_dir / "products_catalog.csv"
    out_pkl = p_dir / "products_catalog.pkl"
    catalog_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    catalog_dict = catalog_df.set_index("itemid").to_dict(orient="index")
    with open(out_pkl, "wb") as f:
        pickle.dump({
            "df": catalog_df,
            "dict": catalog_dict,
            "crawled_samples": records[:20],
            "crawled_count": len(records),
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    if verbose:
        print("\nDa luu du lieu san pham cuc bo:")
        print(f"   -> Crawled CSV : {crawled_csv}")
        print(f"   -> Crawled JSON: {crawled_json}")
        print(f"   -> Thu muc anh : {images_dir}")
        print(f"   -> Catalog CSV : {out_csv} ({len(catalog_df):,} san pham)")
        print(f"   -> Catalog PKL : {out_pkl}")
        print(f"   -> So danh muc : {catalog_df['category_name'].nunique()} danh muc")
        print(f"   -> San pham mau: {catalog_df.iloc[0]['name']} | {catalog_df.iloc[0]['price']:,} d | Like: {catalog_df.iloc[0]['like_count']}")
        print("=" * 72 + "\n")

    return catalog_df

if __name__ == "__main__":
    build_and_enrich_product_catalog(crawl_live=True, limit_live=800, download_images=True, verbose=True)
