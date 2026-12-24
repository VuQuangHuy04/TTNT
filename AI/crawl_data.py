import argparse
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.crawl_products import build_and_enrich_product_catalog

def parse_args():
    parser = argparse.ArgumentParser(
        description="Web Crawler & Local Storage (500-1000 Products) for RetailRocket RecSys Demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--crawl-live",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cào trực tiếp từ Live Web APIs (Tiki, DummyJSON, FakeStore)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=800,
        help="Số lượng sản phẩm cào lưu vào máy (khuyến nghị 500-1000)",
    )
    parser.add_argument(
        "--download-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Tải hình ảnh sản phẩm về máy (data/crawled/images/) để Demo offline",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    build_and_enrich_product_catalog(
        raw_dir=ROOT_DIR / "data" / "raw",
        processed_dir=ROOT_DIR / "data" / "processed",
        crawl_live=args.crawl_live,
        limit_live=args.limit,
        download_images=args.download_images,
        verbose=True,
    )

if __name__ == "__main__":
    main()
