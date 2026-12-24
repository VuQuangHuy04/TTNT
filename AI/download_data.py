from pathlib import Path
import shutil

DATASET = "retailrocket/ecommerce-dataset"
RAW = Path(__file__).resolve().parent / "data" / "raw"
FILES = [
    "events.csv",
    "category_tree.csv",
    "item_properties_part1.csv",
    "item_properties_part2.csv",
]


def main():
    RAW.mkdir(parents=True, exist_ok=True)

    if all((RAW / name).exists() for name in FILES):
        print("Đã có đủ dữ liệu trong", RAW)
        return

    import kagglehub

    src = Path(kagglehub.dataset_download(DATASET))
    for name in FILES:
        shutil.copy(src / name, RAW / name)
        print("Đã tải:", name)


if __name__ == "__main__":
    main()