# RetailRocket Recommender System

Gợi ý Top-K sản phẩm từ phản hồi ngầm (view, addtocart, transaction) với 7 mô hình: Popularity, ItemKNN, UserKNN, Content-Based, Implicit ALS, BPR-MF, NeuralCF.

## Yêu cầu

- Python 3 và Git
- Kết nối mạng (cài thư viện, tải dataset, cào sản phẩm demo)
- Đủ RAM và ổ đĩa trống cho bộ dữ liệu (riêng item_properties khoảng 900 MB)

## Cài đặt

```bash
git clone https://github.com/<tên-bạn>/<tên-repo>.git
cd <tên-repo>/AI
python -m venv .venv
```

Kích hoạt môi trường ảo:

```powershell
.venv\Scripts\Activate.ps1        # Windows PowerShell
```

```bash
source .venv/bin/activate         # Linux, macOS
```

Cài thư viện:

```bash
pip install -r requirements.txt
```

## Tải dữ liệu

Nguồn: https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset

```bash
python download_data.py
```

Hoặc tải tay từ link trên và giải nén vào `AI/data/raw/`:

- `events.csv`
- `category_tree.csv`
- `item_properties_part1.csv`
- `item_properties_part2.csv`

## Chạy

Chạy lần lượt trong thư mục `AI`. Lệnh trước phải xong thì mới chạy lệnh sau.

```bash
python run_pipeline.py                        # 1. tiền xử lý
python crawl_data.py                          # 2. tạo dữ liệu demo
python run_experiment.py --sample-users all   # 3. benchmark 7 mô hình
python app.py --port 8080                     # 4. web demo
```

Mở http://127.0.0.1:8080. Bấm `Ctrl + C` để tắt.

## Tùy chọn

| Lệnh | Tác dụng |
| :--- | :--- |
| `python run_experiment.py` | Đánh giá nhanh trên 2.000 user |
| `python run_experiment.py --models ItemKNN,UserKNN` | Chỉ chạy một số mô hình |
| `python crawl_data.py --limit 600` | Đổi số sản phẩm demo |
| `python app.py --cli --user 152963 --model ItemKNN --top-k 8` | Xem gợi ý trên terminal |
| `python app.py --full` | Web dùng toàn bộ dữ liệu |

## Kiểm thử

```bash
python tests/test_metrics.py
python tests/test_models.py
python tests/test_data_pipeline.py
```

## Chạy lại từ đầu

Xóa `data/processed/` và `data/crawled/`, giữ `data/raw/`, rồi chạy lại từ bước 1. Các lượt tương tác đã bấm trên web sẽ mất.

## Lỗi thường gặp

- **Thiếu file CSV:** kiểm tra `data/raw/` có đủ 4 file.
- **Kaggle báo 401 hoặc 403:** tạo API token trong phần Settings của Kaggle. Không commit token.
- **PowerShell chặn kích hoạt môi trường ảo:** chạy `Set-ExecutionPolicy -Scope Process RemoteSigned`.
- **Cổng 8080 đang bận:** dùng `--port 8081`.

## Kết quả tham khảo (K = 10, 23.450 warm users)

| Mô hình | NDCG@10 | HitRate@10 | Coverage@10 |
| :--- | :---: | :---: | :---: |
| UserKNN | 0.0128 | 2.95% | 22.64% |
| ItemKNN | 0.0085 | 2.11% | 24.56% |
| ImplicitALS | 0.0048 | 1.41% | 0.46% |
| ContentBased | 0.0020 | 0.67% | 5.99% |
| Popularity | 0.0020 | 0.52% | 0.01% |
| NeuralCF* | 0.00005 | 0.03% | 12.94% |
| BPR-MF | 0.00002 | 0.01% | 27.22% |

\* Khi suy luận, NeuralCF hiện chỉ dùng nhánh GMF.

## Lưu ý về demo

RetailRocket đã ẩn danh sản phẩm. Tên, ảnh và giá trên web demo được gán từ dữ liệu cào về, chỉ để minh họa.

## Cấu trúc

```text
AI/
├── src/                # data, models, evaluation, training
├── tests/
├── results/            # kết quả benchmark, ảnh demo
├── data/               # dữ liệu, không commit
├── download_data.py
├── run_pipeline.py
├── crawl_data.py
├── run_experiment.py
├── app.py
└── requirements.txt
```
