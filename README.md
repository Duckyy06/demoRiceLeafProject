# 🌾 Hệ thống Nhận diện Bệnh Cây Lúa & Kiểm chuẩn Dữ liệu (Vision Embedding + Local VLM)

Hệ thống kết hợp **Vision Embedding (`OpenCLIP ViT-B-32`)** và **Local Vision-Language Model (`qwen2.5vl:3b` qua Ollama)** phục vụ hai luồng khép kín:

1. **Hỗ trợ người dân nhận diện bệnh trên cây lúa (Chế độ mặc định):**
   - Đối chiếu ảnh lá lúa, cổ bông hoặc bẹ lá với kho dữ liệu ảnh sạch (Tầng 1: Weighted KNN + Prototype Softmax) kết hợp mô hình VLM đối chiếu vết bệnh thực tế (Tầng 2).
   - Trả về **tên bệnh tiếng Việt, mức độ tin cậy, mô tả triệu chứng trực quan và ảnh mẫu đối chứng** (giới hạn an toàn: chỉ nêu nhận diện bệnh và triệu chứng, không kê đơn thuốc hay hướng dẫn canh tác).
   - Tự động hoạt động mượt ở chế độ ngoại tuyến (Tầng 1) nếu dịch vụ Ollama chưa bật.
2. **Quản trị & Kiểm chuẩn lỗi nhãn dữ liệu (Label Error Detection):**
   - Chuẩn hóa tự động từ thư mục 10 lớp bệnh đầu vào, lọc trùng lặp SHA-256, phát hiện ảnh gán nhãn sai bằng KNN + Prototype + VLM, duyệt thủ công (Human Review) và đánh giá độ chính xác Leave-One-Out (LOOCV).

---

## Danh sách 10 lớp hỗ trợ

| STT | Nhãn chuẩn (`name`) | Tên tiếng Việt (`name_vi`) | Bộ phận kiểm tra |
|---|---|---|---|
| 0 | `Healthy` | Lá khỏe mạnh | Lá |
| 1 | `Bacterial Leaf Blight` | Bệnh bạc lá | Lá |
| 2 | `Brown Spot` | Bệnh đốm nâu | Lá |
| 3 | `Rice Hispa` | Sâu gai hại lúa | Lá |
| 4 | `Leaf Blast` | Bệnh đạo ôn lá | Lá |
| 5 | `Leaf Scald` | Bệnh cháy đầu lá | Lá |
| 6 | `Tungro` | Bệnh vàng lùn (Tungro) | Lá |
| 7 | `Neck Blast` | Bệnh đạo ôn cổ bông | Cổ bông |
| 8 | `Narrow Brown Spot` | Bệnh gạch nâu | Lá |
| 9 | `Sheath Blight` | Bệnh khô vằn | Bẹ lá & Lá |

---

## Cài đặt & Khởi chạy

### 1. Môi trường Python
Kích hoạt môi trường ảo `.venv` và cài đặt thư viện:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Dịch vụ Local VLM (Tùy chọn khuyến nghị)
Cài đặt [Ollama](https://ollama.com/) và tải mô hình `qwen2.5vl:3b`:

```powershell
ollama pull qwen2.5vl:3b
ollama serve
```

*(Nếu không bật Ollama, hệ thống vẫn chạy đầy đủ tính năng đối chiếu bằng Vision Embedding Tầng 1).*

### 3. Đồng bộ bộ ảnh 10 lớp trong dự án & Trích xuất đặc trưng

Đặt trực tiếp 10 thư mục lớp bệnh vào bên trong `dataset/images/` (ví dụ `dataset/images/bacterial_leaf_blight/`, `dataset/images/Healthy/`, ...), hệ thống sẽ quét trực tiếp tại chỗ mà không cần đẩy ảnh hay copy nhân bản:

```powershell
# Bước 1: Quét trực tiếp 10 thư mục trong dataset/images/ để tạo labels.csv
python -m src.data.collect

# Bước 2: Kiểm tra chất lượng ảnh đầu vào (tùy chọn)
python -m src.data.preprocess

# Bước 3: Trích xuất vector đặc trưng OpenCLIP trên GPU/CPU
python -m src.embedding.extract

# Bước 4: Phát hiện nhãn đáng ngờ trong bộ dữ liệu
python scripts/run_pipeline.py

# Bước 5: Đánh giá độ chính xác nhận diện 10 lớp (Leave-One-Out)
python -m src.evaluation.evaluate
```

### 4. Mở giao diện Web Streamlit

```powershell
streamlit run app.py
```

### 5. Chạy bộ kiểm thử tự động

```powershell
python -m unittest discover -s tests -v
```
# demoRiceLeafProject
