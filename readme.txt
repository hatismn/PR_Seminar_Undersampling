================================================================================
SEMINAR NHẬN DẠNG MẪU (PATTERN RECOGNITION) - NHÓM 12
CHỦ ĐỀ: CHƯƠNG 3 - CÁC PHƯƠNG PHÁP LẤY MẪU DƯỚI (UNDERSAMPLING METHODS)
================================================================================

Thành viên nhóm:
- [Điền MSSV1 - Họ và tên thành viên 1]
- [Điền MSSV2 - Họ và tên thành viên 2]
- [Điền MSSV3 - Họ và tên thành viên 3]
- [Điền MSSV4 - Họ và tên thành viên 4]

--------------------------------------------------------------------------------
1. CÁC ĐƯỜNG LINK TÀI NGUYÊN NGOÀI
--------------------------------------------------------------------------------
- Video thuyết trình:
  [DÁN LINK GOOGLE DRIVE / YOUTUBE VIDEO THUYẾT TRÌNH TẠI ĐÂY]

- Bộ dữ liệu lớn đầy đủ (data/zenodo/ gồm 27 dataset từ imbalanced-learn):
  https://drive.google.com/drive/folders/1mUXzrOeWCmPyEvp1z4ub65eAtOZdpTSq?usp=sharing

  * Ghi chú: Để chạy trực tiếp toàn bộ 4 Jupyter Notebook trong gói nộp bài này,
    nhóm đã đính kèm sẵn file dữ liệu thực tế `data/thyroid_sick.npz`
    nên không cần tải thêm bộ dữ liệu lớn. Bộ dữ liệu trên Google Drive chỉ dùng
    khi muốn tham khảo/thử nghiệm mở rộng trên các tập benchmark khác của
    imbalanced-learn (hoặc tải lại qua `imblearn.datasets.fetch_datasets()`).

--------------------------------------------------------------------------------
2. CẤU TRÚC THƯ MỤC NỘP BÀI
--------------------------------------------------------------------------------

├── slide.pptx                                                # Slide thuyết trình 
├── readme.txt                                                # Thông tin nộp bài & link video/dataset
├── README.md                                                 # Tài liệu mô tả dự án & hướng dẫn chạy
├── requirements.txt                                          # Danh sách thư viện Python
├── data/
│   └── thyroid_sick.npz                                      # Dataset thực tế (60.9 KB, < 20 MB)
├── notebooks/
│   ├── 01_Intro_Calibration_Threshold.ipynb                  # Phần 1: Tổng quan, Calibration & Threshold
│   ├── 02_Uniform_And_Easy_Samples.ipynb                     # Phần 2: RUS, ClusterCentroids, CNN, OSS
│   ├── 03_Noisy_And_Boundary_Cleaning.ipynb                  # Phần 3: ENN, RENN, AllKNN, Tomek, NCR, IHT
│   └── 04_Hybrid_And_Benchmark.ipynb                         # Phần 4: SMOTEENN, SMOTETomek & Benchmark
├── outputs/
│   ├── figures/                                              # (Tuỳ chọn nén) Đồ thị xuất ra từ notebook
│   └── tables/                                               # Bảng kết quả thực nghiệm (.csv)
├── src/
│   ├── __init__.py
│   └── utils.py                                              # Các hàm dùng chung: nạp data, vẽ, đánh giá
└── tests/
    └── test_utils.py                                         # Unit test kiểm tra pipeline

--------------------------------------------------------------------------------
3. HƯỚNG DẪN CHẠY NHANH TRÊN MÁY LOCAL
--------------------------------------------------------------------------------
1) Cài đặt thư viện:
   pip install -r requirements.txt

2) Kiểm tra pipeline bằng pytest:
   pytest -v

3) Mở và chạy lần lượt các file trong thư mục `notebooks/` bằng Jupyter / VS Code.
   Nếu sử dụng bộ dataset mở rộng trên Google Drive, tải về và giải nén vào `data/zenodo/`.
