# LỘ TRÌNH PHÁT TRIỂN BACKEND HPC (IMPLEMENTATION ROADMAP)
## DỰ ÁN: MAJORMATCH - PRIVATE COMPUTE ENGINE

Lộ trình triển khai Backend HPC được chia thành 6 bước tuần tự, bảo đảm tính ổn định, dễ tái lập và tối ưu tài nguyên phần cứng máy trạm.

---

```
                       LỘ TRÌNH 6 BƯỚC TRIỂN KHAI
 
  ┌─────────────────────────────────────────────────────────────┐
  │ BƯỚC 1: MÔI TRƯỜNG & THƯ VIỆN [ĐÃ HOÀN THÀNH ✅]            │
  │ • Tạo môi trường ảo Python 3.10 (.venv) bằng `uv`.          │
  │ • Cài đặt 113 thư viện (fastapi, scikit-learn, pandas...).  │
  │ • Sanity Check import thành công 100%.                      │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ BƯỚC 2: BỘ DỮ LIỆU HUẤN LUYỆN (DATASET PREPARATION) [TIẾP THEO]│
  │ • Tạo thư mục `backend-hpc/ml/dataset/`.                    │
  │ • Viết script `generate_dataset.py` sinh 2.000 mẫu sinh viên│
  │   chuẩn (`students_training.csv`).                          │
  │ • Đặc trưng: Điểm môn đại cương + 6 điểm Holland RIASEC.    │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ BƯỚC 3: HUẤN LUYỆN & ĐÁNH GIÁ MÔ HÌNH ML (TRAIN & EVALUATE) │
  │ • Viết và chạy `backend-hpc/ml/train.py`.                   │
  │ • Huấn luyện: RandomForestClassifier + GradientBoosting.     │
  │ • Đánh giá: Accuracy, Precision, Recall, F1-Score (> 88%).  │
  │ • Xuất file checkpoint: `ml/models/career_classifier.joblib`.│
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ BƯỚC 4: TÍCH HỢP MODEL VÀO ĐỘNG CƠ ML (`ml_engine.py`)     │
  │ • Nạp file `career_classifier.joblib` vào `ml_engine.py`.   │
  │ • Kết hợp 2 trong 1:                                        │
  │   - Xác suất thống kê chuyên ngành từ mô hình Train (%).     │
  │   - Tọa độ biểu đồ Radar 6 trục & Phân rã 3 nhóm kỹ năng.  │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ BƯỚC 5: TẦNG LOCAL MODEL & RAG (`rag_service.py`)           │
  │ • Khởi tạo ChromaDB lưu khung chương trình đào tạo của trường│
  │ • Cấu hình kết nối Ollama Qwen 2.5 (GPU RTX 4060).          │
  │ • Viết cơ chế Rule-based Fallback chống crash khi tắt Ollama│
  │ • Hoàn thiện logic Streaming Chatbot (Server-Sent Events).  │
  └──────────────────────────────┬──────────────────────────────┘
                                 │
                                 ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ BƯỚC 6: KHỞI CHẠY SERVER & KIỂM THỬ TOÀN DIỆN (E2E & SMOKE) │
  │ • Khởi động máy chủ: `uvicorn main:app --port 8000`.        │
  │ • Kiểm thử thực tế 6 Endpoints qua Swagger UI (/docs).      │
  │ • Viết bộ kiểm thử tự động `tests/test_backend.py`.         │
  │ • Đồng bộ Git hoàn tất lên repo `majormatch-backend-hpc`.   │
  └─────────────────────────────────────────────────────────────┘
```

---

## TIẾN ĐỘ THỰC TẾ
- [x] **Bước 1**: Môi trường & Thư viện (Hoàn thành 11/09/2026)
- [x] **Bước 2**: Bộ dữ liệu huấn luyện `students_training.csv` & `DATA_PROVENANCE.md` (Hoàn thành 13/09/2026 - 22/09/2026)
- [x] **Bước 3**: Quy trình ML Pipeline 6 bước (`01_review_data.py` -> `06_advanced_ensemble.py`) & Checkpoint `.joblib` (Hoàn thành 22/09/2026)
- [ ] **Bước 4**: Tích hợp Model vào `ml_engine.py`
- [ ] **Bước 5**: Tầng Local Model & RAG Fallback
- [ ] **Bước 6**: Khởi chạy Server, Swagger Test & Đồng bộ Git

## EC2 Gateway Delivery (18/10/2026)
- [x] CI kiểm tra cú pháp và luồng API trên cơ sở dữ liệu tạm.
- [x] Workflow deploy gateway trên EC2 sau khi merge vào `main`, có backup và health check.
- [ ] Bảo vệ các API quản trị và hồ sơ bằng xác thực phía server trước khi dùng dữ liệu sinh viên thật.
- [ ] Giám sát dung lượng ổ đĩa, chính sách giữ bản backup và kiểm thử khôi phục dữ liệu định kỳ.



## Evidence-only document ingestion — 2026-12-02
- [x] Replace fail-to-success upload/assessment fallback with actionable errors.
- [x] Extract full-document PDF text and support local Vietnamese/English OCR.
- [x] Preserve unknown GPA and disclose missing fields; forward the correct learner ID.
- [ ] Evaluate OCR/extraction recall against a consented, annotated real-CV dataset; synthetic regression tests are not an accuracy benchmark.
- Runtime: install Tesseract with vie+eng language data, pypdfium2 and Pillow. Optional OCR_TESSDATA_DIR / TESSERACT_CMD / OCR_LANGUAGES select local resources. No CV text is sent to a cloud OCR service.

## VKU curriculum assistant: source RAG and QLoRA — 2026-12-11
- [x] Collect VKU catalog/Drive manifests and create the 113-row provenance/content review ledger.
- [x] Audit local source and extraction file presence/hashes for all 113 ledger rows; 113/113 raw files and all 112 available extraction outputs match. One legacy `.doc` remains unextracted; five PDFs retain eight no-text pages flagged after visual inspection found no legible curriculum rows.
- [x] Add source-hash-checked RAG indexing for human-approved passages, explicit Ollama embeddings, and program/cohort-filtered chat retrieval.
- [x] Generate a narrow 1,200-example DOCX course-code/title SFT dataset; group repeated course codes across cohorts into disjoint train/validation/held-out sets.
- [x] Add a constrained Qwen2.5-7B NF4 QLoRA runner, held-out comparison script, and Git-ignored local training environment.
- [x] Train on the corrected course-code-disjoint split (955/120/125 examples; 346/43/43 course-code groups). QLoRA completed 3 epochs / 360 optimizer steps. Local adapter and manifest: `artifacts/vku-qlora/20261210T222659Z/`; validation loss `8.2463e-05`. Earlier failed attempts and why their results were excluded are recorded in `DEVELOPMENT_JOURNAL.md`.
- [x] Record the completed run manifest, validation loss, held-out comparison, and hardware/package versions. Run metadata records the Qwen2.5-7B-Instruct revision, RTX 4060 8 GB, and Python/PyTorch/Transformers/TRL/PEFT/bitsandbytes versions. The local adapter is Git-ignored.
- [x] Compare base Qwen + retrieved evidence against QLoRA Qwen + the same evidence on all 125 held-out examples. Mechanical exact code/title match: 92.8% -> 96.8%; citation match: 1.6% -> 100%; evidence-unsupported course-code mentions: 1.6% -> 0%. The set is auto-verified, not human-reviewed; source documents overlap across splits, so this is a pipeline result, not an academic accuracy claim. Local report: `artifacts/vku-qlora-evaluation/20261211T003030Z.json`.
- [ ] Build and human-review an independent fact/citation/abstention evaluation set. The completed held-out run does not include human assessment or a true no-answer/wrong-cohort benchmark.
- [ ] Review VKU course/program discrepancies and `7480201DT` coverage; approve source records before importing any RAG passages.
- [x] Keep the deployed Ollama model unchanged; `serving_model_switched=false` in the training manifest. Adapter export and serving integration remain deferred pending human evaluation and corpus approval.
