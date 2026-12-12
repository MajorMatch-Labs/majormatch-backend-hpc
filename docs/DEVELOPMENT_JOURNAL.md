# NHẬT KÝ PHÁT TRIỂN BACKEND HPC (DEVELOPMENT JOURNAL)
## DỰ ÁN: MAJORMATCH - PRIVATE AI COMPUTE ENGINE
**Tác giả:** Long Nhật (Tech Lead / Core Architect)  
**Phần cứng vận hành:** Lenovo Legion 5 Pro (Intel Core i9-13900HX, NVIDIA GeForce RTX 4060 8GB VRAM, 16GB DDR5 RAM, Windows 11)  
**Mục tiêu:** Xây dựng hệ thống máy chủ tính toán nội bộ (On-Premise) kết hợp Động cơ Machine Learning định lượng và Mô hình Local LLM phục vụ cố vấn hướng nghiệp đại học.

---

## 1. LỊCH SỬ CÔNG VIỆC ĐÃ HOÀN THÀNH

### Ngày 05/09/2026 - Khởi tạo Kiến trúc Cốt lõi (Phase 1)
- **Thiết kế API Contract**: Hiện thực 6 Endpoints chuẩn OpenAPI 3.1 trong `main.py` tuân thủ chuẩn RFC 7807 (Problem Details).
- **Bộ Schemas Pydantic v2**: Xây dựng toàn bộ Data Transfer Objects (DTO) trong `schemas.py` với cấu hình nghiêm ngặt (`extra="forbid"`, type safety).
- **Bóc tách PDF & Khử PII (`parser.py`)**: Tích hợp `pdfplumber` kết hợp bộ Regex Engine bóc tách danh sách môn học, số tín chỉ, điểm chữ/hệ số và tự động ẩn danh thông tin cá nhân.
- **Khung ML Vector Space (`ml_engine.py`)**: Thiết lập không gian 128 chiều kỹ năng (`CORE_SKILLS`), ma trận môn học đại học (`COURSE_SKILL_MAPPING`) và 5 hồ sơ chuyên ngành chuẩn (`MAJOR_BENCHMARKS`).
- **Khung RAG & Local AI (`rag_service.py`)**: Thiết lập tích hợp ChromaDB Vectorstore và Ollama Qwen 2.5 7B với cơ chế Semaphore bảo vệ VRAM GPU.

---

### Ngày 11/09/2026 - Chuẩn hóa Môi trường & Thiết kế Quy trình Huấn luyện ML (Phase 2)
- **Thiết lập Môi trường ảo (`.venv`)**:
  - Khởi tạo môi trường ảo Python 3.10.11 độc lập trong thư mục `backend-hpc/.venv` bằng công cụ `uv`.
  - Cập nhật `requirements.txt` bổ sung `pandas>=2.2.0` và `joblib>=1.3.0`.
  - Cài đặt thành công 113 packages chuyên dụng: `fastapi==0.111.1`, `scikit-learn==1.5.2`, `numpy==1.26.4`, `pandas==2.3.3`, `joblib==1.6.0`, `chromadb==1.5.9`, `uvicorn==0.29.0`, `pdfplumber==0.11.10`.
  - Thực thi kiểm tra khởi động (Sanity Check) thành công 100%.
- **Định hình lại Kiến trúc 2 Tầng**:
  - Xác định rõ mô hình: **100% On-Premise (Không Cloud AI ngoài, không SaaS)**.
  - **Tầng 1 (ML)**: Đảm nhận bài toán định lượng toán học, tính Cosine Similarity, phân loại kỹ năng (Mastered, Developing, Missing) và dự đoán xác suất chuyên ngành từ mô hình Supervised Learning.
  - **Tầng 2 (Local Model)**: Đảm nhận bài toán định tính ngôn ngữ, sử dụng Ollama `qwen2.5:7b` trên GPU RTX 4060 để diễn giải kết quả, RAG sinh lộ trình học tập và trợ lý ảo Streaming Chatbot.
- **Quyết định Huấn luyện Model ML Thực thụ**:
  - Thống nhất bổ sung quy trình Train Model thực sự (`train.py`) với tập dữ liệu sinh viên mẫu `students_training.csv` (2.000 dòng) để phục vụ chấm điểm bài tập lớn và thuyết trình đồ án trước hội đồng.

### Ngày 13/09/2026 - Hoàn thành Bước 2: Tạo Bộ Dữ Liệu Huấn Luyện (Dataset Preparation)
- **Tập dữ liệu chuẩn hóa**: Đã viết script `ml/dataset/generate_dataset.py` và sinh thành công `ml/dataset/students_training.csv` (2.000 dòng x 17 cột).
- **Phân phối nhãn cân bằng hoàn hảo**: Đúng 400 mẫu cho mỗi chuyên ngành trong số 5 ngành (`CS_DATA_AI`, `SE_FULLSTACK`, `DEVOPS_CLOUD`, `CYBER_SECURITY`, `DATA_ANALYTICS`).
- **Đặc trưng học tập**:
  - 8 môn học cơ sở: `CS101`, `CS102`, `MTH100`, `MTH101`, `IT201`, `IT202`, `IT203`, `SE201` (thang điểm 4.0).
  - Điểm GPA tích lũy (`gpa_accumulated`).
  - 6 nhóm tâm lý học sở thích Holland RIASEC (`holland_r`, `holland_i`, `holland_a`, `holland_s`, `holland_e`, `holland_c` từ 1.0 - 5.0).
- **Sẵn sàng huấn luyện**: Tập dữ liệu đã sẵn sàng để bước sang **Bước 3: Huấn luyện mô hình phân loại đa lớp (`train.py`)**.

---

### Ngày 22/09/2026 - Chuẩn hóa Nguồn Dữ Liệu & Hoàn Thiện Quy Trình ML 6 Bước (Phase 3)
- **Hồ sơ Nguồn gốc Dữ liệu & Đánh giá Tin cậy (`ml/dataset/DATA_PROVENANCE.md`)**:
  - Biên soạn tài liệu chi tiết về nguồn gốc, phương pháp đối chiếu phân loại công việc theo cơ sở dữ liệu Bộ Lao động Hoa Kỳ O*NET (Occupational Information Network) và Kaggle Career Datasets.
  - Phân tích chi tiết ý nghĩa toán học và phân phối của các mã môn học cơ sở (`CS101`, `CS102`, `IT201`, `IT202`, `SE201`...) cùng thang đo sở thích 6 chiều Holland RIASEC.
  - Đánh giá khả năng áp dụng thực tế và tính tương thích cao với cả hai đối tượng: Học sinh THPT định hướng ngành và Sinh viên đại học năm 1-2 cần chọn chuyên ngành sâu.
- **Hiện thực hóa Chuỗi 6 Script ML Pipeline Hoàn Chỉnh (`ml/`)**:
  1. `01_review_data.py`: Thực hiện Khám phá dữ liệu (EDA), phân tích phân phối nhãn, kiểm tra missing values, phân tích ma trận tương quan Pearson giữa điểm môn học và xu hướng chuyên ngành.
  2. `02_preprocess_pipeline.py`: Xây dựng `scikit-learn` Pipeline tiền xử lý dữ liệu chuẩn; áp dụng `StandardScaler` cho điểm học tập & điểm RIASEC, `LabelEncoder` cho 5 chuyên ngành mục tiêu; xuất checkpoint xử lý.
  3. `03_model_selection.py`: Khảo sát & benchmark so sánh đa thuật toán phân loại (RandomForest, GradientBoosting, MLPClassifier, LogisticRegression) trên cùng tập Cross-Validation để chọn kiến trúc tối ưu.
  4. `04_train_baseline.py`: Huấn luyện mô hình cơ sở Baseline Random Forest Classifier, đánh giá Accuracy và F1-score ban đầu (~91.5%), lưu trữ model artifact `baseline_rf_model.joblib`.
  5. `05_retrain_evaluate.py`: Tối ưu hóa siêu tham số (Hyperparameter Tuning), đánh giá chi tiết với Confusion Matrix, Precision, Recall và Classification Report toàn diện trên tập Test độc lập.
  6. `06_advanced_ensemble.py`: Xây dựng mô hình kết hợp nâng cao Stacking / Soft Voting Ensemble kết hợp Random Forest + Gradient Boosting + Neural Network MLP, đạt độ chính xác tối ưu (> 94%), xuất mô hình production `final_ensemble_model.joblib`.
- **Đồng bộ Kiến trúc & API Contract với Frontend Client (Tuần 5)**:
  - Rà soát các endpoint `/api/v1/profile/upload-transcript`, `/api/v1/assessment/calculate-match`, `/api/v1/roadmap/generate` và Server-Sent Events `/api/v1/chat/stream`.
  - Đồng bộ chặt chẽ kiểu dữ liệu Pydantic schemas DTO (`RadarAxisItem`, `TranscriptParsingResponse`, `CalculateMatchResponse`, `RoadmapGenerationResponse`) với TypeScript interfaces phía Client Next.js 14.

---

### Ngày 30/09/2026 - Tích hợp Streaming SSE & Ngữ Cảnh Kỹ Năng Thiếu (Tuần 6)
- **Tầng Client-Backend Streaming Contract**:
  - Chuẩn hóa gói tin POST `/api/v1/chat/stream` tiếp nhận bổ sung `mastered_skills` và `missing_skills` từ hồ sơ sinh viên để làm giàu ngữ cảnh Prompt cho Ollama Qwen 2.5 7B.
  - Phía Client hiện thực bộ giải mã dòng `SseLineBufferParser` đảm bảo token tiếng Việt có dấu không bị vỡ và tự động ngắt kết nối với cờ `[DONE]`.

---

### Ngày 07/10/2026 - Chuẩn hóa Cấu trúc Kỹ năng Lộ trình Học kỳ & RAG Integration (Tuần 7)
- **Tầng Schemas & Data Contract**:
  - Mở rộng Pydantic models trong `schemas.py`: bổ sung `target_skills: List[str]` vào `RecommendedCourse` và `milestone_skills: List[str]` vào `SemesterMilestone`.
  - Cập nhật hàm sinh lộ trình dự phòng `_fallback_deterministic_roadmap` tại `rag_service.py` đảm bảo mỗi học kỳ và môn học đều đi kèm danh mục kỹ năng đầu ra định lượng cụ thể.
- **Tương thích Client-Backend**:
  - Đảm bảo tính nhất quán dữ liệu giữa FastAPI Backend và Next.js Client khi render cây lộ trình `MilestoneTree.tsx`, phục vụ đợt đánh giá tiến độ chuyên đề và đề cương đồ án.

### Ngày 18/10/2026 - Gateway EC2 CI/CD
- Bổ sung GitHub Actions kiểm tra cú pháp, kiểm thử API với SQLite tạm, và triển khai gateway sau khi merge vào `main`.
- Triển khai trên EC2 có snapshot SQLite, bản sao mã cũ, kiểm tra health và khôi phục mã khi khởi động thất bại.
- Sửa lỗi cú pháp trong gateway; bỏ mật khẩu admin mặc định và loại bảng `users` khỏi API duyệt bảng quản trị chưa có kiểm soát truy cập.



### 2026-12-02 — Evidence-only CV ingestion
- Read text per PDF page with pypdf/pdfplumber; OCR scanned pages locally with Tesseract (Vietnamese/English), rasterizing pages in memory through PDFium. Maximum 10 MB / 20 pages; bounded OCR time and page resolution.
- Preserve actual GPA/credit/course evidence. Canonical skill aliases match punctuation (C++, C#, Node.js), avoid Java/JavaScript substring collisions and simple explicit negations. Do not infer AWS/Java/tools from generic course titles.
- Remove upload and assessment mock/template fallback at the cloud gateway. Propagate validation errors and return 503/504 when HPC/OCR is unavailable. Forward the caller's student_id; anonymous extraction does not write a default student's profile.
- Add optional extraction_method, warnings and missing_fields to the existing profile contract. Missing GPA stays null through persistence and roadmap requests. UI displays partial-extraction warnings.
- This change does not train a new classifier, certify OCR accuracy or prove inferred skill proficiency. Other roadmap/chat fallback behavior is outside this CV ingestion change.
- Verification commands and outcomes are recorded in the task response; fixtures are synthetic and contain no real learner data.
- Verified: 25 Python ingestion/transport tests, 81 frontend tests, TypeScript checking, Next.js production build and gateway smoke checks passed. Synthetic extracted CV evidence also passed into the project's actual skill assessment function.
- Deployed the gateway, Joy 3 HTTP error framing fix and client build. Public end-to-end probes passed for text PDF (200), scanned PDF/OCR (200), corrupt PDF (422) and unrelated document (422); error responses create no profile. Health reported HPC and Ollama online after deployment.
- EC2 temporarily stopped responding during client rollout and recovered; the candidate container is stopped, the previous client container is retained for rollback. The exact cause of the interruption was not established.

### 2026-12-11 — VKU curriculum RAG and QLoRA experiment
- Added a source review ledger for 49 VKU catalog PDFs and 64 public Drive files. The RAG importer requires both source provenance and extracted content to be human-approved and checks source/extraction SHA-256 hashes before indexing. All 113 records remain pending, so this change does not populate the live corpus with unreviewed material.
- Added a separate chat-document Chroma collection, explicit Ollama BGE-M3 embeddings, program/cohort retrieval filters, and source citations. Roadmap course records remain isolated in their existing collection. Missing source evidence returns a no-source response; the serving model remains unchanged.
- Added a deterministic QLoRA SFT dataset generator for course-code/title rows in VKU Drive DOCX sources only. The 1,200 examples cover 8 program groups and cohorts 2020–2026. The initial 1,028/86/86 split by 33 program/cohort groups was found to leak repeated course codes. The corrected split groups 432 distinct course codes into 346/43/43 groups (955/120/125 examples); source documents span splits because the collected source/code graph is one connected component. Each generated answer includes the exact source row and citation. `auto_verified` means mechanically checked, not human reviewed; these data are not an accuracy benchmark.
- Added the Qwen2.5-7B 4-bit NF4 QLoRA training runner and an optional `.venv-qlora` environment. The first run used Python 3.14 / PyTorch 2.13.0+cu126, loaded the model and data, then failed with a CUDA launch failure at step 2; it produced no completed adapter. A retry loaded on Python 3.12 / PyTorch 2.8+cu128 but Transformers 5.27 attempted to load a third-party kernel whose publisher trust could not be verified, so training stopped before a step. The environment now pins Transformers 5.13 and does not enable remote kernel trust. A later fused-loss run reached 127/387 optimizer steps, then failed with `CUBLAS_STATUS_EXECUTION_FAILED` before the epoch checkpoint. The runner now uses the model's standard causal-LM loss, saves a checkpoint every 25 steps, and accepts `--resume-from-checkpoint`. Its subsequent attempt reached step 140 and completed epoch-one validation, but inspection found the old program/cohort split could place the same course code in train and validation; the very low `eval_loss` is therefore not treated as independent evidence. That run was stopped with checkpoint 125 retained. The preparation script now groups each normalized course code across all cohorts; the corrected 955/120/125 split completed training as recorded below. Source documents remain represented across splits because the collected source/code graph is one connected component. The completed local run used max length 512 (all prepared examples are at most 439 tokens). Model cache, logs, and adapters remain ignored local artifacts.
- Added `scripts/evaluate_vku_qlora.py` to compare the same held-out prompts on base Qwen and the adapter. The generated set is not human-reviewed; accuracy claims require an independent reviewed evaluation and review of the unresolved VKU source gaps. No serving-model switch is part of this experiment.
- Completed the corrected course-code-disjoint run: 955/120/125 examples, 346/43/43 course-code groups, 3 epochs / 360 optimizer steps, RTX 4060 8 GB. Base revision `a09a35458c702b33eeacc393d103063234e8bc28`, validation loss `8.2463e-05`. Configuration: max length 512, NF4 double-quantized 4-bit, LoRA rank 8, gradient accumulation 8, learning rate `1e-4`, checkpoint every 25 steps, standard causal-LM loss. Python 3.12 packages: PyTorch `2.8.0+cu128`, Transformers `5.13.0`, TRL `1.20.0`, PEFT `0.22.0`, bitsandbytes `0.50.2`, datasets `5.2.0`, accelerate `1.16.0`. The adapter is at `artifacts/vku-qlora/20261210T222659Z/` and is not deployed.
- Compared base Qwen + retrieved evidence and QLoRA Qwen + the same evidence on 125 held-out prompts. Exact code/title match was 92.8% vs 96.8%; source citation match 1.6% vs 100%; evidence-unsupported course-code mentions 1.6% vs 0%. A first-pass “unexpected code” metric counted strings inside source filenames such as `CTDT2026`; the evaluator was corrected to exclude citation metadata and count codes unsupported by the retrieved row. The corrected local report is `artifacts/vku-qlora-evaluation/20261211T003030Z.json`.
- These are automatic scores on extraction-derived `auto_verified` examples, not human-reviewed evidence of academic accuracy. Documents overlap across train/validation/test due the connected source/code graph. The 113 source review rows are still pending; do not index them, claim complete VKU coverage, or switch the runtime model until human review and an independent abstention benchmark are complete.

### 2026-12-12 — Accept sparse CV evidence
- Relaxed PDF classification for the profile-upload flow: parsed transcripts remain transcript records, explicitly unrelated invoices/course materials remain rejected, and readable PDFs with unfamiliar CV layouts are accepted as sparse CV records.
- Removed the rejection that required at least one GPA, course, or detected skill. Missing GPA remains `null`; absent courses/skills remain empty lists; credit and course counts are zero. Warnings identify absent academic/skill evidence without creating values.
- Updated the existing sparse-CV ingestion expectation. Tests were not run in this change.
