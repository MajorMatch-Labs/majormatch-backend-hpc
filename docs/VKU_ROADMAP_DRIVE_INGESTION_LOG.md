# Nạp học phần VKU và kiểm thử tạo lộ trình local

Ngày thực hiện: 13/12/2026.

Xem [nhật ký hậu kiểm 11 tệp Drive](./VKU_DRIVE_FOLLOWUP_LOG.md) cho đợt bổ sung sau lượt nạp ban đầu.

## Phạm vi và quyết định rà soát

- Đã đối chiếu SHA-256 của 113 nguồn trong bộ dữ liệu local, gồm 64 tệp Drive và 49 PDF từ danh mục VKU. Tất cả 56 DOCX từ Drive có bản trích xuất khớp các đoạn văn và dòng bảng OOXML của tệp gốc. Với 49 PDF trong danh mục, 40 bản trích xuất khớp lớp chữ của PDF và 9 bản còn cần xem lại chữ hoặc OCR trước khi duyệt ở cấp học phần.
- Duyệt **53/64 tệp Drive** sau khi kiểm tra ngành, khóa và xuất xứ. Mỗi tài liệu có mã nguồn riêng, giữ nguyên văn bằng, hướng đào tạo, mã chương trình trong nguồn và vị trí dòng. Hai tài liệu An toàn thông tin khóa 2024 và 2026 dùng năm ghi trong tên tệp Drive VKU vì phần đầu tài liệu chưa ghi rõ khóa tuyển sinh.
- Giữ chờ **11 tệp Drive**. Ba DOCX được đặt tên khóa 2026 có phần đầu ghi 2025 hoặc chưa xác nhận khóa 2026: Kỹ thuật phần mềm ô tô, Công nghệ tài chính và Kỹ sư Trí tuệ nhân tạo hướng Phân tích dữ liệu. Đã xem 35 trang của bảy PDF scan. Sáu tệp là danh mục tương đương/thay thế có bảng trải nhiều khóa hoặc hướng đào tạo. Một tệp là CTĐT Quản trị kinh doanh khóa 2020, có dòng thiếu mã học phần. Cần đối chiếu từng ô trước khi dùng các bảng này. Tệp Word `.doc` Quản trị kinh doanh khóa 2021 có bản chuyển đổi thử; chưa xác minh đầy đủ với bản gốc.
- [Manifest 53 nguồn đã duyệt](../data_sources/vku-curricula/review/DRIVE_REVIEW_2026-12-13.csv) lưu liên kết, mã băm nguồn và bản trích xuất. [Kết quả từng tệp Drive](../data_sources/vku-curricula/review/DRIVE_REVIEW_2026-12-13.json) ghi cả các tệp còn chờ. Tài liệu gốc, bản trích xuất và cơ sở dữ liệu Chroma nằm trên máy local.

## Nạp dữ liệu

- Kho lộ trình `vku_official_curricula_v1` có **4.703 bản ghi học phần**. Mỗi bản ghi giữ mã, tên, tín chỉ tổng, thông tin cột tiên quyết và nguồn có vị trí dòng. Các mã có dữ kiện mâu thuẫn ngay trong cùng tài liệu được bỏ khỏi kho lộ trình để tránh tự chọn một giá trị.
- Kho chat `vku_curriculum_documents_v1` có **14.895 đoạn trích** từ 53 tài liệu đã duyệt. Tra theo mã học phần, văn bằng và khóa khi xác định được. Với nhiều bản CTĐT có khả năng phù hợp, hệ thống yêu cầu làm rõ văn bằng hoặc tên tài liệu. Cả hai kho dùng Ollama `bge-m3` cho embedding. Đối chiếu ID và metadata trong Chroma với manifest không tìm thấy bản ghi thiếu, thừa hoặc sai metadata trong các nguồn đã nạp.
- Luồng lộ trình gắn hướng nghề nghiệp Web Fullstack (`SE_FULLSTACK`), khóa 2023, với đúng tệp Cử nhân CNTT VKU mã nguồn `drive:1hz_FxxpkIWn5lMjbEgk5QqYpZcSJ9Pe9`. Các tài liệu khác được nạp dưới mã nguồn riêng. Mỗi liên kết từ hướng nghề nghiệp sang một chương trình VKU cần được kiểm tra riêng trước khi kích hoạt trong giao diện.

## Kiểm thử Qwen thật

- Cổng `3000` trả lộ trình qua Gateway và HPC trên máy local. Ollama dùng `qwen2.5:7b-instruct-q4_k_m` cho endpoint lộ trình. Bài kiểm thử đăng ký tài khoản thử không có bảng điểm hay hồ sơ. Tất cả học phần trả về lấy từ kho VKU đã duyệt.
- Kết quả cuối của lượt tạo lộ trình qua cổng `3000`: **26,56 giây**, 3 giai đoạn, 6 học phần có nguồn. Gateway lưu theo sinh viên và ngành, lượt đọc lại trả cùng dữ liệu, gồm khóa, liên kết và vị trí dòng. Điểm sẵn sàng để trống vì tài khoản thử thiếu dữ liệu đánh giá.

| Giai đoạn | Mã và tên học phần theo tài liệu |
| --- | --- |
| Nền tảng | CS1002 Lập trình cơ bản, CS2009 Công nghệ và lập trình web |
| Ứng dụng | CS2001 Lập trình hướng đối tượng, CS2004 Lập trình mạng |
| Thực hành | CS2008 Thiết kế web, CS2012 Đồ án cơ sở 1 |

- Trong lần đầu, proxy Next.js đóng kết nối sau 30 giây. Gọi thẳng Gateway mất 77,72 giây. Sau khi nâng thời gian chờ proxy lên 295 giây, lượt thử qua cổng `3000` với prompt cũ mất 80,27 giây. Prompt ngắn hơn và việc backend điền trường trực tiếp từ nguồn cho kết quả 26,56 giây ở lượt cuối. Đây là số đo từng lượt trên máy local.
- Kiểm tra mã `AI2014` ở CTĐT Cử nhân CNTT 2023 tìm đúng `body.table.3.row.80`. Câu hỏi CNTT khóa 2023 chưa nói rõ văn bằng trả yêu cầu làm rõ. Tra theo mã ở An toàn thông tin 2025, Kỹ thuật máy tính 2021, Trí tuệ nhân tạo 2023 và FinTech 2025 trả đúng tài liệu của từng ngành và khóa. Backend vượt qua 42 bài kiểm thử. Frontend vượt qua TypeScript và 11 bài kiểm thử nhắm vào lộ trình, hồ sơ.

## Chạy lại

Từ `backend-hpc/`, chạy sau khi đã có bản gốc và bản trích xuất khớp manifest. Đặt `OLLAMA_BASE_URL` nếu Ollama nghe ở cổng khác cổng mặc định.

```powershell
python scripts/import_vku_curriculum.py --review-manifest data_sources/vku-curricula/review/DRIVE_REVIEW_2026-12-13.csv --skip-indexed
python scripts/index_vku_documents.py --review-manifest data_sources/vku-curricula/review/DRIVE_REVIEW_2026-12-13.csv --skip-indexed
New-Item -ItemType Directory -Force artifacts/vku-review | Out-Null
python tests/live_vku_roadmap.py --base http://127.0.0.1:3000 --output artifacts/vku-review/roadmap-qwen-final.json
```
