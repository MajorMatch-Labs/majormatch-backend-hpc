# Rà soát 11 nguồn VKU còn lại

Ngày 13/12/2026. Các bản JSONL hậu kiểm nằm trong `data_sources/vku-curricula/extracted_drive/`, có đuôi `.reviewed.jsonl`. [Manifest nạp bổ sung](../data_sources/vku-curricula/review/DRIVE_FOLLOWUP_2026-12-13.csv) lưu liên kết, mã băm và phạm vi từng bản.

Chroma local nhận thêm 113 học phần và 349 đoạn tài liệu bằng Ollama `bge-m3`.

| Tệp | Kết quả |
| --- | --- |
| Quản trị kinh doanh 2021, Word `.doc` | Hai lần chuyển đổi từ tệp gốc bằng Microsoft Word cho cùng 333 bản ghi. PDF danh mục VKU xác nhận khóa và bốn chuyên ngành. Loại hai dòng chứa mã DE2166 và DE2178 vì tra mã nguyên dạng trong lớp chữ PDF chưa thấy. Lưu 331 bản ghi JSONL với vị trí trong bản Word chuyển đổi. Hai mã DE2022 và DE2024 có dữ kiện mâu thuẫn trong bảng nên bộ nhập bỏ khỏi kho lộ trình. |
| Quản trị kinh doanh 2020, PDF scan | Nạp vào kho tài liệu các đoạn đã đối chiếu ở trang PDF 1, 3, 6 và 10. Bảng để trống mã học phần nên chưa nạp vào kho lộ trình. Các dòng chưa đối chiếu vẫn chờ. |
| Tương đương/thay thế 2021, ba PDF của CNTT, Kỹ thuật máy tính và QTKD | Nạp các đoạn đã đối chiếu về phạm vi và thời điểm áp dụng. Các dòng quy đổi nhiều khóa cần đối chiếu từng cặp và ghi chú. |
| Tương đương/thay thế 2025, ba PDF của Kinh tế số và TMĐT, Khoa học máy tính, Kỹ thuật máy tính và Điện tử | Nạp các đoạn đã đối chiếu về phạm vi. Dùng 2025 như năm quyết định, không dùng làm khóa tuyển sinh. Các dòng có ô gộp, điều kiện chọn một hoặc nhiều học phần và giới hạn tín chỉ vẫn chờ xác minh. |
| Kỹ thuật phần mềm ô tô, tệp tên 2026 | Bìa ghi rõ khóa tuyển sinh riêng 2025. Bảng có thay đổi so với tài liệu K25 đã nạp, ví dụ Tiếng Anh 2 từ 2 lên 4 tín chỉ. Cần căn cứ xác định bản áp dụng trước khi dùng. |
| Công nghệ tài chính, tệp tên 2026 | Bìa ghi tháng 01/2025, chưa thấy câu xác nhận khóa 2026. Bảng có thay đổi so với tệp 2025. |
| Kỹ sư Trí tuệ nhân tạo hướng Phân tích dữ liệu, tệp tên 2026 | Bìa ghi 2025, chưa thấy câu xác nhận khóa 2026. Bảng có thay đổi về Tiếng Anh 2 và các dòng tiếng Anh nâng cao. |

Sáu phụ lục tương đương được lưu dưới nhóm `COURSE_EQUIVALENCIES` trong kho tài liệu. Luồng chat theo ngành và khóa hiện chưa tự truy vấn nhóm này. Các đoạn PDF đã nạp là bản ghi diễn giải ngắn từ ảnh đã đối chiếu, kèm số trang PDF. OCR toàn văn nằm ở bản trích xuất riêng.
