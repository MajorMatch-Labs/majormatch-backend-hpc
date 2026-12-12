# Qwen fine-tune VKU trên Ollama local

## Tra cứu học phần

Khi câu hỏi nêu mã học phần, ngành và khóa tuyển sinh, HPC đọc trực tiếp dòng khớp trong kho VKU. Nếu thiếu dòng hoặc có nhiều bản chương trình phù hợp, chat yêu cầu làm rõ hoặc báo thiếu dữ liệu. Mỗi câu trả lời có nguồn xác minh được gắn vị trí tài liệu từ kho. Các câu hỏi khác vẫn đi qua bước chọn công cụ.

## Xuất và cấu hình

- Model nền là Qwen2.5-7B-Instruct, revision `a09a35458c702b33eeacc393d103063234e8bc28`. Adapter lấy từ lượt `20261210T222659Z`.
- Chạy `scripts/merge_vku_adapter.py BASE ADAPTER OUTPUT` bằng venv QLoRA. Script gộp theo shard Safetensors để giảm RAM đỉnh.
- Với llama.cpp `b13171` và các thư viện chuyển đổi trong venv, chạy `python convert_hf_to_gguf.py OUTPUT --outtype f16 --outfile majormatch-vku-f16.gguf` rồi `llama-quantize majormatch-vku-f16.gguf majormatch-vku-q4_k_m.gguf Q4_K_M 6`.
- Tạo Modelfile cạnh tệp GGUF với dòng `FROM ./majormatch-vku-q4_k_m.gguf`. Chạy `ollama create majormatch-vku:q4_k_m -f Modelfile.vku` và đặt `MAJORMATCH_VKU_OLLAMA_MODEL=majormatch-vku:q4_k_m` trên HPC. Đặt `OLLAMA_HOST` cho CLI và `OLLAMA_BASE_URL` cho HPC nếu dùng cổng local khác mặc định.
- Giữ hai ID model đang dùng trên giao diện. HPC ưu tiên tag Ollama của fine-tune khi đã cấu hình. Khi bỏ cấu hình tag, môi trường có thể dùng lại PEFT nếu đã cài đủ model và adapter.

Quy trình xuất dùng toàn bộ trọng số nền đúng revision và adapter đã huấn luyện. Các trọng số xuất và kết quả thô được lưu trong thư mục artifacts local.

## Kiểm thử local ngày 13/12/2026

- Ollama báo kiến trúc Qwen2, 7,6 tỷ tham số, lượng tử hóa `Q4_K_M`. Tệp GGUF có 4.683.073.632 byte, SHA-256 `e81d09c146ea4b3dde3d99be73f4c0dcc880a5ed57358ba3632d09e3df08610e`.
- `python tests/live_qwen_chat_comparison.py --output artifacts/vku-review/qwen-gguf-local-comparison.json` gửi cùng câu hỏi DE1001 qua cổng 3000. Mỗi model có một lượt nạp nguội và hai lượt đã nạp, kiểm tra bằng Ollama `/api/ps`. Đo từ lúc gọi API đến token đầu và đến khi SSE đóng, gồm tra cứu và sinh câu trả lời.

| Model | Token đầu nguội | Xong nguội | Token đầu đã nạp | Xong đã nạp |
| --- | ---: | ---: | ---: | ---: |
| Qwen gốc | 10,797 s | 11,297 s | 0,203–0,282 s | 0,781–0,813 s |
| Qwen fine-tune GGUF | 8,125 s | 11,187 s | 0,172–0,188 s | 3,265–3,375 s |

Cả 6 lượt bỏ bước phân loại bằng Qwen và trả lời đúng Tin học đại cương, 3 tín chỉ. Nguồn là CTĐT Quản trị kinh doanh khóa 2021, vị trí `body.table.4.row.4`. Fine-tune sinh thêm nội dung bảng nên mất thêm thời gian để hoàn tất ở lượt đã nạp. Giao diện gom dòng nguồn trùng. Kết quả chỉ mô tả câu hỏi thử trên một máy. Bộ kiểm thử backend vượt qua 43 bài.

## Đo lại sau khi rút gọn câu trả lời

Hai model Ollama dùng cùng cách đưa nguồn vào prompt. Với tra cứu theo mã, prompt giới hạn nội dung ở các trường được hỏi và Ollama dừng khi model bắt đầu chép bảng hoặc ghi nguồn. Backend thêm một trích dẫn xác minh ở cuối.

| Model | Token đầu nguội | Xong nguội | Token đầu đã nạp | Xong đã nạp |
| --- | ---: | ---: | ---: | ---: |
| Qwen gốc | 8,938 s | 9,453 s | 0,219–0,844 s | 0,719–1,344 s |
| Qwen fine-tune GGUF | 8,157 s | 9,329 s | 0,188–0,828 s | 1,016–1,593 s |

Cả 6 lượt DE1001 trả đúng tên và tín chỉ trong một câu, với đúng một nguồn ở cuối. Fine-tune hoàn tất lượt đã nạp trong 1,016–1,593 giây, so với 3,265–3,375 giây ở phép đo trước. Bộ test backend vẫn qua 43 bài. Kết quả SSE thô lưu local tại `artifacts/vku-review/qwen-gguf-concise-comparison.json`.
