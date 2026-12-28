# ViCAMEC · Phân công nhóm 24–31/12/2026

**Mục tiêu chung** là chạy cùng bộ đánh giá, chốt số liệu ngày 28/12, kiểm tra PDF ngày 30/12 và nộp ngày 31/12. Các mốc nội bộ dưới đây là đề xuất cập nhật dựa trên [kế hoạch nhóm](Docs/implementation_plan.md) và tiến độ từng nhánh. Mỗi người làm trên nhánh cá nhân và gửi PR cho Kiên. Nhánh này dùng để đọc bảng phân công.

## Việc cần làm ngay

| Người phụ trách | Đến hết 25/12 | Bàn giao cho Kiên trước khi chạy toàn bộ ngày 27/12 |
|---|---|---|
| [Kiên · tích hợp](https://github.com/24122039Kien/NLP-CK-24TNT/tree/feat/kien/eval-pipeline) | Kiểm tra bản sửa [29dba0b](https://github.com/24122039Kien/NLP-CK-24TNT/commit/29dba0b), ghép bốn nhánh trên nhánh tích hợp, chạy test và kiểm tra ID | Cấu hình cố định, bảng theo dõi từng lần chạy, kết quả thử 20 câu mỗi tập với tệp đầu vào thực có |
| [Đăng · dữ liệu và router](https://github.com/24122039Kien/NLP-CK-24TNT/tree/feat/dang/data-preparation) | Lấy mẫu 3.000 câu Việt và 1.000 câu Trung từ hai kho đã lọc, lưu seed và ID, gán MCS theo bốn tiêu chí | Adapter router, dự đoán đủ 1.000 + 500 ID, `results/router_eval.json` với accuracy và macro-F1 trên dev |
| [Huy · SFT](https://github.com/24122039Kien/NLP-CK-24TNT/tree/feat/huy/sft) | Kiểm tra cả hai tập đánh giá sau khi dịch và phối trộn dữ liệu, xuất `results/sft_data_stats.json`, khởi chạy S1 | Adapter các giai đoạn đã hoàn thành, cấu hình, nhật ký huấn luyện và kết quả cùng 200 câu VM14K cho từng adapter |
| [Phát · RAG và KG](https://github.com/24122039Kien/NLP-CK-24TNT/tree/feat/phat/rag-kg) | Đối chiếu ID và ngữ cảnh, rà lại 50 câu đánh giá truy xuất đã được máy gán nhãn | Bốn tệp ngữ cảnh hoặc cách dựng lại, bảng precision@3 đã rà, ví dụ truy xuất và liên kết thực thể sai |

## Dữ liệu dùng chung

- Lấy bản sửa [29dba0b](https://github.com/24122039Kien/NLP-CK-24TNT/commit/29dba0b) làm mốc dữ liệu. Kiên đã có baseline nên giữ nguyên [1.000 ID VM14K](data/splits/vm14k_eval.txt) và [500 ID CMExam](data/splits/cmexam_eval.txt). CMExam đếm dòng từ 0. Không chạy `--resample`.
- Ai đã dùng bản 9019c1b hoặc 15a373c cần [tạo lại dữ liệu và kiểm tra](data/README.md#training-pools-and-compatibility-checks). Đổi nhánh Git vẫn giữ các file cục bộ trong `data/processed/`. [Báo cáo sửa lỗi](Docs/bao_cao_data_Kien_Opus5.6.md) ghi cách đối chiếu và số liệu.
- Đăng dùng `router_vi.jsonl` (9.446 câu từ kho của Kiên) và `router_zh.jsonl` (51.393 câu CMExam train). Chỉ đưa câu hỏi và lựa chọn vào prompt. Không đưa VM14K vào SFT. Huy và Phát có thể đối chiếu với `qa.jsonl` gồm 56.088 cặp QA, đồng thời kiểm tra lại tập cuối thực dùng.
- Các file dưới đây nằm trong `data/processed/`. Thay `<split>` bằng `vm14k_eval` và `cmexam_eval`. Mỗi file phải có đúng một dòng cho mỗi ID của tập tương ứng, không thừa, thiếu hay trùng ID.

| Người tạo | File | Nội dung mỗi dòng |
|---|---|---|
| Đăng | `router_<split>.jsonl` | `id`, `level` thuộc LOW, MEDIUM hoặc HIGH |
| Phát | `context_rag_<split>.jsonl` | `id`, `context` chứa các đoạn truy xuất |
| Phát | `context_kg_<split>.jsonl` | `id`, `context` chứa quan hệ hoặc ghi rõ không tìm thấy thực thể |

## Kiểm tra riêng theo vai trò

- **Kiên** giữ riêng kết quả local-q4 và fp16. Ghi model, adapter, backend, seed và thời điểm chạy. So sánh theo cặp trên cùng ID. Chạy tiếng Trung với base và chuyên gia, không áp adapter SFT tiếng Việt. Khi thiếu đầu vào, ghi rõ cấu hình rút gọn trong bảng.
- **Đăng** chia train/dev 90/10 trước khi huấn luyện. Gán lại 100 câu để tính Cohen’s κ. Giữ ngưỡng MCS 1 và 2. Đối chiếu nhãn với độ khó và B1, ghi cỡ mẫu vì nhóm Hard chỉ có 7 câu. Không dùng đáp án đánh giá để chỉnh ngưỡng.
- **Huy** kiểm tra đường dẫn mặc định trong [prepare_sft.py](https://github.com/24122039Kien/NLP-CK-24TNT/blob/d07324f/scripts/prepare_sft.py). Bản đã xem chỉ nạp một file eval và có thể tiếp tục khi thiếu file. Bổ sung kiểm tra cả hai tập, dừng khi thiếu dữ liệu và kiểm tra lại S3 sau dịch. Ghi rõ S3 đã dịch hay chưa, tỷ lệ replay và checkpoint tương ứng.
- **Phát** đã có B3 và KG-only trên local-q4. Đối chiếu trước khi quyết định chạy lại. Xác nhận từng ID của 50 câu rà thủ công, lưu số lần sửa nhãn và phân biệt kết quả máy gán với kết quả người đã rà.

## Chốt kết quả và báo cáo

| Hạn đề xuất | Người chịu trách nhiệm | Kết quả cần có |
|---|---|---|
| 27–28/12 | Kiên điều phối, cả nhóm đối chiếu | Bảng B1, B2, B3, SFT, hệ thống đầy đủ và các ablation thực chạy. Ghi accuracy, số token, thời gian, vòng judge và số chuyên gia |
| 28/12 | Đăng chủ trì, Phát và Huy hỗ trợ | Bảng lỗi theo ID, phân loại nguyên nhân và ba ví dụ cho phụ lục. Đánh dấu trường hợp thiếu bằng chứng |
| 29/12 | Đăng viết §2 và §5, Huy viết SFT trong §4, Phát rà §3 và phần RAG/KG trong §4–5, Kiên biên tập | Mỗi người bổ sung phân tích §6 của mình. Kiên chốt Abstract, §1, §7–9, giới hạn và tài liệu tham khảo |
| 30/12 | Kiên và cả nhóm | Kiểm tra số liệu khớp `results/`, build PDF ACL, thử lại hướng dẫn từ môi trường sạch và rà quyền chia sẻ |
| 31/12 | Kiên | Nộp PDF và liên kết mã nguồn, xác nhận nhóm truy cập được |

Mỗi PR ghi commit dữ liệu, lệnh chạy, số bản ghi, kết quả test và việc còn thiếu. Nếu thiếu GPU, API hoặc đầu vào, báo Kiên ngay trong ngày để ưu tiên cấu hình chạy được. Không commit khóa, dữ liệu gốc, JSONL đã xử lý hoặc trọng số mô hình.
