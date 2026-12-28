# Bàn giao dữ liệu đã đồng bộ với baseline của Kiên

**Dùng bộ ID của Kiên tại [b0ff20d](https://github.com/24122039Kien/NLP-CK-24TNT/commit/b0ff20d) cho mọi lần chạy.** Bản này thay thế hướng dẫn ở 9019c1b và 15a373c. Nếu từng chạy bản cũ, hãy [tạo lại dữ liệu](../data/README.md#training-pools-and-compatibility-checks) vì Git giữ nguyên các file JSONL cục bộ khi đổi nhánh. Không tái sử dụng nhãn, dự đoán hay ngữ cảnh tạo theo bộ ID cũ của Đăng.

## Lỗi đã sửa

Bản cũ của Đăng lấy mẫu độc lập và đánh số CMExam từ 1. Cùng seed 42 vẫn cho kết quả khác vì quy tắc lọc và lấy mẫu khác nhau. Bản sửa dùng nguyên [script của Kiên](../scripts/prepare_eval.py), [mã làm sạch](../src/vicamec/data/prepare.py), [hai danh sách ID](../data/splits) và [thống kê baseline](../results/data_stats.json). CMExam đánh số dòng từ 0, tách tiền tố train và test.

[Module chuẩn bị huấn luyện](../src/vicamec/data/prepare_training.py) chỉ đọc tập đánh giá và `vm14k_pool.jsonl`. Module kiểm tra SHA-256 của cả ba file và đối chiếu thứ tự ID trước khi lọc. Nếu câu hỏi, lựa chọn, đáp án hoặc thứ tự bị đổi, quy trình dừng. Đã bỏ nguồn train của lengocquangLAB khỏi trình tải.

| Phép kiểm tra so với tập đánh giá của Kiên | Trước sửa | Sau sửa |
|---|---:|---:|
| Câu hỏi chuẩn hóa trùng trong router Việt | 854 | 0 |
| Câu hỏi chuẩn hóa trùng trong router Trung | 17 | 0 |
| ID đánh giá xuất hiện trong ba kho huấn luyện | Có | 0 |

Hai dòng đầu đo số chuỗi phân biệt sau [chuẩn hóa](../src/vicamec/data/leakage.py). Đây là số câu trong nguồn ứng viên trước khi gán nhãn. Chưa có bằng chứng mô hình đã học các câu trùng đó.

## Số liệu đã xác minh

| File trong data/processed | Số dòng | Nguồn và mục đích |
|---|---:|---|
| vm14k_eval.jsonl | 1.000 | Bản đánh giá tiếng Việt của Kiên, 337 Easy, 559 Medium, 97 Challenging, 7 Hard |
| cmexam_eval.jsonl | 500 | CMExam test, một đáp án |
| vm14k_pool.jsonl | 9.847 | Kho Kiên đã tách khỏi đánh giá, chỉ cấp cho router |
| router_vi.jsonl | 9.446 | Từ kho trên, bỏ 2 dòng không hợp lệ, 238 câu lặp và 161 dòng do 8-gram |
| router_zh.jsonl | 51.393 | Từ 54.497 dòng CMExam train, loại 1.813 dòng không hợp lệ, 1.188 dòng lặp, 22 câu trùng và 81 dòng do 8-gram |
| qa.jsonl | 56.088 | 39.784 ViMedAQA, 6.992 ViHealthQA và 9.312 vietnamese-medical-qa |

[Thống kê chi tiết](../results/data_stats.csv) và [số dòng bị loại](../results/data_filter.csv) được tạo lại từ dữ liệu. Hai file router chứa câu ứng viên. Khi gán MCS chỉ đưa câu hỏi và lựa chọn vào prompt. Pipeline cần file dự đoán riêng cho từng tập đánh giá.

## Kiểm thử và giới hạn

- [Script kiểm tra](../scripts/verify_training.py) đọc 1.500 bản ghi qua chính hàm `load_split` của Kiên. Mọi dòng router Việt khớp bản ghi trong kho của Kiên. Router Trung khớp câu, lựa chọn và đáp án theo dòng gốc CMExam train.
- Đối chiếu câu hỏi huấn luyện và cả câu trả lời QA với từng câu hỏi đánh giá. Không có câu đánh giá nào có từ 50% số 8-gram trở lên xuất hiện trong hợp các nguồn sau lọc. Câu ngắn dùng toàn bộ chuỗi token theo `leakage.py`.
- Trên kho QA, đã loại 11 dòng do 8-gram, 2 câu có cosine > 0,95 và 18 dòng có dấu hiệu chứa email hoặc số di động. MiniLM đa ngôn ngữ int8 so sánh câu hỏi, giới hạn 128 token. Bộ lọc liên hệ chưa bảo đảm ẩn danh. [ViHealthQA](https://huggingface.co/datasets/tarudesu/ViHealthQA) và [ViMedAQA](https://huggingface.co/datasets/tmnam20/ViMedAQA) chưa có giấy phép rõ trên thẻ dữ liệu. Chỉ chia sẻ mã, ID và thống kê.
- Chạy lại quy trình với cache embedding cho cùng SHA-256 của cả sáu JSONL. Nhánh sửa qua 39 test. Bản thử ghép mã, cấu hình và test của Kiên, Đăng, Huy (`d07324f`) và Phát (`7626697`) qua 67 test CPU.
- Kết quả trên áp dụng cho dữ liệu vừa tạo. Huy cần kiểm tra lại sau khi dịch và phối trộn SFT. Phát cần đối chiếu kho truy xuất thực dùng và toàn bộ file ngữ cảnh. Chưa chạy huấn luyện, gọi API gán nhãn hay chạy lại suy luận GPU trong lần sửa này.
