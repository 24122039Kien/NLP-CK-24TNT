# Bàn giao dữ liệu GĐ 1a cho Kiên và Opus 5.6

Đăng chuẩn bị dữ liệu trên `feat/dang/data-preparation` tại [9019c1b](https://github.com/24122039Kien/NLP-CK-24TNT/commit/9019c1b). Báo cáo đối chiếu với `feat/kien/eval-pipeline` tại [b0ff20d](https://github.com/24122039Kien/NLP-CK-24TNT/commit/b0ff20d).

## Quyết định cần chốt trước khi merge

**Đề xuất giữ hai tập đánh giá của Kiên và tạo lại dữ liệu huấn luyện theo đúng hai tập đó.** Kiên đã có [kết quả B1 và B2](https://github.com/24122039Kien/NLP-CK-24TNT/tree/b0ff20d/results/local-q4). Hai nhánh cùng dùng seed 42 và cùng số câu, nhưng cách làm sạch và lấy mẫu khác nhau. Nếu dùng ngay dữ liệu router của Đăng, **854 câu tiếng Việt và 17 câu tiếng Trung** trong tập đánh giá của Kiên sẽ xuất hiện trong nguồn gán nhãn router sau khi chuẩn hóa câu hỏi.

Báo cáo này ghi nhận kết quả đối chiếu. Hai nhánh vẫn độc lập, chưa thay tập đánh giá hay chạy lại baseline.

| Đối chiếu với tập đánh giá của Kiên | VM14K | CMExam |
|---|---:|---:|
| Số bản ghi đánh giá mỗi nhánh | 1.000 | 500 |
| Số câu hỏi chuẩn hóa chung giữa hai tập đánh giá | 83 | 44 |
| Số câu hỏi chuẩn hóa gặp lại trong kho router tương ứng của Đăng | 854 | 17 |
| Số câu hỏi chuẩn hóa gặp lại trong phần câu hỏi của kho QA của Đăng | 0 | 0 |

Các số đếm là giao của hai tập chuỗi sau [normalize](../src/vicamec/data/leakage.py), không xét lựa chọn và đáp án. Bảng dùng ID của Kiên tra trên bản dữ liệu gốc đã ghim ở nhánh Đăng. Hai số 0 chỉ phản ánh trùng nguyên câu sau chuẩn hóa. Cần kiểm tra lại 8-gram và embedding nếu đổi tập đánh giá.

- **VM14K** có 81 ID chung giữa hai tập đánh giá. Kiên xử lý thêm lựa chọn lặp, câu cần ảnh và đáp án mâu thuẫn. Đăng giữ bản ghi hợp lệ đầu tiên theo nội dung câu hỏi. Hai cách có thể giữ các ID khác nhau cho cùng một câu.
- **CMExam** dùng cùng tiền tố `cmexam-test-`. [Mã của Kiên](https://github.com/24122039Kien/NLP-CK-24TNT/blob/b0ff20d/src/vicamec/data/prepare.py) đếm từ 0, [mã của Đăng](../src/vicamec/data/prepare.py) đếm từ 1. Có 33 chuỗi ID giống nhau nhưng chúng chỉ các dòng khác nhau. Khi đối chiếu theo vị trí dòng gốc, hai tập có 44 dòng chung. Không ghép dự đoán, nhãn hay ngữ cảnh giữa hai nhánh chỉ bằng ID.

## Cách tích hợp đề xuất

1. Giữ `data/splits/*.txt`, `scripts/prepare_eval.py`, các hàm làm sạch trong `src/vicamec/data/prepare.py` và `results/data_stats.json` của Kiên. Chạy `python scripts/prepare_eval.py` ở nhánh Kiên, giữ nguyên thứ tự ID và tránh `--resample`. Ghi đè toàn bộ module bằng bản của Đăng sẽ làm hỏng các import của script này.
2. Tách phần tạo kho QA và router của Đăng sang module riêng. Dùng [trình tải có kiểm tra SHA-256](../scripts/download_data.py) và [bộ lọc embedding](../src/vicamec/data/embeddings.py). Đọc trực tiếp hai JSONL đánh giá do Kiên tạo làm tập loại trừ. Không gọi lại hàm lấy mẫu của Đăng trong quy trình tích hợp.
3. Với tiếng Việt, dùng `vm14k_pool.jsonl` của Kiên (9.847 câu trước khi lọc thêm) theo [quy ước của nhóm](https://github.com/24122039Kien/NLP-CK-24TNT/blob/b0ff20d/data/README.md). Với tiếng Trung, lấy CMExam train. Lọc lại cả hai kho router và QA trước khi lấy 3.000 câu Việt và 1.000 câu Trung để gán nhãn MCS.
4. Chạy lại kiểm tra trùng trên dữ liệu SFT sau định dạng và kho RAG cuối cùng. Tạo lại thống kê. Chỉ dùng số liệu trong báo cáo ACL khi chúng khớp với bộ ID đã chạy thí nghiệm.
5. Đối chiếu từng ID với câu hỏi, lựa chọn và đáp án trước khi tái sử dụng kết quả cũ. Tạo đủ một bản ghi cho mỗi ID trong `router_<split>.jsonl` (id, level) và `context_{rag,kg}_<split>.jsonl` (id, context). Hai file `router_vi.jsonl` và `router_zh.jsonl` hiện chỉ chứa câu hỏi ứng viên, chưa có dự đoán LOW/MEDIUM/HIGH.

**Điều kiện nghiệm thu** gồm thứ tự ID khớp hai file của Kiên, không còn ID hoặc câu hỏi chuẩn hóa trùng giữa đánh giá và huấn luyện, có thống kê lọc mới và toàn bộ test qua. Nếu nhóm chọn tập của Đăng, cần chạy lại các baseline và tạo lại dữ liệu phụ thuộc ID trên cùng tập mới.

## Kết quả riêng của nhánh Đăng

Các file dưới đây nằm trong `data/processed/` trên máy chạy. Git chỉ lưu mã, ID và số liệu tổng hợp.

| File | Số dòng | Độ dài câu hỏi trung bình (ký tự) | Mục đích |
|---|---:|---:|---|
| vm14k_eval.jsonl | 1.000 | 71,90 | Đánh giá tiếng Việt |
| cmexam_eval.jsonl | 500 | 33,62 | Đối chứng tiếng Trung |
| router_vi.jsonl | 9.190 | 71,24 | Ứng viên gán nhãn tiếng Việt |
| router_zh.jsonl | 51.460 | 30,36 | Ứng viên gán nhãn tiếng Trung |
| qa.jsonl | 56.097 | 101,44 | Nguồn chung cho Huy làm SFT và Phát làm RAG/KG |

VM14K phân tầng theo độ khó và chuyên khoa đầu tiên, phân bổ phần dư lớn nhất. Có 342 Easy, 558 Medium, 96 Challenging và 4 Hard. Chỉ một câu đã làm accuracy nhóm Hard thay đổi 25 điểm phần trăm. Khi báo cáo nên ghi kèm cỡ mẫu. Có 716 câu đa chủ đề, giữ tất cả trong `meta.topics`. Trường `specialty` có 50 giá trị khác nhau trong mẫu này. CMExam lấy ngẫu nhiên từ test sau khi lọc câu một đáp án.

Kho QA gồm 39.790 ViMedAQA, 6.993 ViHealthQA và 9.314 vietnamese-medical-qa. Sau khi bỏ câu rỗng hoặc trùng, bộ lọc loại thêm 4 bản ghi do 8-gram và 18 bản ghi có dấu hiệu chứa email hoặc số di động. Không có câu QA nào vượt ngưỡng cosine 0,95 với tập đánh giá của Đăng khi dùng MiniLM đa ngôn ngữ int8, giới hạn 128 token. Kết quả này phụ thuộc mô hình. Bộ lọc liên hệ cũng chưa bảo đảm ẩn danh. Xem [ghi chú giấy phép](../data/README.md) trước khi chia sẻ dữ liệu.

Bộ lọc 8-gram loại các dòng huấn luyện đóng góp vào ít nhất 50% độ phủ của một câu đánh giá khi xét chung cả kho. Đối chiếu cả câu hỏi và câu trả lời QA. Phép đo cosine chỉ so câu hỏi đánh giá với câu hỏi QA. Xem [thống kê theo nhóm](../results/data_stats.csv) và [số dòng loại theo nguyên nhân](../results/data_filter.csv).

## Tái lập trên nhánh Đăng

Dùng môi trường Python 3.12 riêng tại thư mục gốc. Hai nhánh ghi cùng tên file đầu ra nên dùng thư mục làm việc riêng cho mỗi nhánh. Đổi nhánh Git không tự đổi các file JSONL bị bỏ qua.

```bash
python -m pip install -r requirements-data.txt pytest
python -m pip install -e . --no-deps
python scripts/download_data.py
python -m vicamec.data.prepare
python -m pytest -q
```

Đã kiểm tra 24 test trên nhánh Đăng. Các file MCQ đọc được bằng `MCQItem.from_dict`. Thứ tự hai tập đánh giá khớp danh sách ID đã commit. Không có giao ID hay câu hỏi chuẩn hóa giữa hai tập đánh giá của Đăng và các kho huấn luyện của chính nhánh này.

### Kiểm chứng bảng đối chiếu

Chạy đoạn Python sau từ thư mục gốc sau khi tạo dữ liệu của Đăng. Git cục bộ cần có commit `b0ff20d` của Kiên. Đoạn mã chỉ đọc ID và dữ liệu, không ghi đè file nào.

```python
import subprocess
from vicamec.data import read_jsonl
from vicamec.data.leakage import normalize

def kien_ids(name):
    path = f"b0ff20d:data/splits/{name}_eval.txt"
    return subprocess.check_output(["git", "show", path]).decode().splitlines()

def stems(name):
    return {normalize(r["question"]) for r in read_jsonl(f"data/processed/{name}.jsonl")}

vi = {r["id"]: r["question"] for r in read_jsonl("data/raw/vm.jsonl")}
zh = [r["Question"] for r in read_jsonl("data/raw/test.json")]
for name, lang, questions in [
    ("vm14k", "vi", [vi[i] for i in kien_ids("vm14k")]),
    ("cmexam", "zh", [zh[int(i.rsplit("-", 1)[1])] for i in kien_ids("cmexam")]),
]:
    keys = set(map(normalize, questions))
    for pool in (name + "_eval", "router_" + lang, "qa"):
        print(name, pool, len(keys & stems(pool)))
```
