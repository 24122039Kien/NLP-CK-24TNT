# Kế hoạch thực hiện đồ án CK: LM03, hỏi đáp y sinh bằng CLAIMS

*Lập ngày 29/12/2026. Hạn nộp: **07/01/2027** (dời từ 31/12/2026). Nhóm: Kiên (nhóm trưởng), Huy, Phát, Đăng.*

Bài tham khảo: Guan, Huang và Liu (2026), *Biomedical Question Answering via Multi-Level Summarization on a Local Knowledge Graph*, `Docs/2026.acl-long.743.pdf`. Các mục "§" và "App." dưới đây là của bài này.

## 1. Bài toán và câu hỏi nghiên cứu

- **Đầu vào:** câu hỏi y sinh `q`, các phương án `A`, và kho tài liệu y khoa `D`.
- **Đầu ra:** một phương án đúng `a ∈ A`.
- **Khó ở đâu:** bằng chứng nằm rải rác ở nhiều tài liệu. RAG thường chỉ ghép các đoạn văn lại và để mô hình nhỏ tự nối chúng.
- **Cách của CLAIMS:** tách tài liệu thành mệnh đề, nối các mệnh đề thành đồ thị riêng cho từng câu hỏi, rồi tóm tắt đồ thị từng lớp để làm ngữ cảnh.

Báo cáo trả lời bốn câu hỏi:

| | Câu hỏi | Trả lời bằng |
|---|---|---|
| Q1 | CLAIMS có hơn RAG thường khi dùng cùng tài liệu không? | S4 so với S1 |
| Q2 | Phần lợi đến từ mệnh đề, từ tóm tắt, hay từ đồ thị? | S1 → S2 → S3 → S4 |
| Q3 | Mỗi bước chạy đúng tới đâu, và lỗi sinh ra ở bước nào? | Mục 6 |
| Q4 | Dùng được cho câu hỏi tiếng Việt với kho tài liệu tiếng Anh không? | VM14K, mục 5 |

## 2. Dữ liệu

### 2.1 Tập đánh giá

| Tập | Số câu | Vai trò | Nguồn |
|---|---|---|---|
| MMLU y khoa, validation | 123 | Chỉnh prompt và tham số. **Chỉ dùng tập này để chỉnh** | `cais/mmlu` |
| MMLU y khoa, test (6 môn) | 1.089 | Kết quả chính | `cais/mmlu` |
| PubMedQA, test chính thức | 500 | Kết quả chính (yes/no/maybe) | `qiaojin/PubMedQA`, ID lấy từ `test_ground_truth.json` |
| MedQA, test | 500 trong 1.273 | Kết quả chính. Lấy mẫu với seed 42, chạy đủ nếu còn thời gian | `GBaker/MedQA-USMLE-4-options` |
| VM14K | 500 trong 12.488 | Phần mở rộng tiếng Việt, lấy mẫu phân tầng theo độ khó, seed 42 | `AnonymouseV/VM14K` |

Sáu môn MMLU: Anatomy 135, Clinical Knowledge 265, College Biology 144, College Medicine 173, Medical Genetics 100, Professional Medicine 272. Ba tập đầu đúng tập và đúng số câu như bài báo (App. G). ID của mọi tập lưu trong `data/splits/` và không đổi sau tối 29/12.

### 2.2 Kho tài liệu (App. A.1)

| Kho | Cách truy xuất | Lấy từ |
|---|---|---|
| Sách giáo khoa y khoa | BM25 + vector, gộp bằng RRF | `MedRAG/textbooks`, 125.847 đoạn đã cắt sẵn |
| StatPearls | BM25 + vector, gộp bằng RRF | NCBI Bookshelf, file nén khoảng 2 GB, cắt đoạn bằng script của MedRAG |
| Simple Wikipedia | BM25 | `wikimedia/wikipedia`, bản `20231101.simple` |
| PubMed, phần tóm tắt | API tìm kiếm | NCBI E-utilities, thay cho GLKB API của bài báo |

Mỗi kho lấy 3 đoạn, tối đa 12 đoạn mỗi câu.

### 2.3 Rò rỉ dữ liệu
- **PubMedQA:** câu hỏi được viết từ chính một bài PubMed, nên truy xuất có thể trả về đúng bài gốc kèm kết luận. Loại PMID của bài gốc khỏi kết quả truy xuất trong **mọi** hệ thống, và ghi rõ điều này. Bài báo không loại, nên số PubMedQA của nhóm không so trực tiếp được với số của họ.
- **Các tập khác:** đếm và loại những đoạn chứa gần nguyên văn câu hỏi (trùng 8-gram từ).

## 3. Phương pháp

```
câu hỏi + phương án
  │ 1. Viết lại câu hỏi + HyDE (mô hình tự trả lời nháp kèm giải thích)
  ▼
4 kho tài liệu ──► tối đa 12 đoạn
  │ 2. Tách mệnh đề nguyên tử, tự đủ nghĩa, kèm bộ ba (chủ thể, quan hệ, đối tượng)
  ▼
  │ 3. Gộp thực thể trùng (cosine 0,8, UPGMA) → đồ thị: nút = thực thể, cạnh = mệnh đề
  ▼
  │ 4. Chấm mệnh đề theo câu hỏi, lấy 10 mệnh đề đầu, tóm tắt thử lân cận 1 bước để
  │    xếp hạng lại, bỏ mệnh đề kề với mệnh đề hạng cao hơn
  ▼
  │ 5. Với mỗi mệnh đề còn lại: chia lớp theo khoảng cách, tóm tắt từ lớp ngoài vào trong
  ▼
các bản tóm tắt, xếp theo hạng ──► 6. Mô hình trả lời
```

### 3.1 Đối chiếu với bài báo

| Thành phần | Bài báo | Nhóm | Lý do |
|---|---|---|---|
| Mô hình chính | Mistral-7B-Instruct-v0.1 | Qwen3-4B, fp16, tắt thinking | Vừa một T4. Bài báo nêu thử mô hình mới hơn là hướng tiếp theo (§6) |
| Embedding | bge-large-en-v1.5 | Giữ nguyên | |
| Reranker | bge-reranker-v2-gemma | bge-reranker-v2-m3 | Nhẹ hơn |
| Tách mệnh đề | 2 lượt: tách, rồi tìm phần sót (Prompt 1, 2) | Giữ 2 lượt | |
| Trích bộ ba | Gọi riêng cho từng mệnh đề (Prompt 6) | Trích cùng lượt với mệnh đề. Dòng hỏng thì gọi lại bằng Prompt 6 | Bớt số lần gọi. Thử 8 đoạn textbook ngày 29/12: 80/80 dòng đúng định dạng |
| Gộp thực thể | Cosine 0,8, UPGMA, tách riêng nút số (App. A.4) | Giữ nguyên | |
| Mệnh đề trọng tâm | 10, bỏ láng giềng 1 bước | Giữ nguyên | |
| Tóm tắt theo lớp | Toàn bộ thành phần liên thông | Tối đa 3 lớp và 30 mệnh đề mỗi trọng tâm. Nút lá dùng thẳng mệnh đề, không gọi mô hình | Giới hạn chi phí. Ghi tỉ lệ đồ thị bị cắt |
| Tóm tắt quá dài | Trên 2.000 token thì gom KMeans rồi tóm tắt đệ quy | Giữ nguyên | |
| Lấy đáp án | Mistral + lm-format-enforcer | Ép định dạng `Answer: X` và đọc bằng regex. Báo cáo tỉ lệ không đọc được | Kiểm tra lại được |
| Đảo phương án | 5 lượt: 1 gốc + 4 đảo | Giữ 5 lượt. PubMedQA cũng vậy | Chỉ lặp bước trả lời nên rẻ |

Repo của tác giả (`lxguan1/local_graph_clean`) trả về lỗi 404 ngày 29/12, nên nhóm tự cài đặt theo §3 và App. A. Báo cáo ghi rõ điều này.

### 3.2 Các hệ thống so sánh
Năm hệ thống dùng **cùng mô hình**. S1–S4 còn dùng **cùng các đoạn văn đã truy xuất** và **cùng giới hạn token ngữ cảnh**, nên mỗi bước chỉ khác một yếu tố.

| | Ngữ cảnh đưa cho mô hình | Tương ứng trong bài báo |
|---|---|---|
| S0 | Không có | Baseline (Table 13) |
| S1 | Các đoạn văn gốc, xếp bằng reranker | HyDE (Table 13), gần với MedRAG |
| S2 | Các mệnh đề, xếp bằng reranker | Claim (Table 13) |
| S3 | Tóm tắt các **cụm mệnh đề giống nghĩa** (cosine > 0,8 với mệnh đề trọng tâm) | Semantic communities (Table 5, 6) |
| S4 | Tóm tắt **theo lớp trên đồ thị** | CLAIMS |

RAPTOR, KGP và SiReRAG không chạy lại. Nhóm chỉ trích số của bài báo khi bàn luận và không đặt chung bảng, vì khác mô hình.

## 4. Đánh giá
- **Độ đo chính:** accuracy trung bình 5 lượt đảo phương án, kèm khoảng tin cậy 95% (bootstrap theo câu). PubMedQA thêm macro-F1 vì nhãn lệch (276 yes, 169 no, 55 maybe).
- **So cặp:** bootstrap theo cặp trên cùng câu hỏi cho S4–S1, S4–S2, S4–S3 và S1–S0. Hiệu chỉnh Holm trong từng tập.
- **Chi phí:** số lần gọi mô hình, token sinh ra và giây mỗi câu.
- **Quy tắc:** prompt và tham số đóng băng sau khi chạy validation. Không chỉnh theo kết quả test. CLAIMS thua thì báo cáo đúng như vậy và giải thích bằng mục 6.

## 5. Phần đề xuất: CLAIMS liên ngữ cho tiếng Việt
Đây là nội dung §8 của báo cáo và là phần lấy điểm cộng dữ liệu tiếng Việt.

- **Vấn đề:** kho y khoa tiếng Việt công khai chủ yếu là hỏi đáp cho bệnh nhân, thiếu kiến thức mà câu thi hỏi.
- **Cách làm:** Qwen3-4B dịch câu hỏi và phương án sang tiếng Anh để truy xuất và dựng đồ thị. Ở bước cuối, mô hình đọc câu hỏi **gốc tiếng Việt** cùng bản tóm tắt tiếng Anh.
- **So sánh trên VM14K:** S0 câu hỏi tiếng Việt, S0 câu hỏi đã dịch, S1 và S4 liên ngữ. Hai bản S0 cho biết riêng việc dịch làm lợi hay hại.
- **Kiểm tra bản dịch:** đọc tay 50 câu, ghi tỉ lệ sai nghĩa.

## 6. Phân tích kết quả

**Từng bước của phương pháp** (theo §4.6–4.7):

| Bước | Số liệu | Cỡ mẫu |
|---|---|---|
| Tách mệnh đề | Tỉ lệ dòng hỏng; tỉ lệ mệnh đề đúng với đoạn gốc và tự đủ nghĩa, hai người chấm độc lập, tính Cohen's κ | Người: 100 mệnh đề |
| Đồ thị | Số nút, số cạnh, số thành phần liên thông, **tỉ lệ thực thể nối từ 2 tài liệu trở lên** | Mọi câu |
| Tóm tắt | Faithfulness, relevancy, source diversity của S3 và S4 (Prompt 12–14) | 100 câu validation, mô hình chấm Qwen3-14B-AWQ; người chấm lại 50 mục |

**Phân tích lỗi:** lấy ngẫu nhiên 80 câu S4 sai, mỗi người 20 câu, gán một nguyên nhân chính:
1. Truy xuất không có kiến thức cần thiết.
2. Mệnh đề hoặc bộ ba trích sai.
3. Đồ thị rời rạc, không nối được các tài liệu.
4. Tóm tắt làm mất hoặc bịa thông tin.
5. Ngữ cảnh đủ nhưng mô hình suy luận sai.
6. Đề hoặc đáp án có vấn đề.

Ngoài ra lấy 20 câu S4 đúng mà S1 sai và 20 câu ngược lại. Chọn 1 câu mỗi phía làm ví dụ, vẽ kèm đồ thị.

**Theo nhóm câu:** accuracy theo môn, theo tỉ lệ thực thể nối nhiều tài liệu, và theo độ khó của VM14K.

## 7. Tính toán

Bốn tài khoản Kaggle, mỗi tài khoản một phiên 2×T4, tổng 8 GPU. vLLM chạy hai tiến trình độc lập, mỗi tiến trình một GPU và một phần dữ liệu.

- **Đã đo (laptop RTX 3050, bản 4-bit, 8 đoạn textbook):** một lượt tách mệnh đề kèm bộ ba sinh khoảng 450 token mỗi đoạn, tốc độ 101 token/giây.
- **Đã đo (chạy thử trọn pipeline trên 6 câu MMLU, 6 đoạn mỗi câu):** phần tóm tắt gọi mô hình khoảng 39 lần mỗi câu, mỗi bản tóm tắt trung bình khoảng 110 token, tức khoảng 4.300 token.
- **Ước lượng mỗi câu với 12 đoạn:** tách mệnh đề 12 × 450 ≈ 5.400 token, lượt tìm phần sót khoảng 1.500, tóm tắt khoảng 7.000. Tổng khoảng 14.000 token. Hai số sau là phỏng đoán.
- **Cả đồ án:** 2.712 câu × 14.000 ≈ 38 triệu token.

| Tốc độ mỗi T4 | Thời gian với 8 T4 |
|---|---|
| 500 token/giây | khoảng 2,6 giờ |
| 250 token/giây | khoảng 5,3 giờ |
| 100 token/giây | khoảng 13 giờ |

Nếu cần giảm chi phí tóm tắt: đặt `max_layers: 2` hoặc `max_claims: 15` giảm số lần gọi từ 39 xuống khoảng 28. Chỉ đổi trước khi đóng băng tham số (M3).

**Đã đo trên T4 (Huy, 29/12, bản code cũ, mỗi lượt 32 đoạn):** 239 đoạn của 20 câu hết 13,5 phút trên 2 GPU, tức khoảng 100 token/giây mỗi GPU và khoảng 700 token mỗi đoạn (cả hai lượt). Với tốc độ này, 2.712 câu trên 8 GPU cần khoảng 7,7 giờ để tách mệnh đề và khoảng 4 giờ để tóm tắt (ước tính). Bản trên `main` gom 256 đoạn mỗi lượt nên có thể nhanh hơn: **đo lại bằng `STEP = "speed"` rồi mới quyết định cỡ tập**. Thời gian trên chưa tính truy xuất, reranker, trả lời và mô hình chấm.

### Chia việc trên Kaggle

Mọi phiên chọn GPU T4 x2, bật Internet, dùng `BRANCH = "main"` và cùng một commit. Xong mỗi bước, đưa kết quả lên Kaggle Dataset **riêng tư** dùng chung.

| Bước | File | Ai chạy | Gắn vào | Kết quả |
|---|---|---|---|---|
| 1. Bộ câu hỏi | `kaggle_data.ipynb` (không cần GPU) | Đăng | | 5 file `questions_*.jsonl` |
| 2. Truy xuất | `kaggle_retrieve.py` | Phát `["mmlu_val", "mmlu_test"]`, Huy `["pubmedqa"]`, Kiên `["medqa"]`, Đăng `["vm14k"]` | Bộ câu hỏi, chỉ mục của Phát | `passages_*.jsonl`; VM14K có thêm `translations_vm14k*.jsonl` |
| 2b. Validation | `kaggle_run.ipynb`, `"extract"`, `"contexts"`, `"answer"` với `["mmlu_val"]`, `ACCOUNTS = 1` | Kiên | Câu hỏi và đoạn văn `mmlu_val` | 2 file `claims.<k>-of-2.jsonl`, `contexts/`, `results/` |
| 3. Tách mệnh đề | `kaggle_run.ipynb`, `"extract"` với `["mmlu_test", "pubmedqa", "medqa", "vm14k"]` | Cả 4 người | 4 file `passages_*.jsonl`, 2 file mệnh đề của bước 2b | 8 file `claims.<k>-of-8.jsonl` |
| 4. Ngữ cảnh | `"contexts"` | Cả 4 người | Câu hỏi, đoạn văn, bản dịch, **đủ 10** file mệnh đề của bước 2b và 3 | `contexts/` |
| 5. Trả lời | `"answer"`, chạy tiếp trong phiên của bước 4 | Cả 4 người | | `results/` |
| 6. Chấm tóm tắt | `"judge"` trên `mmlu_val` | Huy | Câu hỏi, đoạn văn, ngữ cảnh | `judge_S3.json`, `judge_S4.json` |

Ở bước 3 đến 5: `ACCOUNTS = 4`; `ACCOUNT` của Kiên là 0, Huy 1, Phát 2, Đăng 3.

- **Bước 2:** phải điền `SPLITS`. Để trống thì mỗi máy đều làm mọi tập đang gắn.
- **Bước 3:** cả 4 người gắn cùng các file đoạn văn và ghi `SPLITS` giống hệt nhau, đúng thứ tự. Lệch thì sót hoặc trùng đoạn.
- **Trước khi chạy thật:** Kiên chạy `"contexts"` và `"answer"` trên 20 câu trial với `SPLITS = ["trial"]`, `ACCOUNTS = 1`; Huy chạy lại `"extract"` trên cùng 20 câu. **Không gắn** file mệnh đề của trial vào các bước sau, vì trùng tên với file của bước 2b.
- **Sau bước 2b mới sang bước 3:** đọc đồ thị, chỉnh prompt nếu cần, rồi đóng băng. Đổi prompt tách mệnh đề sau đó thì phải chạy lại từ đầu.

**Để không mất kết quả:**
- Mỗi bước ghi ra file sau từng lô nhỏ và bỏ qua phần đã có khi chạy lại.
- Mệnh đề lưu theo đoạn văn, nên đoạn được nhiều câu dùng chỉ xử lý một lần.
- Mỗi người đẩy kết quả lên Kaggle Dataset dùng chung khi xong một bước.
- Mọi số trong một bảng phải cùng mô hình, cùng độ chính xác số học và cùng phiên bản prompt.

Laptop chỉ dùng để thử code trên vài câu. Số 4-bit không đưa vào báo cáo.

## 8. Cấu trúc code

```
configs/claims.yaml        tham số và tên mô hình, một nơi duy nhất
data/splits/               ID các tập đánh giá
src/claims/
  data.py                  nạp 5 tập về cùng định dạng
  llm.py                   vLLM / Ollama, embedding, reranker
  steps.py                 gộp lời gọi mô hình của nhiều câu hỏi thành một lô
  io.py                    định dạng dữ liệu, đọc ghi file, chạy tiếp khi bị ngắt
  prompts.py               mọi prompt, ghi số prompt tương ứng trong bài báo
  retrieval.py             viết lại câu hỏi, HyDE, BM25, vector, RRF, PubMed
  corpora.py               đọc và cắt đoạn sách giáo khoa, StatPearls, Simple Wikipedia
  extraction.py            mệnh đề + bộ ba, gọi lại khi hỏng; mô hình chấm; đo tốc độ
  graph.py                 gộp thực thể, dựng đồ thị, thống kê
  summary.py               chọn trọng tâm, chia lớp, tóm tắt (S4) và cụm ngữ nghĩa (S3)
  answer.py                ghép ngữ cảnh S0–S4, đảo phương án, đọc đáp án
  evaluate.py              accuracy, khoảng tin cậy, so cặp, bảng LaTeX, bảng câu sai
  run.py                   dòng lệnh: contexts, answer, evaluate, errors
notebooks/kaggle_build_indexes.py, kaggle_retrieve.py   dựng chỉ mục, truy xuất
notebooks/kaggle_run.ipynb đo tốc độ, tách mệnh đề, ngữ cảnh, trả lời, chấm; chọn bước bằng tham số
tests/                     test cho từng module
```

Các bước chỉ trao đổi qua file trong `data/processed/`, nên bốn người làm song song được. File chạy theo phần có đuôi `.k-of-n.jsonl`, ví dụ `claims.0-of-8.jsonl`:

| File | Mỗi dòng | Người tạo |
|---|---|---|
| `questions_<tập>.jsonl` | `id, question, options, answer, subject` | Đăng |
| `passages_<tập>.jsonl` | `id, passages: [{pid, source, text, score}]` | Phát |
| `claims.jsonl` | `pid, claims: [{cid, text, subj, pred, obj}]`; một dòng cho **mỗi** đoạn văn, kể cả khi không tách được mệnh đề nào. Đoạn bị hỏi lại có thêm `unread`: các câu trả lời không đọc được mệnh đề nào | Huy |
| `contexts/<tập>/<hệ thống>.jsonl` | `id, context, n_tokens, n_used, n_available`; `graph.jsonl` là thống kê đồ thị | Kiên |
| `results/<tập>/<hệ thống>/predictions.jsonl` | `id, run, answer, pred, raw` | Kiên |

## 9. Phân công và mốc thời gian

| Người | Phần code | Phần báo cáo |
|---|---|---|
| **Kiên** | `graph.py`, `summary.py`, `answer.py`, `evaluate.py`, ghép và chạy toàn bộ | Abstract, §1, §6, §7, biên tập |
| **Phát** | `retrieval.py`, dựng 4 kho, lọc rò rỉ | §3 Related Work, phần truy xuất trong §4 |
| **Huy** | `llm.py`, `extraction.py`, notebook Kaggle, đo tốc độ, mô hình chấm | §4 Method, hình pipeline |
| **Đăng** | `data.py`, các tập đánh giá, dịch VM14K, bảng phân tích lỗi | §2, §5, phụ lục |

| Mốc | Hạn | Phải có | Nếu trễ |
|---|---|---|---|
| M1 | 31/12, 20:00 | Bộ câu hỏi và chỉ mục đã chia sẻ; 20 câu trial chạy trọn S0–S4 trên Kaggle; biết tốc độ mới và số đoạn không ra mệnh đề | Kiên và Huy cùng sửa trước khi chạy tiếp |
| M2 | 01/01, 20:00 | Đủ 5 file `passages_*.jsonl`, bản dịch VM14K, kiểm tra tay 50 câu dịch | Người xong trước chạy giúp tập còn thiếu |
| M3 | 02/01, 20:00 | 123 câu validation chạy trọn S0–S4; mỗi người đọc tay 5 đồ thị; đóng băng prompt và tham số | Đóng băng theo giá trị của bài báo |
| M4 | 04/01, 20:00 | S0–S4 trên MMLU, PubMedQA, MedQA, VM14K, đủ 2.589 câu | Cắt theo thứ tự bên dưới |
| M5 | 05/01, 22:00 | Bảng số liệu, mô hình chấm, chấm tay, phân tích lỗi | Giảm còn 40 câu lỗi |
| M6 | 06/01, 12:00 | Bản nháp báo cáo đủ các mục, phần chính tối đa 4 trang | |
| M7 | 06/01, 22:00 | Cả nhóm đọc lại, đối chiếu từng con số với `results/` | |
| M8 | 07/01, 12:00 | Nộp PDF; link Drive mở được từ tài khoản khác | |

**Thứ tự cắt khi thiếu thời gian:** MedQA còn 250 câu → VM14K còn 250 câu → MMLU còn 100 câu mỗi môn → 3 lượt đảo thay vì 5. **Không cắt** S1, S3, phân tích lỗi và phần tiếng Việt.

## 10. Rủi ro

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| vLLM không chạy trên T4 | Lỗi ở M1 | Dùng `transformers` theo lô, giảm cỡ tập theo tốc độ đo được |
| StatPearls hoặc PubMed quá chậm | Chưa có chỉ mục ở M1 | Chạy với textbook + Simple Wikipedia |
| Đồ thị quá rời rạc | Phần lớn thành phần chỉ có 1 cạnh | Kiểm tra lại mệnh đề và ngưỡng gộp trên validation |
| CLAIMS không hơn RAG | S4 ≤ S1 | Vẫn là kết quả. Giải thích bằng số liệu từng bước |
| Hết giờ GPU của một tài khoản | Hạn mức Kaggle hiển thị dưới 6 giờ | Chuyển phần dữ liệu cho tài khoản khác. Kiểm tra hạn mức của cả 4 người ngay |

## 11. Đối chiếu yêu cầu môn học

| Yêu cầu | Đáp ứng ở |
|---|---|
| Mô tả bài toán, ví dụ, hình minh họa | Mục 1; báo cáo §2 |
| Dữ liệu: nguồn, quy mô, chia tập, chất lượng | Mục 2; báo cáo §5 |
| Phương pháp và khác biệt so với bài tham khảo | Mục 3.1; báo cáo §4 |
| Có baseline | S0–S3 |
| Độ đo tự động và mô tả LLM-as-a-judge | Mục 4, 6 |
| Phân tích định lượng và ablation | Mục 3.2, 4 |
| Phân tích định tính, lỗi, trường hợp khó | Mục 6 |
| Phương pháp đề xuất (§8 của báo cáo) | Mục 5 |
| Dữ liệu tiếng Việt (điểm cộng) | VM14K |
| Link Drive mã nguồn, dữ liệu, notebook (§9 của báo cáo) | M8. Dữ liệu không rõ giấy phép chỉ đưa ID và script tải |

## 12. Việc làm ngay
- [ ] Cả nhóm: đọc §3 và Figure 2, 3 của bài báo; tạo nhánh mới từ `main`.
- [ ] Cả nhóm: xem hạn mức GPU Kaggle còn lại và báo cho Kiên.
- [x] Đăng: xuất 5 tập đánh giá và khóa ID. Chạy `python -m claims.data` để tái tạo. Giữ đủ 123 câu validation, đánh dấu [14 ID trùng test](../data/splits/mmlu_val_overlap.txt) để loại khi chỉnh prompt và tham số. Xem [hướng dẫn](../data/README.md).
- [x] Huy: chạy thử vLLM với Qwen3-4B trên T4 và đo token/giây. *(29/12, 80–100 token/giây mỗi GPU với bản cũ)*
- [ ] Huy: đo lại với bản trên `main` (`kaggle_run.ipynb`, `STEP = "speed"`).
- [ ] Phát: dựng chỉ mục trên Kaggle và chia sẻ cho cả nhóm. *(Code đã có trên `main`)*
- [x] Kiên: viết đồ thị, tóm tắt theo lớp, trả lời, đánh giá và dòng lệnh. *(29/12. Còn phải chạy trên dữ liệu thật của Phát và Huy)*
