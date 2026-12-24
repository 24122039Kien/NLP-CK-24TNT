# Lỗi truy xuất và lỗi liên kết thực thể của RAG và KG

Phát, 24/12. Mục này bàn giao cho Kiên trước lượt chạy đầy đủ ngày 27/12 và cho Đăng khi lập bảng lỗi theo ID ngày 28/12.

- **Nguồn:** các lượt chạy `local-q4` ngày 23/12 trên tập đánh giá của commit `29dba0b` (1.000 câu VM14K, 500 câu CMExam). Dùng ngữ cảnh trong `data/processed/context_{rag,kg}_*.jsonl` và dự đoán trong `results/local-q4/<split>/{b1_rerun_phat,b3_rag,kg_only}/`. `scripts/check_rag_kg.py` đã xác nhận ngữ cảnh khớp ID và không đổi sau lượt chạy (`results/rag_kg_checks.json`).
- **Quy ước ghi:** chỉ ghi ID (8 ký tự đầu với VM14K) và diễn giải ngắn. Không chép đề VM14K vì giấy phép chưa rõ.
- **Bối cảnh:** B1 là CoT một lần gọi. "B1 đúng, KG sai" nghĩa là lỗi do bằng chứng gây ra, vì không có bằng chứng thì mô hình đã trả lời đúng.

## 1. Số liệu chính

| | VM14K | CMExam |
|---|---|---|
| B1 / B3 (RAG) / KG-only | 52,5 / 48,0 / 43,4 | 69,4 / 64,8 / 62,6 |
| B3 sai mà B1 đúng / B3 đúng mà B1 sai | 162 / 117 | — |
| Precision@3 / hit@3 / precision@1 (50 câu, **máy gán, chưa rà**) | 0,147 / 0,26 / 0,18 | — |

**RAG theo việc tài liệu có chứa đáp án hay không (VM14K):**
- 96 câu có phương án đúng (≥ 4 ký tự) xuất hiện nguyên văn trong 3 đoạn: B3 61,5%, B1 51,0%.
- 812 câu còn lại: B3 46,8%, B1 53,9%.
- Trong 13 câu được gán nhãn có ít nhất một đoạn liên quan: B3 đúng 9, B1 đúng 6.

**KG theo cách liên kết thực thể.** Liên kết bằng embedding chỉ dùng khi so chuỗi không tìm được thực thể nào.

| Nhóm | VM14K: n, KG, B1 | CMExam: n, KG, B1 |
|---|---|---|
| Không liên kết được thực thể nào | 66, 37,9%, 53,0% | 80, 53,8%, 65,0% |
| Chỉ liên kết bằng embedding | 133, 45,1%, 48,9% | 98, 55,1%, 57,1% |
| Có liên kết bằng so chuỗi | 801, 43,6%, 53,1% | 322, 67,1%, 74,2% |

Ngay cả khi liên kết bằng so chuỗi, KG vẫn thấp hơn B1 7–10 điểm. Vì vậy lỗi liên kết không giải thích hết khoảng cách. Phần còn lại đến từ nội dung đồ thị và cách mô hình dùng nó (mục 3.3).

## 2. Lỗi truy xuất (RAG)

Cả 150 nhãn dưới đây đều là nhãn máy gán, chưa được người rà. Kho tài liệu viết cho bệnh nhân, nên thường tìm đúng chủ đề nhưng thiếu dữ kiện mà câu thi hỏi.

### 2.1 Đúng chủ đề, thiếu dữ kiện
| ID | Câu hỏi về | Truy xuất được | B1 / B3 |
|---|---|---|---|
| af690429 | thứ tự mọc răng sữa | các mục răng cửa, răng nanh, bộ răng; không mục nào nêu thứ tự | đúng / đúng |
| 5642f6e4 | đường vi khuẩn vào tủy răng (chọn câu sai) | giải phẫu ống ngà, hốc tủy | sai / sai |
| fb38422c | tỷ lệ người lớn mắc trầm cảm | các thể trầm cảm, tỷ lệ rối loạn nhân cách | sai / sai |
| 329bf2fe | dải tần số tai người nghe được | đo thính lực trong Meniere, yếu tố nguy cơ nghe kém | đúng / đúng |
| 8bc128ca | natri máu ở bệnh nhân suy dinh dưỡng | nguyên nhân, điều trị, triệu chứng hạ natri máu | đúng / đúng |

### 2.2 Dữ kiện gần đúng làm mô hình nhầm (B1 đúng, B3 sai)
- **ad2fc45e** hỏi chiều dài **ống** túi mật. Đoạn 2 nêu túi mật dài khoảng 8 cm, và mô hình lấy số này cho ống túi mật.

### 2.3 Thiếu bằng chứng bị hiểu là "sai" (B1 đúng, B3 sai)
- **c415e4b3** là câu đúng/sai về vai trò của ERCP trong sỏi mật. Cả 3 đoạn nói về trào ngược dịch mật và cắt túi mật, không đoạn nào nhắc ERCP. Mô hình kết luận "Sai" vì tài liệu không nói đến.

### 2.4 Kho không có tài liệu phù hợp, mô hình vẫn bám theo (B1 đúng, B3 sai)
- **969cff6f:** gõ phổi trong cơn hen. Truy xuất được triệu chứng hen, không đoạn nào có dấu hiệu gõ.
- **0451db0a:** đường thải trừ chất độc. Truy xuất được chuyển hóa ở gan, urê, bilirubin.
- **a7dec9f2:** trách nhiệm của nhân viên phục hồi chức năng dựa vào cộng đồng. Truy xuất được phục hồi sau đột quỵ.
- **8c46a044:** chỉ định điều trị bằng hồng ngoại. Truy xuất được chườm lạnh sau chấn thương, dây chằng gối.

### 2.5 Có bằng chứng đúng mà vẫn sai
- **4bfdeb3a** là câu "ngoại trừ" về điều trị viêm xoang cấp. Đoạn 1 và 2 nêu kháng sinh, corticoid, kháng histamin đều dùng được, tức là đủ để loại 3 phương án. B1 và B3 vẫn đều sai.
- Đây là lỗi suy luận trên câu phủ định, không phải lỗi truy xuất.

### 2.6 Câu hỏng trong VM14K (báo Kiên)
- **cb7ed068f479459e835fb25420f9efcc:** đề chỉ có chuỗi "xxcfd".
- **f92b91f7:** câu ngữ pháp tiếng Anh, không thuộc y khoa. RAG truy xuất được các bài hỏi đáp giảm cân. B1 đúng, B3 sai.

## 3. Lỗi liên kết thực thể và lỗi đồ thị (KG)

### 3.1 Gộp sai hai thực thể
Bài "Suy thận" (gồm cả cấp và mạn) có bí danh "suy thận mạn tính", trùng với bài "Bệnh suy thận mạn". Hàm `merge_entities` đã gộp hai nút. Hậu quả là mọi chỗ ghi "suy thận" đều liên kết tới **Bệnh suy thận mạn** và kéo theo quan hệ của bệnh thận mạn.

| ID | Vị trí "suy thận" | B1 / KG |
|---|---|---|
| 9a2169b0 | phương án B (chỉ định của amlodipin) | đúng / sai |
| cea849ae | phương án D (bệnh thận) | đúng / sai |
| 0ef9b3ce | phương án A (statin) | đúng / sai |
| 03f10481 | phương án B (lupus) | đúng / sai |
| 6d084a23, bff911f6 | phương án | sai / sai |

Ví dụ trong phụ lục báo cáo ("Bệnh suy thận mạn (phương án D)") cũng do lỗi này.

### 3.2 Liên kết bằng embedding vào cụm từ chung chung
Ngưỡng cosine 0,8 cộng điều kiện chung ≥ 2 âm tiết vẫn để lọt các từ chung chung như "phương pháp", "tổn thương", "yếu tố". Những từ này bị nối với một nút cụ thể hơn.

| Cụm trong câu → nút | cosine | Số câu VM14K | Ví dụ (B1 / KG) |
|---|---|---|---|
| phương pháp → Phương pháp tự nhiên | 0,838 | 6 | 88c137f1 (đúng / sai); b6da4e36, 121427a8, 245849bc |
| tổn thương → tổn thương cơ | 0,955 | 5 | f3916b68 (sai / sai); 7cb74b6f, 245b227a (KG vẫn đúng) |
| phương pháp xử lý → phương pháp điều trị | 0,855 | 1 | 5fe1a52c (sai / đúng) |
| yếu tố → yếu tố gen; phát triển → phát triển kém; giai đoạn → tiền mãn kinh; phản ứng → phản ứng sốc phản vệ | | 5 mỗi cặp | |

Ví dụ tiếng Trung:
- **cmexam-test-64:** 青霉素 (penicillin) → 氯霉素注射液 (chloramphenicol tiêm), cosine 0,817. B1 đúng, KG sai.
- **cmexam-test-6712:** 反应必须 → 反应时. KG vẫn đúng.

Ví dụ đúng để đối chiếu: **cmexam-test-4139**, 肥达反应 → 伤寒、副伤寒血清凝集试验 (phản ứng Widal), liên kết qua bí danh trong medical.json.

### 3.3 Cạnh trỏ tới một phương án kéo mô hình về phương án đó
- Chỉ 32/1.000 câu VM14K có cạnh nối thực thể trong câu hỏi với thực thể trong một phương án. Trong đó 22 câu chỉ có cạnh trỏ tới phương án sai, và KG chỉ đúng 5/22.
- Trong 17 câu KG sai, KG chọn đúng phương án mà cạnh trỏ tới ở 12 câu.
- Các cạnh thường vẫn đúng về y khoa, nhưng không trả lời điều câu hỏi cần:
  - **31cf3312:** hỏi việc cần làm để chẩn đoán sớm tăng huyết áp thai kỳ. Cạnh "Tăng huyết áp — xét nghiệm — Đo huyết áp" làm KG chọn C, trong khi đáp án là quản lý thai nghén.
  - **bb4bfa4a:** đáp án "Tất cả đều sai". Cạnh triệu chứng của u xơ tử cung làm KG chọn B.
  - **cea849ae:** cạnh tới nút "Bệnh suy thận mạn", là nút gộp sai ở mục 3.1, làm KG chọn D.
- Đồ thị không thể liên kết tới phương án dạng "tất cả / cả 3 / đều sai". Trên cả tập VM14K có 51 câu có đáp án dạng này: B1 66,7%, B3 62,7%, KG 49,0%. Mẫu nhỏ và chưa kiểm định.
  - Ví dụ **f065fae1**: đáp án "Tất cả đều đúng". Cạnh chỉ xác nhận một triệu chứng của bệnh lậu, và KG chọn một phương án đơn lẻ.
- Với câu phủ định (204 câu), KG thấp hơn B1 9,3 điểm, xấp xỉ mức chênh trên các câu còn lại (8,7). Vậy câu phủ định không phải nguồn lỗi riêng.

### 3.4 Có thực thể ở cả câu hỏi và đáp án nhưng không có cạnh nối
- VM14K có 131 câu như vậy: KG 62,6%, B1 52,7%, KG sai 49 câu. CMExam có 45 câu: KG 77,8%, B1 73,3%, KG sai 10 câu.
- Đây là nhóm duy nhất KG cao hơn B1. Liên kết được đáp án thường có nghĩa đáp án là một tên bệnh hoặc tên thuốc rõ ràng.
- Đồ thị thiếu đúng cạnh cần thiết, vì LLM chỉ đọc 3.000 ký tự đầu của mỗi bài.

### 3.5 Không liên kết được gì
- VM14K có 66 câu, CMExam có 80 câu. Ngữ cảnh rỗng nhưng KG vẫn thấp hơn B1 (37,9% so với 53,0% trên VM14K).
- Phần thiệt này đến từ prompt KG (yêu cầu lập luận ngắn từ quan hệ đồ thị), không phải từ bằng chứng sai.

### 3.6 Nút rác trong đồ thị
- **Lẫn chữ Hán trong KG tiếng Việt:** 20 nút, ví dụ "内分泌科", "chuyên khoa妇科", "phẫu thuật切除", "hội chứng mạn性 bronchial".
  - Qwen3-4B đã chuyển ngôn ngữ giữa chừng khi trích xuất.
  - 31 ngữ cảnh VM14K chứa chữ Hán, ví dụ e50ee333 có "cường giáp — chuyên khoa — Tuyến giáp; 内分泌科".
- **Cụm từ chung chung thành nút:** "biến chứng nguy hiểm" có 4 cạnh vào, vì một lần trích xuất ghi nó là biến chứng. Nút này xuất hiện trong ví dụ ở phụ lục.
- **Nút trung tâm:** 神志不清 (28 cạnh vào) và 息肉 (40 cạnh vào) từng chiếm phần lớn 30 cạnh của ngữ cảnh, át cả thực thể trong câu hỏi. Đã giới hạn 5 cạnh vào cho mỗi quan hệ (22/12).
- **Lỗi dữ liệu gốc:** medical.json có tên thừa dấu ngoặc, như "Todd瘫痪（".

## 4. Hướng sửa (chưa làm)

Ngữ cảnh đã được chốt cho lượt chạy 27/12 (sha256 trong `results/rag_kg_checks.json`). Sửa bây giờ sẽ đổi ngữ cảnh và phải chạy lại B3/KG, nên các mục dưới chỉ để ghi vào §6 hoặc làm sau:

1. **RAG:** khi điểm truy xuất thấp hoặc tài liệu không nhắc tới phương án nào, dặn mô hình dựa vào kiến thức riêng (mục 2.3, 2.4). Hoặc để router không chọn RAG trong trường hợp đó.
2. **Gộp thực thể:** chỉ gộp khi tên chuẩn trùng nhau, không gộp khi chỉ trùng một bí danh phụ (mục 3.1).
3. **Liên kết bằng embedding:** bỏ qua cụm có âm tiết đầu thuộc danh sách từ chung ("phương pháp", "tổn thương", "yếu tố", "phản ứng", "giai đoạn"), hoặc nâng ngưỡng lên 0,85 (mục 3.2).
4. **Prompt KG:** nói rõ rằng một quan hệ đúng không có nghĩa phương án đó là đáp án, và nhắc kiểm tra phương án "tất cả / cả 3" (mục 3.3).
5. **Đồ thị tiếng Việt:** bỏ hoặc trích xuất lại các nút có chữ Hán (mục 3.6).

## 5. Tái tạo số liệu

```bash
python scripts/check_rag_kg.py --baseline 29dba0b   # ID, ngữ cảnh, sha256, rà lại rò rỉ
python scripts/eval_retrieval.py score --split vm14k_eval   # precision@3 từ bảng nhãn
```

- Các bảng ở mục 1 và mục 3 tính trực tiếp từ `context_kg_*.jsonl` (trường `anchors`, `groups`) và `predictions.jsonl` của `b1_rerun_phat`, `b3_rag`, `kg_only`.
- `groups["0"] > 0` nghĩa là có cạnh nối câu hỏi với phương án.
- Liên kết bằng embedding là các anchor có trường `fuzzy`.
