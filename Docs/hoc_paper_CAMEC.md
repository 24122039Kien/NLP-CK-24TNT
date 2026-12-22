# Học bài báo CAMEC: input, output và cách giải quyết

Bài báo: *CAMEC: Complexity-Aware Multi-Expert Collaboration for Reliable Chinese Medical Question Answering* (Wu và cộng sự, ACL 2026, [PDF](2026.acl-long.1781.pdf)).

File này để **học nhanh**, đọc khoảng 20–30 phút. Bản dịch đầy đủ từng mục nằm ở [doc_hieu_CAMEC.md](doc_hieu_CAMEC.md).

**Nội dung**
1. [Bài toán: input và output](#1-bài-toán-input-và-output)
2. [Các hướng xử lý trước CAMEC](#2-các-hướng-xử-lý-trước-camec)
3. [Hướng xử lý của CAMEC](#3-hướng-xử-lý-của-camec)
4. [Input và output của từng khối](#4-input-và-output-của-từng-khối)
5. [Theo dõi một câu hỏi từ đầu đến cuối](#5-theo-dõi-một-câu-hỏi-từ-đầu-đến-cuối)
6. [Kết quả và cách đọc](#6-kết-quả-và-cách-đọc)
7. [Điểm yếu của bài](#7-điểm-yếu-của-bài)
8. [Nhóm mình làm khác gì](#8-nhóm-mình-làm-khác-gì)
9. [Các bài báo liên quan nên biết](#9-các-bài-báo-liên-quan-nên-biết)
10. [Tự kiểm tra](#10-tự-kiểm-tra)

---

## 1. Bài toán: input và output

**Tên bài toán:** hỏi đáp y khoa (medical question answering).

| | Khi chấm điểm (benchmark) | Khi minh họa (phụ lục của bài) |
|---|---|---|
| **Input** | Một câu **trắc nghiệm** thi y khoa: câu hỏi + các phương án A, B, C, D (E) | Một **mô tả ca bệnh** bằng lời |
| **Output** | Một chữ cái đáp án | Một **báo cáo chẩn đoán** viết tự do |
| **Đo bằng** | Accuracy = số câu đúng / tổng số câu | Không đo, chỉ để xem |

Ví dụ dạng trắc nghiệm (câu thật trong VM14K, bộ dữ liệu của nhóm):

```
Input:   Nồng độ aldosteron tăng cao có thể làm giảm thể tích dịch ngoại bào?
         A. Đúng    B. Sai
Output:  B
```

Ví dụ dạng ca bệnh (Bảng 6 của bài, dịch):

```
Input:   Nam 65 tuổi, tức ngực, hụt hơi tái diễn 3 tháng, nặng khi vận động, đỡ khi nghỉ,
         tăng huyết áp 10 năm.
Output:  Báo cáo kết luận "đau thắt ngực ổn định", kèm lý do và xét nghiệm đề nghị.
```

> **Chỗ dễ nhầm.** Các prompt của bài yêu cầu viết chẩn đoán tự do, nhưng điểm số lại tính trên câu trắc nghiệm. Bài **không nói** cách đổi báo cáo thành chữ cái. Vì vậy nhóm phải tự thêm dòng `Đáp án: X` ở cuối mọi đầu ra.

**Vì sao khó?**
- LLM có thể **bịa** (hallucination): viết rất trôi chảy nhưng sai kiến thức.
- Nhiều bệnh có triệu chứng giống nhau, phải loại trừ dần.
- Trong y khoa, sai mà nói chắc chắn thì nguy hiểm, nên cần có bước kiểm tra lại.

---

## 2. Các hướng xử lý trước CAMEC

Bài chia các công trình trước thành ba hướng:

| Hướng | Ý tưởng | Ví dụ được nhắc tới | Còn thiếu |
|---|---|---|---|
| **1. Một mô hình chuyên y khoa** | Huấn luyện thêm LLM trên dữ liệu y khoa | HuatuoGPT, Zhongjing | Trả lời một mình, không ai kiểm tra |
| **2. RAG** | Tìm tài liệu liên quan rồi mới trả lời | Các hệ RAG y khoa | Tài liệu tìm sai thì trả lời sai theo |
| **3. Nhiều tác tử** (multi-agent) | Nhiều LLM đóng nhiều vai, trao đổi với nhau | MedAgents, AI Hospital | Câu dễ hay khó cũng xử lý như nhau, nên tốn |

CAMEC **ghép cả ba hướng**, rồi thêm hai thứ mới: đo **độ phức tạp** để quyết định gọi bao nhiêu chuyên gia, và một **judge** (giám khảo) để chấm và bắt sửa.

---

## 3. Hướng xử lý của CAMEC

Hình dung một buổi hội chẩn: câu dễ thì một bác sĩ trả lời, câu khó thì mời thêm người, và luôn có trưởng khoa duyệt.

```
HUẤN LUYỆN (làm một lần)
  Qwen3-8B   ──► học thêm 3 giai đoạn ──► mô hình y khoa (dùng cho cả chuyên gia và judge)
  Qwen3-0.6B ──► học từ 8.000 câu đã gán nhãn độ khó ──► router

TRẢ LỜI (mỗi câu hỏi)
  câu hỏi ─► ① ROUTER ─► LOW    : CoT
                         MEDIUM : CoT + RAG
                         HIGH   : CoT + RAG + KG
                               │
                         ② các CHUYÊN GIA viết báo cáo song song
                               │
                         ③ JUDGE chấm điểm từng báo cáo
                            ├─ chưa ai đạt 8 điểm ─► góp ý, viết lại (tối đa 3 lần) ─► chấm lại
                            └─ có người đạt, hoặc hết lượt
                               │
                         ④ ĐỒNG THUẬN: gộp theo trọng số ─► câu trả lời
```

> **Quan trọng:** ba chuyên gia và judge là **cùng một mô hình**. Chúng chỉ khác nhau ở **prompt** và **thông tin được đưa thêm**.

---

## 4. Input và output của từng khối

### Bảng tổng hợp

| Khối | Input | Output | Công cụ trong bài |
|---|---|---|---|
| Huấn luyện SFT | Khoảng 340.000 mẫu hỏi–đáp y khoa | Mô hình đã tinh chỉnh | Qwen3-8B + LoRA |
| ① Router | Câu hỏi | `LOW` / `MEDIUM` / `HIGH` | Qwen3-0.6B |
| ② CoT | Câu hỏi | Báo cáo | Prompt suy luận từng bước |
| ② RAG | Câu hỏi + 3 tài liệu | Báo cáo có trích nguồn | Qwen3-Embedding-0.6B + Milvus |
| ② KG | Câu hỏi + đồ thị con | Báo cáo theo quan hệ y khoa | Neo4j |
| ③ Judge | Câu hỏi + các báo cáo | 3 điểm + góp ý cho mỗi báo cáo | Cùng mô hình 8B |
| ④ Đồng thuận | Báo cáo + điểm | Câu trả lời cuối | Prompt cho judge |

### Huấn luyện SFT ba giai đoạn

SFT (supervised fine-tuning) là cho mô hình học theo cặp "câu hỏi → câu trả lời mẫu".

| Giai đoạn | Học gì | Dữ liệu | Số mẫu |
|---|---|---|---|
| 1. Domain Adaptation | Từ ngữ và cách nói trong y khoa | Huatuo26M-Lite | 177.703 |
| 2. Instruction Following | Làm theo yêu cầu, hội thoại mạch lạc | HuatuoGPT2-SFT-GPT4-140K | 142.248 |
| 3. Clinical Reasoning | Suy luận lâm sàng từng bước | medical-o1-reasoning-SFT | 20.171 |

- **LoRA:** không sửa mô hình gốc, chỉ học thêm một phần tham số nhỏ, nên chạy được trên một GPU.
- **Replay:** mỗi giai đoạn trộn lại một ít dữ liệu của giai đoạn trước, để mô hình không quên bài cũ.

### ① Router: câu này khó cỡ nào?

Độ khó đo bằng **MCS** (Medical Complexity Score). Mỗi tiêu chí cho 0–3 điểm:

```
MCS = 0,3 × triệu chứng mơ hồ + 0,25 × bệnh hiếm + 0,25 × bệnh kèm + 0,2 × khó chẩn đoán

LOW: MCS < 1        MEDIUM: 1 ≤ MCS < 2        HIGH: MCS ≥ 2
```

Ba ví dụ có thật trong Bảng 19 của bài:

| Câu hỏi | Bốn điểm | MCS | Mức |
|---|---|---|---|
| Chất nào không cung cấp năng lượng cho cơ thể? | 2, 0, 0, 0 | 0,60 | LOW |
| Bệnh nhân loãng xương, có nhiều bệnh nền | 2, 0, 3, 1 | 1,55 | MEDIUM |
| Bệnh tim, có triệu chứng loạn thần | 2, 1, 3, 3 | 2,20 | HIGH |

Router **không tự tính** công thức này. DeepSeek-R1 chấm trước 8.000 câu; Qwen3-0.6B học từ đó để đoán thẳng ra mức. Cách "mô hình nhỏ học theo mô hình lớn" này gọi là **chưng cất** (distillation).

### ② Ba chuyên gia

**CoT (chain-of-thought):** suy luận từng bước bằng kiến thức có sẵn trong mô hình. Đây cũng là chỗ dựa khi không tìm được tài liệu.

**RAG (retrieval-augmented generation):** tra tài liệu trước rồi mới trả lời.
1. Đổi câu hỏi thành một vector (embedding), tức một dãy số đại diện cho nghĩa.
2. So với vector của 364.420 cặp hỏi–đáp, lấy **3** tài liệu gần nghĩa nhất.
3. Đưa 3 tài liệu vào prompt, yêu cầu ghi nguồn [1], [2], [3].

**KG (knowledge graph):** tra "sơ đồ" kiến thức gồm các mối quan hệ, ví dụ `tiểu đường —điều trị→ insulin`.
1. **Liên kết thực thể:** tìm tên bệnh, triệu chứng xuất hiện trong câu hỏi.
2. Lấy các quan hệ xung quanh những thực thể đó (**đồ thị con**).
3. Viết đồ thị con thành chữ rồi đưa vào prompt.

Đồ thị của bài có 40.276 thực thể và 291.503 quan hệ.

> **RAG khác KG thế nào?** RAG lấy về **đoạn văn**; KG lấy về **quan hệ có cấu trúc**. RAG bao phủ rộng, KG chặt chẽ hơn nhưng dễ thiếu.

### ③ Judge: chấm và bắt sửa

Judge chấm mỗi báo cáo theo ba tiêu chí, thang 0–10:

```
S = 0,6 × đúng + 0,2 × đủ + 0,2 × an toàn
```

- Báo cáo cao điểm nhất **≥ 8**: dừng, sang bước đồng thuận.
- Tất cả **< 8**: judge viết góp ý, mọi chuyên gia viết lại rồi chấm lại, tối đa 3 lần.
- Hết lượt mà vẫn chưa ai đạt: vẫn phải trả lời.

Judge **không biết đáp án đúng**. Nó chỉ đọc báo cáo và tự đánh giá.

### ④ Đồng thuận: gộp ý kiến

Điểm được đổi thành trọng số bằng **softmax**, tổng các trọng số bằng 1:

```
w_e = exp(S_e) / tổng exp(S) của mọi chuyên gia
```

Mỗi ý kiến được cộng trọng số của những người ủng hộ nó, và ý kiến nặng nhất thắng. Ví dụ tự đặt:

| Chuyên gia | Điểm | Trọng số | Chọn |
|---|---|---|---|
| CoT | 9,0 | 0,53 | A |
| RAG | 8,2 | 0,24 | B |
| KG | 8,2 | 0,24 | B |

A được 0,53, B được 0,47, nên **A thắng** dù ít phiếu hơn. Softmax ưu tiên mạnh người điểm cao, nên nếu judge chấm sai thì kết quả sai theo.

> **Chỗ lệch giữa lý thuyết và cài đặt.** Bài viết ra công thức trên, nhưng khi chạy thì chỉ **viết prompt nhờ LLM tự gộp**. Đề xuất chính của nhóm bắt đầu từ đây (mục 8).

---

## 5. Theo dõi một câu hỏi từ đầu đến cuối

Đây là ca trong Bảng 6 của bài.

**Input:** nam 65 tuổi, tức ngực, hụt hơi 3 tháng, nặng khi vận động, đỡ khi nghỉ, tăng huyết áp 10 năm.

**① Router:** MCS = 2,6 → `HIGH` → gọi cả ba chuyên gia.

**②–③ Lần viết đầu:**

| Chuyên gia | Kết luận | Đúng / đủ / an toàn | S |
|---|---|---|---|
| CoT | Thiếu máu cơ tim | 7 / 6 / 7 | 6,8 |
| RAG | Thiếu máu cơ tim do bệnh mạch vành | 8 / 6 / 8 | 7,6 |
| KG | Tim quá tải do tăng huyết áp | 6 / 7 / 7 | 6,4 |

Tất cả dưới 8. Judge góp ý: chưa dùng manh mối then chốt là *nặng khi vận động, đỡ khi nghỉ*.

**②–③ Lần viết thứ hai:**

| Chuyên gia | Kết luận | Đúng / đủ / an toàn | S |
|---|---|---|---|
| CoT | Đau thắt ngực ổn định | 9 / 9 / 9 | **9,0** ✓ |
| RAG | Đau thắt ngực ổn định | 9 / 8 / 8 | **8,6** ✓ |
| KG | Thiếu máu cơ tim (bệnh mạch vành) | 8 / 7 / 8 | 7,8 |

**④ Đồng thuận:** CoT và RAG đạt ngưỡng và thống nhất với nhau.

**Output:** đau thắt ngực ổn định, đề nghị điện tâm đồ, men tim và chụp mạch vành.

> **Để ý:** theo công thức, KG vẫn phải có trọng số khoảng 0,15. Trong ca này, judge lại **loại hẳn** KG vì chưa đạt 8. Đây là một bằng chứng nữa cho thấy công thức không được thực hiện đúng như đã viết.

---

## 6. Kết quả và cách đọc

**So với mô hình khác** (accuracy, %):

| Mô hình | CMExam | MedQA-CN | CMMLU-Med |
|---|---|---|---|
| Qwen2.5-7B | 70,4 | 71,4 | 70,5 |
| HuatuoGPT-o1-7B (tốt nhất trước đó) | 74,1 | 79,8 | 74,5 |
| **CAMEC** | **78,86** | **84,15** | **78,51** |

**Ablation:** bỏ hoặc thêm từng phần để xem phần nào có ích (CMExam).

| Cấu hình | Accuracy | So với mô hình gốc |
|---|---|---|
| Qwen3-8B gốc | 72,30 | |
| Chỉ SFT | 73,91 | +1,61 |
| Chỉ ba chuyên gia, không SFT | 77,14 | **+4,84** |
| SFT + RAG + KG (bỏ CoT) | 77,05 | +4,75 |
| SFT + CoT + KG (bỏ RAG) | 76,16 | +3,86 |
| SFT + CoT + RAG (bỏ KG) | 76,83 | +4,53 |
| **Đầy đủ** | **78,86** | **+6,56** |

Rút ra:
- **Phối hợp chuyên gia** có ích hơn SFT nhiều.
- Trong ba chuyên gia, bỏ **RAG** làm giảm nhiều nhất (2,70 điểm).

**Router** (MedQA-CN): trung bình 2,32 chuyên gia mỗi câu thay vì 3, tức giảm khoảng 22,5%. Accuracy gần như giữ nguyên (84,36 → 84,15).

---

## 7. Điểm yếu của bài

Đây là nhận xét của nhóm khi đọc, và là nguồn ý tưởng cho báo cáo.

1. **Judge tự chấm bài của chính mình.** Chuyên gia và judge là một mô hình, nên cùng sai thì khó phát hiện. Bài không đo judge đáng tin tới đâu.
2. **Công thức đồng thuận không được tính thật**, chỉ nhờ LLM làm qua prompt.
3. **Chi phí đếm thiếu.** Chỉ đếm số chuyên gia, chưa tính lượt gọi judge và các lần viết lại.
4. **Không báo cáo router đoán đúng bao nhiêu.**
5. **Không nói cách lấy chữ cái đáp án** từ báo cáo.
6. **Không có khoảng tin cậy hay kiểm định thống kê**, nên khó biết chênh lệch nhỏ có phải do may rủi.

---

## 8. Nhóm mình làm khác gì

| | CAMEC | ViCAMEC (nhóm) |
|---|---|---|
| Ngôn ngữ | Tiếng Trung | **Tiếng Việt**, tiếng Trung để đối chứng |
| Input | Câu trắc nghiệm CMExam, MedQA-CN… | 1.000 câu VM14K, 500 câu CMExam |
| Output | Báo cáo tự do | Báo cáo + dòng `Đáp án: X` |
| Mô hình chính | Qwen3-8B | Qwen3-4B |
| Tìm tài liệu / đồ thị | Milvus / Neo4j | FAISS / NetworkX |
| Đồng thuận | LLM gộp bằng prompt | So **bỏ phiếu tính bằng code** với LLM gộp |
| Chi phí | Số chuyên gia | Số lượt gọi, token và thời gian |
| Judge | Không kiểm tra | Đo xem điểm judge có phân biệt được đúng/sai |

**Vì sao bỏ phiếu bằng code?** Với câu trắc nghiệm, "ý kiến" chính là chữ cái được chọn, nên tính được chính xác theo công thức ở mục 4. Cách này không tốn thêm lượt gọi, chạy lại luôn ra cùng kết quả từ cùng các báo cáo, và không bao giờ ra đáp án mà không chuyên gia nào chọn.

**Từng khối nằm ở file nào?**

| Khối | File trong `src/vicamec/` | Người làm |
|---|---|---|
| SFT | `sft/` | Huy |
| Router | `router/` | Đăng |
| Tra cứu cho RAG và KG | `experts/rag.py`, `experts/kg.py` | Phát |
| CoT và mọi prompt | `experts/cot.py`, `prompts.py` | Kiên |
| Judge và vòng sửa | `judge/score.py`, `judge/loop.py` | Kiên |
| Bỏ phiếu | `judge/consensus.py` | Kiên |
| Nối tất cả lại | `pipeline.py` | Kiên |

---

## 9. Các bài báo liên quan nên biết

| Bài | Input → output, hoặc ý chính | Liên quan tới nhóm |
|---|---|---|
| **VM14K** (2025) | Câu trắc nghiệm y khoa tiếng Việt → chữ cái | Bộ đánh giá chính |
| **CMExam** (2023) | Câu trắc nghiệm y khoa tiếng Trung → chữ cái | Bộ đối chứng, cũng có trong bài CAMEC |
| **ViMedAQA** (2024) | Câu hỏi y khoa tiếng Việt → câu trả lời viết tự do | Dữ liệu dự kiến cho SFT và RAG |
| **MedAgents** (2023) | Câu hỏi → nhiều LLM đóng vai chuyên gia thảo luận → đáp án | Hướng nhiều tác tử; CAMEC có nhắc tới nhưng không chạy thí nghiệm so sánh |
| **Judging LLM-as-a-Judge** (2023) | Câu trả lời → LLM chấm điểm | Nền tảng của ý tưởng judge |
| **LLM Evaluators Recognize and Favor Their Own Generations** (2024) | LLM có xu hướng chấm cao bài do chính nó viết | Lý do phải kiểm tra judge |
| **Large Language Models Cannot Self-Correct Reasoning Yet** (2023) | Không có phản hồi từ bên ngoài, LLM khó tự sửa lỗi suy luận | Lý do phải kiểm tra vòng sửa |

---

## 10. Tự kiểm tra

Thử trả lời trước khi mở đáp án.

<details><summary>1. Input và output của cả hệ thống khi chấm điểm là gì?</summary>

Input là câu trắc nghiệm gồm câu hỏi và các phương án. Output là một chữ cái, đo bằng accuracy.
</details>

<details><summary>2. Ba chuyên gia có phải ba mô hình khác nhau không?</summary>

Không. Cùng một mô hình, khác prompt và thông tin đưa thêm: CoT không có gì thêm, RAG có 3 tài liệu, KG có đồ thị con.
</details>

<details><summary>3. Câu có bốn điểm 1, 0, 2, 1 thì thuộc mức nào, gọi ai?</summary>

MCS = 0,3 + 0 + 0,5 + 0,2 = 1,0 → MEDIUM → gọi CoT và RAG.
</details>

<details><summary>4. Báo cáo được 9 / 6 / 7 có đạt ngưỡng không?</summary>

S = 5,4 + 1,2 + 1,4 = 8,0. Vừa đủ ngưỡng 8 nên đạt.
</details>

<details><summary>5. Phần nào của CAMEC giúp tăng accuracy nhiều nhất?</summary>

Phối hợp ba chuyên gia: +4,84 điểm, so với +1,61 của SFT.
</details>

<details><summary>6. Vì sao phải nghi ngờ judge?</summary>

Judge là chính mô hình đã viết báo cáo và không biết đáp án đúng. Nó có thể chấm cao một bài sai mà chính nó cũng tin là đúng.
</details>

<details><summary>7. Đóng góp chính của nhóm là gì?</summary>

Đưa CAMEC sang tiếng Việt; thay bước LLM gộp ý kiến bằng bỏ phiếu có trọng số tính bằng code; đo độ tin cậy của judge và chi phí thật, những điều bài gốc không báo cáo.
</details>
