# Đọc hiểu bài báo CLAIMS: bản dịch và giải thích

> **Bài báo:** Lingxiao Guan, Yuanhao Huang, Jie Liu (University of Michigan). *Biomedical Question Answering via Multi-Level Summarization on a Local Knowledge Graph.* ACL 2026 (Long Papers), tr. 16338–16364. Tệp gốc: [2026.acl-long.743.pdf](2026.acl-long.743.pdf).
>
> **Cách đọc tệp này**
> - Phần chữ thường là **bản dịch** sát nghĩa từ bài báo.
> - Khối **Giải thích** diễn giải lại bằng lời dễ hiểu và bổ sung kiến thức nền.
> - Khối **Nhận xét** là đánh giá phản biện của nhóm. Bài báo không viết những điều này.
> - Khối **Liên hệ đồ án** nói phần đó ứng với việc nào trong [implementation_plan.md](implementation_plan.md).
>
> Cần nắm nhanh thì đọc mục 0, mục 4 và mục 9.

---

## Mục lục

- [0. Đọc nhanh](#0-đọc-nhanh)
- [1. Tóm tắt (Abstract)](#1-tóm-tắt-abstract)
- [2. Giới thiệu](#2-giới-thiệu-mục-1-của-bài)
- [3. Các nghiên cứu liên quan](#3-các-nghiên-cứu-liên-quan-mục-2-của-bài)
- [4. Phương pháp](#4-phương-pháp-mục-3-của-bài)
- [5. Thực nghiệm và kết quả](#5-thực-nghiệm-và-kết-quả-mục-4-của-bài)
- [6. Đánh giá từng thành phần](#6-đánh-giá-từng-thành-phần-mục-46-47-và-phụ-lục-k)
- [7. Kết luận, hạn chế, đạo đức](#7-kết-luận-hạn-chế-đạo-đức)
- [8. Phụ lục](#8-phụ-lục)
- [9. Đọc phản biện](#9-đọc-phản-biện)
- [10. Từ bài báo đến đồ án của nhóm](#10-từ-bài-báo-đến-đồ-án-của-nhóm)
- [11. Câu hỏi tự kiểm tra](#11-câu-hỏi-tự-kiểm-tra)

---

## 0. Đọc nhanh

### 0.1. Bài báo trong một trang

**Bài toán.** Cho một câu hỏi y sinh kèm các phương án và một kho tài liệu y khoa, chọn phương án đúng.

**Vấn đề của cách làm cũ.** RAG thường tìm vài đoạn văn liên quan rồi dán hết vào prompt. Bằng chứng nằm rải ở nhiều đoạn, và một mô hình nhỏ khó tự nối chúng trong một lần đọc.

**Ý tưởng của CLAIMS.** Làm sẵn việc "nối" cho mô hình:
1. **Tìm** các đoạn văn liên quan đến câu hỏi.
2. **Tách** mỗi đoạn thành các **mệnh đề**: câu ngắn, chỉ nói một ý, đọc riêng vẫn hiểu.
3. **Nối** các mệnh đề thành một **đồ thị**. Hai mệnh đề cùng nhắc tới một thực thể thì chạm nhau, kể cả khi đến từ hai tài liệu khác nhau.
4. **Tóm tắt** đồ thị quanh vài mệnh đề quan trọng nhất, đi từ xa vào gần.
5. **Trả lời** dựa trên các bản tóm tắt đó.

Đồ thị được dựng **riêng cho từng câu hỏi**, dùng xong thì bỏ. Vì vậy bài gọi là "local" (cục bộ).

**Kết quả chính.**
- Với Mistral-7B, CLAIMS hơn các hệ RAG khác 1,46–11,64 điểm tính trung bình. Riêng PubMedQA thua RAPTOR (0,61 so với 0,68).
- Đưa ngữ cảnh của CLAIMS cho bốn mô hình y khoa khác, cả bốn đều tăng, từ 3,27 đến 8,26 điểm.
- Cái giá là thời gian: khoảng 285 giây mỗi câu nếu chạy tuần tự, so với 8 giây của RAG thường.

**Sơ đồ (dựa theo Hình 2 của bài):**

```
câu hỏi q + phương án A
   │  viết lại câu hỏi + HyDE
   ▼
TRUY XUẤT từ 4 nguồn ──► các đoạn văn d1, d2, d3, ...
   │
   ▼
(a) TÁCH QUAN HỆ     đoạn văn ──► mệnh đề ──► bộ ba (chủ thể, quan hệ, đối tượng)
   │
   ▼
(b) DỰNG ĐỒ THỊ      gộp thực thể trùng;  nút = thực thể,  cạnh = mệnh đề
   │
   ▼
(c) TÓM TẮT ĐỒ THỊ   chọn mệnh đề trọng tâm ──► chia lớp ──► tóm tắt từ ngoài vào trong
   │
   ▼
(d) TRẢ LỜI          ghép các bản tóm tắt ──► LLM ──► đáp án
```

### 0.2. Từ điển thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| **LLM** | Mô hình ngôn ngữ lớn. Bài dùng Mistral-7B-Instruct-v0.1 cho mọi bước chính |
| **QA** (Question Answering) | Hỏi đáp. Ở đây là trắc nghiệm, hoặc yes/no/maybe với PubMedQA |
| **RAG** (Retrieval-Augmented Generation) | Tìm tài liệu liên quan rồi đưa vào prompt để mô hình dựa vào |
| **Chunk** | Đoạn văn cắt ra từ tài liệu dài |
| **Propositional claim** (mệnh đề) | Một câu ngắn chứa đúng một ý và tự đủ nghĩa |
| **Atomic** (nguyên tử) | Không tách nhỏ thêm được |
| **Decontextualized** (tự đủ nghĩa) | Đọc riêng vẫn hiểu, không còn "nó", "nghiên cứu này", "bệnh trên" |
| **RDF triple** (bộ ba) | (chủ thể, quan hệ, đối tượng), ví dụ (đột biến FGFR3, gây ra, loạn sản thanatophoric) |
| **KG** (Knowledge Graph) | Đồ thị tri thức: nút là thực thể, cạnh là quan hệ |
| **Local KG** | Đồ thị chỉ dựng từ các đoạn văn truy xuất cho **một** câu hỏi |
| **Hop** (bước) | Một lần đi sang cạnh kề. Hai mệnh đề cách nhau 1 bước nếu chung một thực thể |
| **Connected component** | Thành phần liên thông: nhóm nút đi tới nhau được |
| **Claim of interest** (mệnh đề trọng tâm) | Mệnh đề được chọn làm "gốc" để tóm tắt quanh nó |
| **Embedding** | Vector biểu diễn nghĩa của văn bản. Gần nghĩa thì vector gần nhau |
| **Cosine similarity** | Độ giống giữa hai vector, càng gần 1 càng giống |
| **BM25** | Cách tìm kiếm theo từ khóa: đoạn chứa nhiều từ hiếm trong câu hỏi thì điểm cao |
| **RRF** (Reciprocal Rank Fusion) | Gộp nhiều bảng xếp hạng theo thứ hạng, không cần quan tâm thang điểm |
| **Reranker** | Mô hình đọc cặp (câu hỏi, văn bản) và chấm độ liên quan, chính xác hơn embedding nhưng chậm hơn |
| **HyDE** | Cho mô hình viết một câu trả lời nháp, rồi dùng câu nháp đó để tìm tài liệu |
| **UPGMA** | Phân cụm từ dưới lên: mỗi lần gộp hai cụm có độ giống **trung bình** cao nhất |
| **Greedy decoding** | Luôn chọn token có xác suất cao nhất, nên chạy lại ra cùng kết quả |
| **Positional bias** | Mô hình thiên vị một vị trí, ví dụ hay chọn A. Chống bằng cách đảo thứ tự phương án |
| **SE** (Standard Error) | Sai số chuẩn. Ở bài này đo dao động giữa 5 lần chạy |
| **Ablation** | Bỏ bớt hoặc thay từng thành phần để xem nó đóng góp bao nhiêu |
| **Faithfulness** | Bản tóm tắt có đúng với tài liệu gốc không, tức ngược với bịa |

---

## 1. Tóm tắt (Abstract)

Trong hỏi đáp (QA), sinh có tăng cường truy xuất (RAG) đã cải thiện mạnh hiệu năng ở nhiều lĩnh vực. Tuy nhiên, làm sao nắm bắt hiệu quả các mối quan hệ giữa nhiều tài liệu vẫn là câu hỏi mở. Điều này đặc biệt quan trọng với các bài toán y sinh, vì chúng dựa vào thông tin trải ra trên nhiều tài liệu.

Chúng tôi đề xuất phương pháp mới **CLAIMS**. Phương pháp dùng các mệnh đề (propositional claims) để dựng một đồ thị tri thức cục bộ từ các tài liệu truy xuất được. Sau đó, các bản tóm tắt được tạo bằng cách tóm tắt theo lớp trên đồ thị, làm ngữ cảnh cho một mô hình ngôn ngữ nhỏ thực hiện QA. Các bản tóm tắt có cấu trúc này nắm bắt được cả quan hệ tường minh lẫn ngầm ẩn giữa các thực thể trong tài liệu, nên cung cấp ngữ cảnh đầy đủ hơn cho LLM.

CLAIMS đạt hiệu năng ngang hoặc hơn các baseline RAG trên nhiều benchmark QA y sinh. Chúng tôi cũng đánh giá khả năng tổng quát hóa và từng bước riêng lẻ của phương pháp bằng một bộ độ đo có chủ đích.

> **Giải thích.** Tên đầy đủ là *Connected Layered Analysis of Information through Multi-level Summarization*. Ba từ khóa cần nhớ: **mệnh đề**, **đồ thị cục bộ**, **tóm tắt theo lớp**.
>
> Chữ "ngang hoặc hơn" (comparable or superior) là có chủ ý: CLAIMS không thắng ở mọi tập.

---

## 2. Giới thiệu (mục 1 của bài)

RAG (Lewis et al., 2020) cho thấy triển vọng trong việc bổ sung cho LLM các tài liệu truy xuất từ những kho đáng tin. Quy trình này dùng tài liệu để neo đầu ra của LLM vào dữ kiện, giảm ảo giác và tăng độ phù hợp ngữ cảnh. Với một bài toán QA điển hình, RAG thường truy xuất nhiều tài liệu liên quan đến câu hỏi. Tuy nhiên, nhận ra và tận dụng quan hệ **giữa** các tài liệu đó vẫn chưa được khai thác đủ.

Trông cậy vào một lần gọi LLM để tích hợp mọi quan hệ thường không đủ, nhất là trong QA y sinh. Ở đó, ngay cả câu hỏi có vẻ đơn giản như loại sợi cơ nào mỏi trước khi chạy nước rút cũng có thể đòi hỏi nối các tính chất mô tả ở tài liệu này với cơ chế giải thích ở tài liệu khác (Hình 1).

> **Giải thích: ví dụ Hình 1.** Câu hỏi: khi vận động hết sức như chạy nước rút, loại sợi cơ nào mỏi trước?
> - Tài liệu 1: sợi type IIx có hoạt tính myosin ATPase **cao**, khả năng oxy hóa **thấp**.
> - Tài liệu 2: ATPase cao cộng khả năng oxy hóa thấp làm cơ **dễ mỏi**.
> - Tài liệu 3: sợi type I co chậm, **chống mỏi**, có nhiều ở vận động viên sức bền.
>
> Không tài liệu nào nói thẳng "type IIx mỏi trước". Phải nối tài liệu 1 với tài liệu 2 mới suy ra được.

Các công trình trước đã đưa ra kỹ thuật giảm nhẹ vấn đề này, như tóm tắt phân cấp các đoạn gần nghĩa (Sarthi et al., 2024; Tang et al., 2024) hoặc dùng đồ thị tri thức để biểu diễn các liên kết tường minh. Nhưng:
- Dựa vào các đoạn **gần nghĩa** có thể bỏ sót những tài liệu cùng chủ đề nhưng khác trọng tâm ngữ nghĩa.
- Một số cách dùng KG đòi hỏi truy cập **toàn bộ** kho tri thức ngoại tuyến (Guo et al., 2024b; Wu et al., 2025) và phân hoạch kho lớn đó thành các cộng đồng phân cấp (Edge et al., 2024).
- Số khác bị **mất thông tin** khi duyệt đồ thị để truy xuất (Wang et al., 2024; Guo et al., 2024a).

Do đó cần một phương pháp *biểu diễn và tận dụng hiệu quả các quan hệ đa tài liệu liên quan từ những kho tri thức cập nhật liên tục, cho phép hệ thống lần theo liên kết xuyên tài liệu và suy luận đầy đủ hơn trong QA y sinh*.

Để giải quyết, chúng tôi đề xuất dùng việc dựng đồ thị tri thức làm nền cho tóm tắt tài liệu theo lớp, qua CLAIMS. Mệnh đề (Chen et al., 2024b) được dùng để biểu diễn thông tin và giúp xử lý những mệnh đề mâu thuẫn hoặc nhiễu. Đồ thị dựng động từ các mệnh đề nắm được những quan hệ vượt ra ngoài độ giống ngữ nghĩa. Cuối cùng, phương pháp tóm tắt đồ thị theo lớp quanh vài mệnh đề trọng tâm để nắm bắt và lọc các quan hệ đa tài liệu, rồi đưa chúng vừa vào cửa sổ ngữ cảnh có giới hạn.

**Ba đóng góp chính:**
- Dựng đồ thị tri thức cục bộ động bằng mệnh đề, nắm bắt quan hệ ngầm xuyên tài liệu mà không cần KG dựng sẵn.
- Tóm tắt đồ thị theo lớp quanh các mệnh đề trọng tâm để làm ngữ cảnh cho QA, dùng tóm tắt lũy tiến để lọc thông tin không liên quan và mâu thuẫn.
- Đánh giá CLAIMS trên bộ benchmark toàn diện: các thành phần trung gian, tác động lên suy luận của LLM, khả năng tổng quát hóa với mô hình chuyên ngành, và độ chính xác cuối.

> **Giải thích: "gần nghĩa" khác "có liên kết" thế nào?**
> - "Type IIx có ATPase cao" và "ATPase cao làm cơ dễ mỏi" nói hai chuyện khác nhau, nên embedding có thể không quá gần. Nhưng chúng **chung thực thể** "ATPase cao", nên trong đồ thị chúng chạm nhau.
> - Ngược lại, hai câu "Type IIx mỏi nhanh" và "Type IIx chóng mệt" rất gần nghĩa nhưng gộp lại không thêm thông tin gì.
>
> Đây là lập luận cốt lõi của bài: suy luận nhiều bước cần **liên kết**, không cần **sự giống nhau**.

---

## 3. Các nghiên cứu liên quan (mục 2 của bài)

### 3.1. Sinh có tăng cường truy xuất

Các phương pháp truy hồi thông tin đã được dùng cho QA nói chung và QA y sinh (Jin et al., 2022). RAG mở rộng chúng cho LLM, cho phép tích hợp kho ngoài vào cửa sổ ngữ cảnh của mô hình đã huấn luyện. Cách RAG ban đầu dùng một bộ truy xuất và một mô hình seq2seq (Lewis et al., 2020), sau đó có nhiều cải tiến (Gao et al., 2023b).

Trong y sinh có **MedRAG** truy xuất từ nhiều kho (Xiong et al., 2024), **BioMedRAG** huấn luyện bộ truy xuất riêng (Li et al., 2024b), và **Self-BioRAG** truy xuất theo nhu cầu với các token tự phản tư (Yu et al., 2023). Chúng có ích cho QA nhưng chưa nắm bắt hết các quan hệ đa tài liệu.

### 3.2. Tóm tắt

Tóm tắt cô đọng tài liệu thành thông tin liên quan với ít token hơn.
- **RAPTOR** (Sarthi et al., 2024) tóm tắt phân cấp để nắm cả thông tin cục bộ lẫn phụ thuộc xa. Vì dựa vào độ giống ngữ nghĩa nên có thể bỏ sót các liên kết tường minh không gần nghĩa.
- **MemTree** (Rezazadeh et al., 2024) và **ILM-TR** (Tang et al., 2024) cũng gom ngữ cảnh bằng độ giống embedding nên gặp cùng vấn đề.
- **SiReRAG** (Zhang et al., 2025a) mở rộng RAPTOR bằng tóm tắt phân cấp trên mệnh đề. Cách này nắm được quan hệ giữa các thực thể chung nhưng vẫn bỏ sót liên kết nhiều bước tường minh.

### 3.3. RAG với đồ thị tri thức

RAG dựa trên đồ thị là một lựa chọn khác để nắm quan hệ phức tạp. Các cách phổ biến là lấy trực tiếp bộ ba liên quan (Baek et al., 2023), trích đồ thị con (Gutiérrez et al., 2025; Sarmah et al., 2024; Li et al., 2024a), hoặc truy xuất theo đường đi (Chen et al., 2024a; Luo et al., 2024; Jiang et al., 2024b; Ma et al., 2025). Chúng có thể bỏ lỡ thông tin nằm ngoài đồ thị con hay đường đi được lấy.

Gần đây có các công trình tóm tắt phân cấp trên KG. **Graph RAG** (Edge et al., 2024) chia toàn bộ KG ngoại tuyến thành các cộng đồng và tóm tắt ở nhiều độ mịn. **MedGraphRAG** (Wu et al., 2025) dùng gắn thẻ phân cấp. Chúng hoạt động trên kho lớn, tĩnh và cần nhận diện cộng đồng toàn cục. Ngược lại, CLAIMS xử lý quan hệ **từng bước một quanh các mệnh đề trọng tâm**, không cần dò cộng đồng trước. Các cách kia còn tốn chi phí ban đầu cao và phải làm thêm để cập nhật khi có thông tin mới.

Cách khác là biến các tài liệu truy xuất thành đồ thị. Nhiều công trình kết hợp độ giống ngữ nghĩa của đoạn văn với thông tin cấu trúc. Nhưng khâu truy xuất dùng tác tử (Wang et al., 2024; Guo et al., 2024a) nên có thể bỏ lỡ thông tin ngoài đường đi, hoặc cần huấn luyện GNN (Li et al., 2025). CLAIMS dùng các liên kết tường minh theo định dạng RDF và tóm tắt theo lớp với LLM có sẵn. Một công trình khác tạo đồ thị nhỏ từ tài liệu (Zhang et al., 2025b) nhưng không dùng mệnh đề và nhắm tới viết tổng quan tài liệu thay vì QA.

> **Giải thích: vị trí của CLAIMS.**
>
> | | Đơn vị thông tin | Gom nhóm theo | Dựng khi nào |
> |---|---|---|---|
> | MedRAG | Đoạn văn | Không gom | Có câu hỏi |
> | RAPTOR | Đoạn văn | Giống nghĩa | Trước, trên tài liệu |
> | SiReRAG | Đoạn văn + mệnh đề | Giống nghĩa + chung thực thể | Trước, trên tài liệu |
> | Graph RAG | Thực thể, quan hệ | Cộng đồng trong đồ thị | Trước, trên cả kho |
> | **CLAIMS** | **Mệnh đề** | **Khoảng cách trên đồ thị** | **Khi có câu hỏi** |
>
> Cột cuối là cách dùng thông thường của từng phương pháp. Bài không nói rõ họ chạy RAPTOR và SiReRAG trên cả kho hay trên tài liệu đã truy xuất.

---

## 4. Phương pháp (mục 3 của bài)

CLAIMS xử lý việc nối bằng chứng phân tán ở nhiều tài liệu để giải câu hỏi y sinh. Phát biểu hình thức: cho câu hỏi `q`, tập phương án `A`, kho tài liệu phi cấu trúc cập nhật động `D`, dùng mô hình ngôn ngữ `L` để sinh đáp án đúng `a ∈ A`. Đầu ra cần thỏa ba yêu cầu:
1. Nhận diện và nối đầy đủ các quan hệ đa tài liệu.
2. Dùng hiệu quả cửa sổ ngữ cảnh có giới hạn của `L`.
3. Giảm nhiễu và giữ thông tin liên quan.

### 4.1. Bước 1: truy xuất

CLAIMS thu thập thông tin từ nhiều kho tri thức. Câu hỏi `q` trước hết được xử lý thành truy vấn phù hợp hơn bằng **viết lại câu hỏi** (Ma et al., 2023) và **sinh câu trả lời ứng viên HyDE** (Gao et al., 2023a). Truy vấn cuối gồm câu hỏi đã viết lại, các phương án và câu trả lời ứng viên, dùng để lấy các đoạn văn `d ∈ D`.

**Các kho và cách lấy** (Phụ lục A.1), mỗi nguồn lấy 3 tài liệu:

| Kho | Đặc điểm | Cách truy xuất |
|---|---|---|
| Simple Wikipedia | Giải thích khái niệm bằng ngôn ngữ đơn giản, giúp nối thực thể xuyên tài liệu | BM25 |
| Sách giáo khoa y khoa của MedQA | Kiến thức học thuật có hệ thống | BM25 + vector, gộp bằng RRF |
| StatPearls | Tham khảo lâm sàng | BM25 + vector, gộp bằng RRF |
| PubMed (tóm tắt và toàn văn) | Kết quả nghiên cứu mới | Vector, qua GLKB API; lấy thêm toàn văn nếu bài có trong PubMed Central |

Wikipedia và sách được cắt thành đoạn 1.000 token, gối nhau 200. Toàn văn PubMed Central được cắt theo ngữ nghĩa từng câu, ngưỡng ngắt 0,95. StatPearls được cắt phân cấp bằng script của MedRAG. Trước khi xử lý tiếp, mọi đầu vào được cắt lại để không quá 1.024 token.

> **Giải thích: HyDE.** Câu hỏi thường ngắn và dùng từ khác với tài liệu. HyDE cho mô hình "trả lời bừa" trước, kèm giải thích. Câu trả lời nháp có thể sai, nhưng nó dùng đúng kiểu từ ngữ của tài liệu nên tìm kiếm trúng hơn. Bài yêu cầu mô hình viết cả **lời giải thích**, vì chỉ có chữ cái phương án thì không giúp gì cho tìm kiếm.
>
> **Giải thích: RRF.** Điểm BM25 và điểm cosine khác thang nên không cộng trực tiếp được. RRF chỉ dùng thứ hạng: `điểm(d) = Σ 1/(k + hạng của d)`. Đoạn đứng cao ở cả hai bảng sẽ lên đầu. Giá trị hay dùng là k = 60; bài báo không ghi họ dùng bao nhiêu.

### 4.2. Bước 2: tách quan hệ (mục 3.1)

**Tách mệnh đề.** Để nối thông tin giữa các tài liệu, tài liệu được chia thành những mẩu ngắn, độc lập. Từ các đoạn `d`, mô hình `L` trích tập mệnh đề `C = {c1, c2, ..., cn}`. Mỗi mệnh đề phải:
- **Nguyên tử:** chỉ chứa một phát biểu, không chia nhỏ thêm được.
- **Tự đủ nghĩa:** hiểu được khi đứng một mình, không còn tham chiếu thực thể chưa rõ.

Cách chia này cải thiện bộ truy xuất (Chen et al., 2024b) và đặc biệt quan trọng cho bước xếp hạng lại và tóm tắt.

Việc tách chạy **hai lượt** (Phụ lục A.2). Lượt đầu tách mọi mệnh đề. Lượt sau đưa lại danh sách đã có và yêu cầu tìm phần còn sót. Sau đó khử trùng lặp trong từng tài liệu.

**Trích bộ ba.** Mỗi mệnh đề được giả định chỉ có một quan hệ chính, nên trích đúng **một** bộ ba (subj, pred, obj) theo phán đoán tốt nhất của LLM.

> **Giải thích: ví dụ (nhóm tự đặt).** Đoạn văn: *"Aspirin ức chế COX-1 không hồi phục. Nó làm giảm thromboxane A2 và do đó kéo dài thời gian chảy máu."*
>
> | Mệnh đề | Chủ thể | Quan hệ | Đối tượng |
> |---|---|---|---|
> | Aspirin ức chế COX-1 không hồi phục | aspirin | ức chế không hồi phục | COX-1 |
> | Aspirin làm giảm thromboxane A2 | aspirin | làm giảm | thromboxane A2 |
> | Giảm thromboxane A2 kéo dài thời gian chảy máu | giảm thromboxane A2 | kéo dài | thời gian chảy máu |
>
> Từ "Nó" đã được thay bằng "Aspirin". Đó là *decontextualized*.
>
> **Vì sao giữ cả câu mệnh đề, không chỉ giữ bộ ba?** Bộ ba bỏ mất điều kiện, liều, nhóm bệnh nhân. Bộ ba chỉ dùng để **biết nối vào đâu**, còn nội dung đưa đi tóm tắt là câu mệnh đề.

**Khi trích bộ ba bị hỏng** (Phụ lục A.3), lần lượt thử ba cách:
1. Đưa lại đầu ra lỗi và yêu cầu mô hình sửa đúng định dạng.
2. Hỏi riêng hai thực thể, rồi hỏi riêng quan hệ giữa chúng.
3. Dùng SciSpaCy lấy hai thực thể và gán quan hệ chung "associated".

### 4.3. Bước 3: dựng đồ thị (mục 3.2)

**Gộp thực thể trùng.** Dù bước trước đã giải quyết đồng tham chiếu, một thực thể vẫn có thể có nhiều cách viết. Cần gộp để mọi cách gọi cùng một khái niệm trỏ về cùng một nút. Embedding của các thực thể được gom cụm bằng phân cụm liên kết trung bình không trọng số (**UPGMA**; Sokal và Michener, 1958) với ngưỡng giống nhau **0,8**.

**Cấu trúc đồ thị.** Mỗi **nút** là một thực thể. Mỗi **cạnh** chứa mệnh đề `c` mà hai thực thể được trích ra và điểm liên quan `s`. Điểm do reranker `R` chấm theo độ liên quan của mệnh đề với câu hỏi. Mọi cạnh coi như vô hướng, và cho phép nhiều cạnh giữa hai nút.

> **Giải thích: điểm dễ nhầm.** Mệnh đề nằm ở **cạnh**, không phải ở nút. Vì vậy "khoảng cách giữa hai mệnh đề" là khoảng cách giữa hai cạnh: hai cạnh chung một nút thì cách nhau 1 bước.
>
> **Giải thích: UPGMA với ngưỡng 0,8.** Ban đầu mỗi thực thể là một cụm. Mỗi lượt gộp hai cụm có độ giống trung bình cao nhất, dừng khi không còn cặp nào từ 0,8 trở lên. "Type IIx fibers" và "type IIx muscle fibers" sẽ về một cụm.
> - Ngưỡng **thấp** quá: gộp nhầm "type I" với "type II", đồ thị sai.
> - Ngưỡng **cao** quá: không gộp được cách viết khác nhau, đồ thị rời rạc.

**Nút là con số** (Phụ lục A.4). Embedding của các con số thường giống nhau dù không liên quan ("15 mmHg" và "15%"). Nếu hơn nửa số ký tự của thực thể là chữ số thì không cho gộp. Bài cũng không dùng khoảng cách ký tự Levenshtein, vì hai tên y khoa chỉ khác vài chữ có thể mang nghĩa hoàn toàn khác.

> **Giải thích.** Ví dụ hypertension (tăng huyết áp) và hypotension (hạ huyết áp) chỉ khác vài chữ cái mà nghĩa ngược nhau.

### 4.4. Bước 4: chọn mệnh đề trọng tâm (mục 3.3)

Vì có nhiều tài liệu, phương pháp chọn vài mệnh đề trọng tâm `K` từ đồ thị `G` để có các điểm vào đa dạng:
1. Lấy **10** mệnh đề có điểm liên quan `s` cao nhất.
2. Với mỗi ứng viên, gom các mệnh đề cách 1 bước, ghép làm ngữ cảnh và sinh một **bản tóm tắt thử**.
3. Reranker chấm các bản tóm tắt thử, rồi xếp hạng lại 10 ứng viên theo điểm này. Cách này ưu tiên mệnh đề có khả năng cho ra bản tóm tắt tốt.
4. Bỏ mọi mệnh đề cách 1 bước với một mệnh đề hạng cao hơn trong `K`, vì các mệnh đề kề nhau sẽ cho bản tóm tắt tương tự.

> **Giải thích.** Bước 2–3 chấm "khu phố" quanh mệnh đề thay vì chỉ chấm mệnh đề đó. Một mệnh đề rất đúng chủ đề nhưng đứng trơ trọi sẽ kém hơn mệnh đề có nhiều láng giềng hữu ích.
>
> Bước 4 giống việc không đặt hai trạm xe buýt sát nhau: các gốc nên rải ra để phủ được nhiều phần của đồ thị. Vì vậy số trọng tâm cuối cùng thường ít hơn 10.

### 4.5. Bước 5: tóm tắt theo lớp (mục 3.3)

**Định nghĩa 1 (Lớp).** Cho mệnh đề trọng tâm `k` trong đồ thị `G`, lớp thứ `i` gồm mọi mệnh đề cách `k` đúng `i` bước.

Quá trình bắt đầu từ lớp **ngoài cùng** và đi vào trong. Với mỗi mệnh đề ở lớp hiện tại, xét các bản tóm tắt của những mệnh đề nối với nó ở lớp ngoài kế tiếp. Các bản tóm tắt này được tóm tắt cùng mệnh đề hiện tại để tạo ra bản tóm tắt của nó. Mỗi mệnh đề chỉ xử lý một lần và chỉ dùng bản tóm tắt của mệnh đề đã xử lý, nên không có chu trình. Lặp tới khi về đến mệnh đề trọng tâm.

**Kết quả.** Bản tóm tắt cuối của mỗi trọng tâm chứa thông tin từ **toàn bộ thành phần liên thông** của nó, nhấn vào mệnh đề ở giữa. Các bản tóm tắt được ghép theo thứ hạng liên quan, làm ngữ cảnh cho LLM trả lời.

> **Giải thích: chạy tay một ví dụ (nhóm tự đặt theo Hình 1).** Câu hỏi: loại sợi cơ nào mỏi trước khi chạy nước rút?
>
> | Mệnh đề | Từ tài liệu | Thực thể hai đầu |
> |---|---|---|
> | c1 (trọng tâm): Chạy nước rút huy động sợi type IIx | 1 | chạy nước rút – type IIx |
> | c2: Sợi type IIx có ATPase cao | 1 | type IIx – ATPase cao |
> | c3: ATPase cao làm cạn ATP nhanh | 2 | ATPase cao – cạn ATP |
> | c4: Cạn ATP gây mỏi cơ | 3 | cạn ATP – mỏi cơ |
>
> ```
> chạy nước rút ──c1── type IIx ──c2── ATPase cao ──c3── cạn ATP ──c4── mỏi cơ
>                gốc            lớp 1               lớp 2            lớp 3
> ```
>
> 1. **Lớp 3:** c4 không có gì ở ngoài, T4 = c4.
> 2. **Lớp 2:** T3 = tóm tắt(c3, T4) → "ATPase cao làm cạn ATP nhanh, từ đó gây mỏi cơ."
> 3. **Lớp 1:** T2 = tóm tắt(c2, T3) → "Sợi type IIx có ATPase cao nên cạn ATP nhanh và mau mỏi."
> 4. **Gốc:** T1 = tóm tắt(c1, T2) → "Chạy nước rút huy động sợi type IIx, loại sợi mau mỏi vì ATPase cao làm cạn ATP."
>
> Câu T1 không có trong tài liệu nào. Nó được **nối từ ba tài liệu**, và đó đúng là điều câu hỏi cần.
>
> **Vì sao đi từ ngoài vào?** Mỗi lần tóm tắt làm mất một ít chi tiết. Mệnh đề ở xa bị tóm tắt nhiều lần nên phai dần, còn mệnh đề gần gốc giữ được nhiều nhất. Thông tin càng gần câu hỏi càng được ưu tiên, không cần đặt trọng số.

**Khi quá dài** (Phụ lục A.5). Nếu các bản tóm tắt cần ghép vượt **2.000 token**, chúng được gom cụm bằng KMeans trên embedding, mỗi cụm tóm tắt lại. Vẫn dài thì lặp đệ quy.

Phụ lục nêu ba lợi ích của tóm tắt theo lớp: nắm được mọi thông tin trong thành phần liên thông, tự lọc nội dung không liên quan, và nhấn vào các mệnh đề gần trọng tâm.

> **Nhận xét.** Prompt tóm tắt (Prompt 5) dặn mô hình "khi phân vân thì giữ lại, đừng bỏ". Yêu cầu này kéo ngược với mục tiêu lọc nhiễu. Bài báo thừa nhận trong phần hạn chế là khâu khử nhiễu còn dựa hoàn toàn vào khả năng tự lọc của mô hình.
>
> **Liên hệ đồ án.** Nhóm giới hạn 3 lớp và 30 mệnh đề mỗi trọng tâm để kịp giờ. Phải đếm tỉ lệ đồ thị bị cắt và ghi vào báo cáo, vì bản gốc đi hết thành phần liên thông.

---

## 5. Thực nghiệm và kết quả (mục 4 của bài)

### 5.1. Dữ liệu

| Tập | Số câu | Dạng |
|---|---|---|
| PubMedQA | 500 | yes / no / maybe |
| MedQA | 1.273 | 4 phương án, đề thi bác sĩ Mỹ |
| MMLU Anatomy (A) | 135 | 4 phương án |
| MMLU College Biology (CB) | 144 | 4 phương án |
| MMLU Professional Medicine (PM) | 272 | 4 phương án |
| MMLU Clinical Knowledge (CK) | 265 | 4 phương án |
| MMLU College Medicine (CM) | 173 | 4 phương án |
| MMLU Medical Genetics (MG) | 100 | 4 phương án |
| MMLU validation (V) | 123 | Gộp validation của 6 môn, dùng để chỉnh |

### 5.2. Thiết lập

Mọi thí nghiệm QA dùng greedy decoding để lặp lại được. Kết quả lấy trung bình **5 lần chạy**: 1 lần giữ nguyên thứ tự phương án và 4 lần đảo, để kiểm soát thiên lệch vị trí. Cả việc tạo ngữ cảnh lẫn trả lời dùng **Mistral-7B-Instruct-v0.1**, vì thử nghiệm sơ bộ cho thấy mô hình chuyên ngành làm kém hơn ở việc phụ như trích thực thể.

Đầu ra của LLM đa dạng, nên đáp án được trích bằng chính Mistral-7B, ép về JSON bằng `lm-format-enforcer`.

Các mô hình khác (Phụ lục E):

| Việc | Mô hình |
|---|---|
| Embedding | bge-large-en-v1.5 |
| Reranker | bge-reranker-v2-gemma |
| LLM-as-a-judge | Mixtral-8x7B-Instruct-v0.1 |
| Che thực thể | Llama-3.3-70B-Instruct |
| Trích thực thể dự phòng | SciSpaCy `en_core_sci_scibert` |

GPU: L40S, A40 và H100. Chạy toàn bộ một lần tốn khoảng **1.750 giờ GPU**.

> **Liên hệ đồ án.** Nhóm có khoảng một đêm trên 8 GPU T4, tức chỉ một phần rất nhỏ của con số trên. Vì vậy nhóm rút gọn, không tái hiện toàn bộ.

### 5.3. So với các baseline RAG (mục 4.3)

So sánh với RAPTOR (tóm tắt phân cấp), KGP (sinh KG động), SiReRAG (tóm tắt mệnh đề) và MedRAG (truy xuất trực tiếp), dùng code và prompt của họ với chỉnh sửa nhỏ để tương thích với kho và khung đánh giá. Với MedRAG chỉ dùng độ giống embedding để chấm tài liệu.

**Bảng 1. Accuracy theo phương pháp**

| | A | CM | CB | PM | MG | CK | V | PMQA | MedQA | SE |
|---|---|---|---|---|---|---|---|---|---|---|
| MedRAG | 0,57 | 0,50 | 0,51 | 0,54 | 0,69 | 0,54 | 0,57 | 0,60 | 0,44 | 0,0027 |
| KGP | 0,48 | 0,46 | 0,52 | 0,52 | 0,61 | 0,54 | 0,55 | 0,54 | 0,44 | 0,0033 |
| SiReRAG | 0,58 | 0,53 | 0,58 | 0,62 | 0,70 | 0,59 | 0,65 | 0,55 | 0,51 | 0,0009 |
| RAPTOR | 0,56 | 0,57 | 0,62 | 0,61 | 0,72 | 0,64 | 0,66 | **0,68** | 0,50 | 0,0034 |
| **CLAIMS** | **0,62** | **0,60** | **0,64** | **0,64** | **0,74** | **0,66** | **0,70** | 0,61 | **0,52** | 0,0021 |

CLAIMS ngang hoặc hơn mọi baseline, cải thiện từ **1,46%** (so với RAPTOR) đến **11,64%** (so với KGP) trên các tập không phải validation. CLAIMS thấp hơn RAPTOR ở PubMedQA nhưng hơn ở mọi tập còn lại. Theo tác giả, điều này cho thấy biểu diễn có cấu trúc và tóm tắt theo lớp có lợi hơn cả duyệt đồ thị trực tiếp lẫn gom cụm ngữ nghĩa.

> **Nhận xét (nhóm tự tính từ Bảng 1).**
> - **Khoảng cách với RAPTOR nhỏ.** Trung bình 8 tập là 62,9 so với 61,3. Nếu tính theo số câu thì chỉ còn 58,3 so với 57,6, tức khoảng 0,7 điểm trên 2.862 câu.
> - **SE dễ gây hiểu nhầm.** SE khoảng 0,002–0,003 đo dao động khi **đảo phương án**, không đo sai số do **chọn câu hỏi**. Medical Genetics chỉ có 100 câu, sai số lấy mẫu khoảng 5 điểm, nên 0,74 so với 0,72 chưa nói lên điều gì. Bài không có kiểm định theo cặp.
> - **PubMedQA có đáp án lệch.** Trong 500 câu test có 276 câu "yes", tức luôn trả lời "yes" đã được 55,2%. KGP (0,54) và SiReRAG (0,55) không hơn mức này, CLAIMS (0,61) hơn khoảng 6 điểm.

### 5.4. Tổng quát hóa sang mô hình y khoa (mục 4.4)

Kiểm tra xem ngữ cảnh của CLAIMS có giúp cả những mô hình đã học nhiều văn bản y sinh không. Nếu có, nó cung cấp thông tin thật sự hữu ích, không chỉ bù kiến thức còn thiếu. Mỗi mô hình chạy hai lần: không ngữ cảnh, và có ngữ cảnh của CLAIMS ("Ctxs").

**Bảng 2. Accuracy của mô hình y khoa**

| | A | CM | CB | PM | MG | CK | V | PMQA | MedQA |
|---|---|---|---|---|---|---|---|---|---|
| MMed | 0,61 | 0,54 | 0,65 | 0,67 | 0,69 | 0,66 | 0,69 | 0,57 | 0,53 |
| MMed + Ctxs | 0,65 | 0,56 | 0,65 | 0,69 | 0,76 | 0,67 | 0,73 | 0,65 | 0,57 |
| BioMistral | 0,51 | 0,52 | 0,56 | 0,57 | 0,62 | 0,60 | 0,57 | 0,38 | 0,46 |
| BioMistral + Ctxs | 0,58 | 0,56 | 0,60 | 0,65 | 0,76 | 0,64 | 0,69 | 0,57 | 0,51 |
| Meditron 3 | 0,61 | 0,66 | 0,76 | 0,79 | 0,76 | 0,75 | 0,77 | 0,58 | 0,61 |
| Meditron 3 + Ctxs | 0,71 | 0,68 | 0,76 | 0,82 | 0,81 | 0,77 | 0,81 | 0,70 | 0,66 |
| Med42 | 0,70 | 0,67 | 0,79 | 0,77 | 0,77 | 0,76 | 0,80 | 0,53 | 0,62 |
| Med42 + Ctxs | 0,72 | 0,68 | 0,80 | 0,81 | 0,80 | 0,76 | 0,81 | 0,65 | 0,65 |

Cả bốn mô hình đều tăng, từ **3,27%** (Med42) đến **8,26%** (BioMistral) trên các tập không phải validation.

> **Nhận xét.** Một phần đáng kể của mức tăng đến từ PubMedQA. Bỏ PubMedQA ra, mức tăng trung bình của Med42 còn khoảng 2,0 điểm, Meditron 3 khoảng 3,9 và BioMistral khoảng 6,6. Mô hình càng mạnh thì lợi ích càng nhỏ.
>
> **Liên hệ đồ án.** Qwen3-4B mới hơn Mistral-7B v0.1 nhiều. Theo xu hướng trên, nhóm nên chuẩn bị tinh thần là CLAIMS giúp ít hơn con số trong bài.

### 5.5. Che thực thể (mục 4.5)

Để xem CLAIMS cải thiện **suy luận** hay chỉ khai thác kiến thức đã thuộc, tác giả che các thực thể y sinh. Mô hình không còn dựa vào liên tưởng học từ trước, còn cấu trúc logic vẫn giữ nguyên. Llama-3.3-70B tìm và thay thực thể chính bằng nhãn chung thuộc 13 loại, ví dụ `<Gene1>`, `<Disease2>`, nhất quán trong tài liệu, câu hỏi và phương án.

**Bảng 3. Accuracy khi che thực thể**

| | A | CM | CB | PM | MG | CK | V | PMQA | MedQA |
|---|---|---|---|---|---|---|---|---|---|
| HyDE (đưa thẳng tài liệu đã che) | 0,25 | 0,24 | **0,27** | 0,27 | 0,31 | 0,27 | 0,25 | 0,38 | 0,26 |
| CLAIMS | **0,26** | **0,30** | 0,26 | **0,30** | **0,35** | **0,32** | **0,32** | **0,42** | **0,28** |

Điểm thấp hơn hẳn bản không che, cho thấy việc che đã phá kiến thức gắn với thực thể. CLAIMS hơn ở 7 trong 8 tập không phải validation, trung bình 3%.

> **Giải thích.** Câu hỏi sau khi che có dạng: *"Bệnh nhân dùng `<Chemical1>` bị `<Phenotype2>`. Cơ chế là gì?"*. Muốn trả lời, mô hình phải thật sự đọc ngữ cảnh.
>
> **Nhận xét.** Đoán bừa giữa 4 phương án đã được 0,25. Các số 0,26–0,35 vì vậy vẫn rất gần mức đoán bừa. Kết quả cho thấy CLAIMS **đỡ hơn**, chưa cho thấy mô hình suy luận được khi bị che.

### 5.6. Ablation về accuracy (Phụ lục H)

Bốn cách thay thế, mỗi cách chạy một lần, greedy:
- **Baseline:** chỉ câu hỏi và phương án.
- **Rewrite:** viết lại câu hỏi để truy xuất, xếp hạng lại, đưa tài liệu vào tới khi đầy ngữ cảnh.
- **HyDE:** truy xuất bằng câu hỏi, phương án và câu trả lời nháp, rồi như trên.
- **Claim:** như HyDE nhưng cắt tài liệu thành mệnh đề, xếp hạng mệnh đề và đưa vào ngữ cảnh. Không có đồ thị, không tóm tắt.

**Bảng 13** (thứ tự cột khác Bảng 1)

| | V | A | CB | CM | PM | MG | CK | PMQA | MedQA |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0,55 | 0,46 | 0,57 | 0,46 | 0,51 | 0,60 | 0,54 | 0,50 | 0,44 |
| Rewrite | 0,47 | 0,44 | 0,45 | 0,38 | 0,48 | 0,62 | 0,43 | 0,59 | 0,46 |
| HyDE | 0,55 | 0,47 | 0,47 | 0,45 | 0,57 | 0,65 | 0,46 | **0,60** | 0,50 |
| Claim | 0,55 | 0,50 | 0,47 | 0,42 | 0,54 | 0,69 | 0,45 | 0,58 | 0,48 |
| **CLAIMS** | **0,69** | **0,59** | **0,67** | **0,58** | **0,61** | **0,78** | **0,68** | 0,59 | **0,52** |

CLAIMS hơn Rewrite trung bình 14,63% và hơn Claim 11,13% trên các tập không phải validation. Tác giả kết luận việc dựng đồ thị và tóm tắt cải thiện đáng kể so với chỉ dùng mệnh đề.

> **Nhận xét: đây là bảng quan trọng nhất cho đồ án.**
> - **RAG thường có thể làm hại.** Trung bình 8 tập: Baseline 51,0; Rewrite 48,1; HyDE 52,1; Claim 51,6; CLAIMS 62,7. Ở College Biology, HyDE và Claim đều thấp hơn Baseline tới 10 điểm.
> - **Chỉ tách mệnh đề thì gần như không giúp gì.** Toàn bộ phần lợi xuất hiện ở bước "đồ thị + tóm tắt".
> - **Chỗ trống:** bảng này nhảy thẳng từ Claim (không đồ thị, không tóm tắt) sang CLAIMS (có cả hai). Ta không biết phần lợi đến từ **đồ thị** hay chỉ từ **tóm tắt**. Bài có so đồ thị với cụm ngữ nghĩa ở mục 6, nhưng bằng điểm liên quan, không bằng accuracy.
>
> **Liên hệ đồ án.** Hệ thống **S3** của nhóm lấp đúng chỗ trống này: có tóm tắt nhưng gom theo ngữ nghĩa thay vì theo đồ thị. So S4 với S3 cho biết riêng đồ thị đóng góp bao nhiêu accuracy.

---

## 6. Đánh giá từng thành phần (mục 4.6, 4.7 và Phụ lục K)

Mọi kết quả dưới đây trên MMLU validation (123 câu), Mistral-7B, chạy một lần. Các độ đo dùng LLM làm giám khảo lấy xác suất token "Yes" so với "No".

### 6.1. Tách quan hệ

**Bảng 4**

| | Ref Score | Sem. Sim. | Claim Ret. |
|---|---|---|---|
| **Single-stage** (CLAIMS dùng): tách và làm tự đủ nghĩa trong một prompt | 0,94 | 0,90 | 1,00 |
| Two-stage: làm hai bước riêng | 0,95 | 0,90 | 1,00 |
| Direct-triples: trích thẳng bộ ba | 0,97 | 0,87 | 1,00 |
| Pairs-relations: trích thực thể trước, quan hệ sau | 0,99 | 0,82 | 1,00 |

- **Ref Score:** số lần nhắc thực thể tường minh chia tổng số tham chiếu. Cao nghĩa là ít đại từ mơ hồ.
- **Sem. Sim.:** độ giống embedding giữa tài liệu và các mệnh đề ghép lại. Cao nghĩa là giữ được nghĩa.
- **Claim Ret.:** tỉ lệ mệnh đề quan trọng (do LLM lớn liệt kê) còn được giữ.

Cách dựa trên thực thể có Ref Score cao hơn vì vốn không để lại đại từ. Cách dựa trên mệnh đề giữ nghĩa tốt hơn vì còn cấu trúc câu. Single-stage gần bằng two-stage nhưng rẻ hơn nhiều.

> **Nhận xét.** Claim Ret. bằng 1,00 ở cả bốn cách, nên độ đo này không phân biệt được gì. Khác biệt Ref Score chỉ 0,01–0,05 và không kèm khoảng tin cậy.

### 6.2. Dựng đồ thị

So **cộng đồng theo đồ thị** (láng giềng 1 bước quanh mệnh đề trọng tâm) với **cộng đồng theo ngữ nghĩa** (các mệnh đề có cosine > 0,8 với trọng tâm). Mỗi bên sinh bản tóm tắt, reranker chấm độ liên quan.

**Bảng 5.** Đồ thị cho điểm cao hơn **59,35%** số lần, ngữ nghĩa **40,65%**.

Tác giả giải thích: đồ thị tìm được những liên kết liên quan về chủ đề nhưng khác về nghĩa.

> **Nhận xét.** 59,35% của 123 câu là 73 thắng, 50 thua. Đồ thị có lợi thế nhưng không áp đảo: cứ 10 câu thì 4 câu cách ngữ nghĩa vẫn tốt hơn.

### 6.3. Tóm tắt đồ thị

**Bảng 6**

| | CLAIMS | Semantic | Subgraph |
|---|---|---|---|
| Faithfulness (không bịa) | 0,96 | **0,97** | 0,95 |
| Relevancy (liên quan câu hỏi) | 0,84 | **0,86** | 0,79 |
| Source Div. (tỉ lệ tài liệu được dùng) | **0,96** | 0,92 | 0,94 |

- CLAIMS dùng được nhiều nguồn nhất.
- Faithfulness hơi thấp hơn Semantic, có thể vì gọi LLM nhiều lần nên tăng nguy cơ bịa.
- Relevancy hơi thấp hơn vì có cả thông tin "bắc cầu": đứng riêng thì không liên quan, nhưng cần để nối các ý khác.

> **Giải thích: thông tin bắc cầu.** Trong ví dụ ở mục 4.5, c3 "ATPase cao làm cạn ATP" không nhắc tới chạy nước rút hay loại sợi cơ. Chấm riêng thì nó ít liên quan, nhưng bỏ nó đi thì chuỗi suy luận đứt.
>
> **Nhận xét.** Tóm tắt nhiều lớp tạo thêm cơ hội bịa. Trong y khoa, 4% nội dung không được tài liệu hỗ trợ là con số cần để ý.

### 6.4. Con người đánh giá (mục 4.7, Phụ lục B)

Một nghiên cứu sinh khoa học máy tính và một nghiên cứu viên sau tiến sĩ tin sinh học chấm độc lập 123 đồ thị.

**Bảng 12**

| | Graph Comprehensiveness | Claim Accuracy |
|---|---|---|
| Người chấm 1 | 0,95 | 0,91 |
| Người chấm 2 | 0,92 | 0,95 |
| Đồng thuận (lệch ≤ 0,10) | 74% | 72% |

- **Graph Comprehensiveness:** các khái niệm chính trong bản tóm tắt có mặt trong thực thể của đồ thị không.
- **Claim Accuracy:** mệnh đề có thể đã được rút ra từ tài liệu nguồn không.

> **Nhận xét.** "Đồng thuận" ở đây là hai điểm lệch không quá 0,10, không phải Cohen's κ, nên chưa trừ phần trùng hợp ngẫu nhiên. Nhóm sẽ dùng κ khi chấm mệnh đề.

---

## 7. Kết luận, hạn chế, đạo đức

### 7.1. Kết luận (mục 5 của bài)

CLAIMS là phương pháp mới cho QA y sinh dựa trên truy xuất, nhắm vào thách thức nhận diện và tận dụng quan hệ đa tài liệu. Phương pháp dùng mệnh đề dựng đồ thị cục bộ, tóm tắt theo lớp từ đồ thị, rồi đưa bản tóm tắt làm ngữ cảnh cho một mô hình nhỏ. CLAIMS cải thiện ổn định so với các baseline RAG (1,46–11,64%) và tăng cường được các mô hình chuyên ngành (3,27–8,26%). Thí nghiệm che thực thể cho thấy lợi ích về suy luận, và đánh giá từng thành phần cho thấy mỗi bước đều vững.

### 7.2. Hạn chế (mục 6 của bài)

- **Khử nhiễu:** hiện dựa vào khả năng khử nhiễu sẵn có của việc tóm tắt. Tác giả không xóa hẳn mệnh đề không liên quan vì muốn giữ các liên kết bắc cầu. Tương lai sẽ cải thiện việc phát hiện và loại thông tin mâu thuẫn.
- **Mô hình:** mới thử Mistral-7B-Instruct-v0.1. Dự định thử mô hình mới hơn cùng nhiều kho và benchmark khác.
- **Hiệu quả tách mệnh đề:** dùng LLM nên chi phí tăng theo lượng tài liệu. Có thể kết hợp với tiền xử lý rẻ hơn.
- **Suy luận dạng tự do:** bài chỉ đánh giá trắc nghiệm. Cách này chuẩn hóa được việc chấm nhưng có thể chưa phản ánh hết độ phức tạp thực tế. Mở rộng sang trả lời tự do cần điều chỉnh cách tóm tắt và xây dựng độ đo phù hợp.
- **Truy vết nguồn:** gộp nhiều tầng làm khó lần một mệnh đề trong bản tóm tắt về đúng câu nguồn. Phụ lục J giảm nhẹ bằng cách xếp hạng lại các tài liệu có trên đường đi trong đồ thị, nhưng chỉ ở mức tài liệu, không tới mức câu.

### 7.3. Đạo đức và rò rỉ dữ liệu (mục 7 của bài)

Hệ thống kế thừa các giới hạn của LLM trong y tế. Không dùng để chẩn đoán hay quyết định điều trị nếu không có chuyên gia giám sát. Đồ thị phản ánh cả thiên lệch của tài liệu nguồn.

Về rò rỉ: giống các cách RAG khác, tài liệu truy xuất **có thể trùng với dữ liệu đánh giá**. Tác giả theo thông lệ đánh giá chung và cho rằng việc hơn các baseline là dấu hiệu của đóng góp thật.

> **Nhận xét.** Rủi ro lớn nhất ở PubMedQA: câu hỏi được viết từ một bài PubMed, còn PubMed là một trong các kho. Truy xuất có thể trả về đúng bài gốc kèm kết luận.
>
> **Liên hệ đồ án.** Nhóm loại bài gốc theo PMID khỏi kết quả truy xuất trong mọi hệ thống.

---

## 8. Phụ lục

### 8.1. Các prompt chính (dịch rút gọn)

**Prompt 1: tách mệnh đề**
> Trích TẤT CẢ mệnh đề từ văn bản y khoa này thành các phát biểu độc lập. Với mỗi mệnh đề:
> 1. Làm cho nó nguyên tử: tách các phát hiện hay số đo gộp chung thành từng mệnh đề riêng.
> 2. Làm cho nó đứng một mình bằng cách đưa vào MỌI ngữ cảnh cần thiết: loại và thời gian nghiên cứu, đặc điểm và cỡ mẫu, bối cảnh, bệnh liên quan, ý nghĩa thống kê nếu có.
> 3. Viết thành câu hoàn chỉnh: tránh "nghiên cứu cho thấy", dùng thuật ngữ đầy đủ, hiểu được mà không cần ngữ cảnh khác.
>
> *(Kèm ví dụ xấu, như "Huyết áp và nhịp tim cải thiện.", và ví dụ tốt có đủ nơi, năm, cỡ mẫu, khoảng tin cậy.)*
>
> Bắt đầu mỗi mệnh đề bằng "CLAIM:" trên một dòng mới. Đưa vào mọi phát hiện, dù nhỏ.

**Prompt 2: tìm mệnh đề còn sót**
> Cho các mệnh đề đã có, tìm thêm những mệnh đề CHƯA được ghi. KHÔNG sửa hay nhắc lại mệnh đề cũ. Nếu đã đủ, trả lời "NO_ADDITIONAL_CLAIMS".

**Prompt 3: câu trả lời nháp cho HyDE**
> Xét câu hỏi và các phương án sau. Chọn đáp án đúng và giải thích quyết định của bạn.

**Prompt 4: tóm tắt thử cho mệnh đề trọng tâm**
> Câu hỏi: … Mệnh đề chính: … Các mệnh đề liên quan từ cộng đồng cục bộ: …
> Hãy phân tích đầy đủ mệnh đề chính liên hệ với câu hỏi thế nào, có xét ngữ cảnh từ các mệnh đề liên quan.

**Prompt 5: tóm tắt theo lớp**
> Nhiệm vụ của bạn là làm giàu và đặt mệnh đề vào ngữ cảnh bằng thông tin liên quan. Bản tóm tắt phải: (1) giữ MỌI thông tin quan trọng của mệnh đề gốc; (2) tích hợp ngữ cảnh liên quan; (3) nói rõ các quan hệ ngầm; (4) lọc thông tin thừa hoặc không liên quan.
> Giữ đúng dữ kiện, không suy đoán. Khi phân vân, hãy đưa vào thay vì bỏ ra.

**Prompt 6: trích bộ ba**
> Cho mệnh đề sau, xác định MỘT quan hệ quan trọng nhất. Ghi đúng một bộ ba với "SUBJECT", "PREDICATE", "OBJECT" trên các dòng riêng. Mọi trường phải có nội dung lấy từ mệnh đề.
>
> *Ví dụ: "Early cast-related complaints predicted the development of complex regional pain syndrome." → SUBJECT: early cast-related complaints; PREDICATE: predict; OBJECT: development of complex regional pain syndrome.*

**Prompt 7: trả lời**
> Contexts: {các bản tóm tắt} · Question: {câu hỏi} · Answer Options: {phương án}

**Prompt 12, 13, 14: chấm bản tóm tắt.** Lần lượt hỏi Yes/No: mệnh đề này có được rút ra từ tài liệu kia không (source diversity); tài liệu có hỗ trợ mệnh đề không (faithfulness); mệnh đề có liên quan tới việc trả lời câu hỏi không (relevancy).

### 8.2. Thời gian chạy (Phụ lục A.6)

**Bảng 7. Từng bước của CLAIMS**

| Bước | Giây |
|---|---|
| Tách mệnh đề | 121,75 |
| Trích bộ ba | 116,82 |
| Dựng đồ thị | 5,14 |
| Tóm tắt đồ thị | 39,98 |
| Trả lời | 1,62 |

**Bảng 8. So với phương pháp khác (giây mỗi câu)**

| MedRAG | KGP | RAPTOR | CLAIMS song song (ước tính) | CLAIMS tuần tự | SiReRAG |
|---|---|---|---|---|---|
| 8,45 | 46,39 | 66,00 | 80,55 | 285,29 | 1.139,42 |

Con số song song là **xấp xỉ**: tác giả chưa có hạ tầng song song đầy đủ, nên lấy thời gian của tài liệu chậm nhất ở mỗi bước. Dùng continuous batching của vLLM, thời gian tuần tự trên MMLU validation giảm từ 245,31 xuống 118,69 giây.

> **Nhận xét.** Bài viết "bước tốn nhất là trích bộ ba", nhưng Bảng 7 cho thấy tách mệnh đề (121,75) nhỉnh hơn trích bộ ba (116,82). Hai bước này cộng lại chiếm khoảng 84% thời gian.
>
> **Liên hệ đồ án.** Vì vậy nhóm trích mệnh đề và bộ ba **trong cùng một lượt gọi**. Thử trên 8 đoạn sách giáo khoa ngày 29/12, cả 80 dòng ra đúng định dạng.

### 8.3. Chọn tham số (Phụ lục A.7)

**Bảng 9. Trên MMLU validation**

| Ngưỡng gộp 0,5 | 0,6 | 0,7 | **0,8** | 0,9 | 5 trọng tâm | 15 trọng tâm |
|---|---|---|---|---|---|---|
| 0,67 | 0,69 | 0,71 | **0,70** | 0,68 | 0,67 | 0,70 |

Các cấu hình ngưỡng dùng 10 trọng tâm. Các cấu hình 5 và 15 trọng tâm dùng ngưỡng 0,8. Ngưỡng 0,7 nhỉnh hơn trên validation, nhưng 0,8 tốt hơn khi tính trên mọi benchmark (Bảng 10), nên tác giả cho rằng 0,7 có thể đã quá khớp với validation.

> **Nhận xét.** Lý do giữ 0,8 dựa vào kết quả trên **tập test**. Đúng quy trình thì tham số chỉ nên chọn bằng validation. Chú thích Bảng 10 nói 0,8 "ngang hoặc hơn ở mọi tập", nhưng 0,7 nhỉnh hơn ở Anatomy (0,63 so với 0,62) và validation (0,71 so với 0,70).
>
> **Liên hệ đồ án.** Nhóm khóa tham số sau khi chạy validation và không đổi theo kết quả test.

### 8.4. Vai trò của từng kho (Phụ lục A.8)

**Bảng 11. Thêm dần các kho, trên MMLU validation**

| Không truy xuất | + Simple Wikipedia | + Sách y khoa | + StatPearls | + PubMed |
|---|---|---|---|---|
| 0,54 | 0,57 | 0,63 | 0,64 | 0,70 |

Sách y khoa và PubMed đều thêm 6 điểm, StatPearls chỉ thêm 1.

> **Nhận xét.** Mức thêm phụ thuộc **thứ tự** cộng vào. StatPearls thêm ít có thể vì sách y khoa đã phủ phần lớn nội dung.
>
> **Liên hệ đồ án.** Nếu thiếu thời gian, bỏ StatPearls trước. Sách và PubMed là hai kho đáng giữ nhất.

### 8.5. Vì sao trả lời sai (Phụ lục C và D)

Tác giả so các câu đúng và sai theo hai nhóm đặc trưng:

| Đặc trưng | Kết quả |
|---|---|
| **Hình dạng đồ thị** (số nút, số cạnh, mật độ, bậc, đường kính…) | Gần như không dự báo được. Chỉ số thành phần rời nhau có ý nghĩa yếu (p = 0,050; Cohen's d = 0,34) |
| **Nội dung** (điểm reranker của các bản tóm tắt ghép lại) | Phân biệt được đúng và sai: 8,46 so với 7,48 (Mann–Whitney p = 0,0097; d = 0,46) |

Kết luận: đúng hay sai chủ yếu do **chất lượng nội dung**, không do cấu trúc đồ thị. Có hai kiểu thất bại: (1) đồ thị thưa hoặc rời nên nội dung cần thiết không vào được; (2) đồ thị đủ liên kết nhưng tài liệu thiếu chi tiết quyết định.

**Bốn ca minh họa:**

| Ca | Câu hỏi | Kết quả | Vì sao |
|---|---|---|---|
| D.1 | Sợi cơ nào mỏi trước khi chạy nước rút? | Đúng (D, type IIx) | Ngữ cảnh nêu type IIx mau mỏi khi vận động mạnh và type I chống mỏi, đủ để loại trừ |
| D.2 | Khi vận động, cái gì kích thích tiết adrenaline? | Đúng (D, hoạt động giao cảm) | Có cả cơ chế chung lẫn con đường hóa học qua acetylcholine |
| D.3 | Yếu tố nào **không** quan trọng với chạy marathon? | Sai: chọn A (điều hòa nhiệt), đúng là D (ATP và phosphocreatine) | Ngữ cảnh chứng minh A, B, C đều quan trọng nhưng không nhắc gì tới D |
| D.4 | Dấu hiệu nào **không** gặp khi xuất huyết trong nặng? | Sai: chọn C (lú lẫn), đúng là B (nhịp chậm) | Không có thông tin về nhịp tim và nhịp thở khi mất máu |

> **Nhận xét.**
> - Cả hai ca sai đều là câu **phủ định** ("không quan trọng", "không gặp"). Tài liệu hiếm khi viết "X không liên quan tới Y", nên truy xuất khó tìm được bằng chứng cho đáp án. Tác giả không nêu điểm chung này. Đây mới là hai ca, cần đếm trên nhiều câu hơn.
> - Ở D.3, ngữ cảnh đã đủ để **loại trừ**: A, B, C đều quan trọng thì còn lại D. Mô hình 7B vẫn chọn A, tức lỗi còn nằm ở khâu suy luận.
>
> **Liên hệ đồ án.** Khi phân tích lỗi, thêm một cột "câu phủ định" và so accuracy của nhóm này với phần còn lại.

---

## 9. Đọc phản biện

### 9.1. Điểm mạnh
- **Ý tưởng hợp với bài toán.** Suy luận nhiều bước cần nối dữ kiện, và đồ thị theo thực thể chung làm đúng việc đó.
- **Không cần huấn luyện, không cần KG dựng sẵn.** Đổi kho tài liệu là dùng được ngay.
- **Đánh giá nhiều mặt:** 8 tập, 4 mô hình y khoa, che thực thể, từng thành phần, con người chấm, phân tích thất bại.
- **Báo cáo cả điểm yếu:** chậm hơn, thua RAPTOR ở PubMedQA, thua Semantic về faithfulness và relevancy.

### 9.2. Điểm yếu và chỗ trống

| Vấn đề | Vì sao đáng chú ý |
|---|---|
| Thiếu ablation "có tóm tắt, không đồ thị" theo accuracy | Không tách được công của đồ thị và công của tóm tắt |
| Không kiểm định theo cặp; SE chỉ đo dao động khi đảo phương án | Khoảng cách với RAPTOR nhỏ, tính theo số câu chỉ khoảng 0,7 điểm |
| Chỉ một mô hình chính, khá cũ | Bảng 2 gợi ý mô hình mạnh được lợi ít hơn |
| Tham số 0,8 được biện minh bằng kết quả test | Có thể làm đẹp số liệu |
| PubMedQA có thể rò rỉ, và nhãn "yes" chiếm 55,2% | Accuracy ở tập này khó diễn giải |
| Khi che thực thể, điểm gần mức đoán bừa | Bằng chứng về "cải thiện suy luận" còn yếu |
| Tốn thời gian: hơn 30 lần MedRAG khi chạy tuần tự | Khó dùng thực tế |
| Link code trả về lỗi 404 (kiểm tra ngày 29/12/2026) | Không đối chiếu được chi tiết cài đặt |

### 9.3. Những chi tiết bài không nói rõ
Nhóm phải tự quyết và ghi lại trong báo cáo:
- Hằng số `k` của RRF.
- Độ dài tối đa của mỗi bản tóm tắt.
- Số mệnh đề trung bình mỗi câu, và kích thước đồ thị.
- Mệnh đề nối với nhiều mệnh đề ở lớp ngoài: ghép các bản tóm tắt theo thứ tự nào. Một bản tóm tắt ở lớp ngoài có được dùng cho nhiều mệnh đề lớp trong không.
- Hai mệnh đề cùng lớp và chạm nhau thì có dùng của nhau không. Theo mô tả, mỗi mệnh đề chỉ nhận từ lớp ngoài kế tiếp.

---

## 10. Từ bài báo đến đồ án của nhóm

| Bài báo | Nhóm làm | Vì sao |
|---|---|---|
| So với RAPTOR, KGP, SiReRAG, MedRAG | S0–S4: thêm từng yếu tố một | Trả lời được câu hỏi "phần nào có ích", và vừa thời gian |
| Không tách công của đồ thị và tóm tắt | S3: tóm tắt theo cụm ngữ nghĩa | Lấp chỗ trống lớn nhất của bài |
| Mistral-7B-v0.1 | Qwen3-4B | Hướng tương lai do chính tác giả nêu, và vừa T4 |
| Chỉ tiếng Anh | VM14K, truy xuất liên ngữ Việt → Anh | Phần đề xuất của nhóm, có dữ liệu tiếng Việt |
| SE qua 5 lần đảo | Thêm khoảng tin cậy bootstrap và so theo cặp | Biết chênh lệch có đáng tin không |
| PubMedQA không lọc bài gốc | Loại theo PMID | Tránh lộ đáp án |

**Ba câu cần nói được khi trình bày đồ án:**
1. CLAIMS biến việc "đọc nhiều tài liệu rồi tự nối" thành "đọc bản tóm tắt đã nối sẵn".
2. Chỉ tách mệnh đề thì không giúp (Bảng 13). Phần lợi nằm ở bước nối và tóm tắt.
3. Nhóm kiểm tra điều bài chưa kiểm tra: phần lợi đó đến từ đồ thị hay chỉ từ việc tóm tắt.

---

## 11. Câu hỏi tự kiểm tra

Tự trả lời trước rồi mới mở đáp án.

**1.** Vì sao gọi là đồ thị "cục bộ"? Khác Graph RAG ở điểm nào?
<details><summary>Đáp án</summary>
Đồ thị chỉ dựng từ các đoạn văn truy xuất cho một câu hỏi. Graph RAG dựng một đồ thị cho cả kho từ trước, tốn chi phí ban đầu và phải cập nhật khi kho thay đổi.
</details>

**2.** Trong đồ thị của CLAIMS, nút là gì, cạnh là gì? Khi nào hai mệnh đề cách nhau 1 bước?
<details><summary>Đáp án</summary>
Nút là thực thể, cạnh là mệnh đề kèm điểm liên quan. Hai mệnh đề cách nhau 1 bước khi chung một thực thể.
</details>

**3.** Vì sao không chỉ gom các đoạn gần nghĩa như RAPTOR?
<details><summary>Đáp án</summary>
Hai mẩu thông tin cần nối để suy luận có thể nói hai chuyện khác nhau, nên embedding không gần. Chúng chỉ chung một thực thể trung gian.
</details>

**4.** Nếu bỏ bước gộp thực thể, đồ thị sẽ ra sao?
<details><summary>Đáp án</summary>
Cùng một khái niệm viết khác nhau sẽ thành các nút khác nhau. Đồ thị rời rạc, mất các liên kết giữa tài liệu, và tóm tắt theo lớp không còn gì để nối.
</details>

**5.** Vì sao tóm tắt từ ngoài vào trong?
<details><summary>Đáp án</summary>
Để bản tóm tắt cuối tập trung vào mệnh đề trọng tâm. Thông tin ở xa đi qua nhiều lần tóm tắt nên phai dần, thông tin gần được giữ nhiều hơn.
</details>

**6.** Bảng 13 cho thấy điều gì về việc chỉ dùng mệnh đề?
<details><summary>Đáp án</summary>
Trung bình 8 tập, Claim đạt 51,6, gần bằng Baseline 51,0 và HyDE 52,1. Chỉ đổi đơn vị từ đoạn văn sang mệnh đề gần như không giúp. CLAIMS đầy đủ đạt 62,7.
</details>

**7.** SE = 0,0021 có nghĩa là chênh 2 điểm ở Medical Genetics là chắc chắn không?
<details><summary>Đáp án</summary>
Không. SE đó đo dao động giữa 5 lần đảo phương án, tính trên trung bình các tập. Medical Genetics chỉ có 100 câu, sai số do chọn câu hỏi khoảng 5 điểm.
</details>

**8.** Vì sao relevancy của CLAIMS thấp hơn cách gom ngữ nghĩa mà tác giả vẫn coi là chấp nhận được?
<details><summary>Đáp án</summary>
CLAIMS giữ các mệnh đề bắc cầu: đứng riêng thì ít liên quan tới câu hỏi, nhưng cần để nối các mệnh đề khác.
</details>

**9.** Hai ca thất bại trong Phụ lục D có điểm gì chung?
<details><summary>Đáp án</summary>
Cả hai là câu phủ định ("không quan trọng", "không gặp"), và ngữ cảnh không có thông tin về phương án đúng.
</details>

**10.** So sánh S4 với S3 trong đồ án trả lời câu hỏi nào mà bài báo bỏ ngỏ?
<details><summary>Đáp án</summary>
Cả hai đều tóm tắt các mệnh đề, chỉ khác cách gom: S3 theo độ giống ngữ nghĩa, S4 theo đồ thị. Chênh lệch accuracy cho biết riêng đồ thị đóng góp bao nhiêu.
</details>
