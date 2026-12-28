# Đọc hiểu bài báo CAMEC — bản dịch và giải thích

> **Bài báo:** Yukang Wu, Xiyuan Jia, Jiayi Wu, Hongchen Yu, Yuhan Qiu, Guohua Wu. *CAMEC: Complexity-Aware Multi-Expert Collaboration for Reliable Chinese Medical Question Answering.* ACL 2026 (Long Papers), tr. 38427–38457. Tệp gốc: [2026.acl-long.1781.pdf](2026.acl-long.1781.pdf).
>
> **Cách đọc tệp này**
> - Phần chữ thường là **bản dịch** sát nghĩa từ bài báo.
> - Khối **Giải thích** diễn giải lại bằng lời dễ hiểu và bổ sung kiến thức nền.
> - Khối **Nhận xét** là đánh giá phản biện của nhóm. Bài báo không viết những điều này.
> - Khối **Liên hệ đồ án** nói phần đó ảnh hưởng đến lựa chọn nào của ViCAMEC.
>
> Thuật ngữ tiếng Anh được giữ trong ngoặc ở lần đầu xuất hiện. Xem thêm Mục 0.2.

---

## Mục lục

- [0. Đọc nhanh](#0-đọc-nhanh)
- [1. Tóm tắt (Abstract)](#1-tóm-tắt-abstract)
- [2. Giới thiệu (Introduction)](#2-giới-thiệu-mục-1-của-bài)
- [3. Các nghiên cứu liên quan (Related Work)](#3-các-nghiên-cứu-liên-quan-mục-2-của-bài)
- [4. Phương pháp (Method)](#4-phương-pháp-mục-3-của-bài)
- [5. Thực nghiệm (Experiments)](#5-thực-nghiệm-mục-4-của-bài)
- [6. Kết quả và phân tích (Results and Analysis)](#6-kết-quả-và-phân-tích-mục-5-của-bài)
- [7. Kết luận, hạn chế, đạo đức](#7-kết-luận-hạn-chế-đạo-đức-mục-6-và-các-phần-sau)
- [8. Phụ lục](#8-phụ-lục-appendix)
- [9. Đọc phản biện: tổng hợp điểm mạnh, điểm yếu](#9-đọc-phản-biện-tổng-hợp)
- [10. Từ bài báo đến các lựa chọn của nhóm](#10-từ-bài-báo-đến-các-lựa-chọn-của-nhóm)
- [11. Câu hỏi tự kiểm tra](#11-câu-hỏi-tự-kiểm-tra)

---

## 0. Đọc nhanh

### 0.1. Bài báo trong một trang

**Bài toán.** Cho một câu hỏi y khoa bằng tiếng Trung (trong thực nghiệm là **câu trắc nghiệm đề thi y khoa**), cần trả lời đúng và đáng tin cậy.

**Vấn đề của cách làm cũ.**
- Một LLM trả lời một mình dễ "bịa" (hallucination).
- RAG thông thường lấy được tài liệu nhưng không ai kiểm tra lại.
- Hệ đa tác tử (multi-agent) thì luôn gọi đủ mọi tác tử, kể cả với câu dễ, nên tốn kém.

**Ý tưởng của CAMEC.** Bài báo ví hệ thống như một hội đồng bác sĩ:
1. **Đào tạo bác sĩ** (huấn luyện, làm một lần): tinh chỉnh Qwen3-8B qua 3 giai đoạn: làm quen ngôn ngữ y khoa → biết làm theo yêu cầu → biết suy luận lâm sàng.
2. **Phân loại ca bệnh** (router): một mô hình nhỏ đánh giá câu hỏi dễ, vừa hay khó, rồi quyết định mời mấy chuyên gia.
   - Dễ: chỉ mời người "suy luận bằng kiến thức trong đầu" (CoT).
   - Vừa: mời thêm người "tra tài liệu" (RAG).
   - Khó: mời thêm người "tra sơ đồ tri thức" (KG).
3. **Hội chẩn** (judge): một "trưởng khoa" (LLM-as-a-Judge) chấm điểm báo cáo của từng chuyên gia theo độ đúng, đủ và an toàn.
   - Nếu chưa ai đạt 8/10, trưởng khoa góp ý và các chuyên gia viết lại, tối đa 3 vòng.
   - Khi có người đạt, trưởng khoa tổng hợp ý kiến (ưu tiên người điểm cao) thành kết luận cuối.

**Kết quả.**
- Accuracy 78.86% (CMExam), 84.15% (MedQA-CN), 78.51% (CMMLU-Med), 74.40% (CMB-exam). Cả bốn đều cao hơn mô hình tốt nhất trước đó, HuatuoGPT-o1-7B, khoảng 4–5 điểm.
- Router giúp giảm khoảng 22.5% số lần gọi chuyên gia mà accuracy chỉ giảm 0.21 điểm.

**Sơ đồ (dựa theo Hình 2 của bài):**

```
                     ┌─────────── HUẤN LUYỆN (offline) ───────────┐
                     │ Qwen3-8B ──SFT1──► SFT2 ──► SFT3 (LoRA)     │
                     │ Router Qwen3-0.6B học từ 8.000 nhãn         │
                     │ do DeepSeek-R1 gán                          │
                     └─────────────────────────────────────────────┘

câu hỏi q ──► ROUTER: tính độ phức tạp ──► LOW / MEDIUM / HIGH
                         │
     LOW ─► [CoT]        MEDIUM ─► [CoT, RAG]       HIGH ─► [CoT, RAG, KG]
                         │
            các chuyên gia viết báo cáo SONG SONG
                         │
                         ▼
                JUDGE chấm từng báo cáo: S = 0.6·đúng + 0.2·đủ + 0.2·an toàn
                         │
          ┌──────────────┴───────────────┐
     max S < 8 và chưa quá 3 vòng     có báo cáo ≥ 8 (hoặc hết vòng)
          │                              │
   góp ý → chuyên gia viết lại      TỔNG HỢP có trọng số → câu trả lời cuối
          └──► quay lại chấm
```

### 0.2. Từ điển thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| **LLM** (Large Language Model) | Mô hình ngôn ngữ lớn, ví dụ GPT-4, Qwen. Sinh văn bản bằng cách đoán từng token tiếp theo |
| **Token** | Đơn vị văn bản mà mô hình xử lý: một từ, một phần từ, hoặc một chữ Hán |
| **QA** (Question Answering) | Hỏi đáp. Ở bài này là trả lời câu trắc nghiệm y khoa |
| **Benchmark** | Bộ đề chuẩn để so sánh các mô hình, ví dụ CMExam |
| **Accuracy** | Tỉ lệ câu trả lời đúng (%) |
| **Baseline** | Hệ thống đối chứng để so sánh |
| **SOTA** (state of the art) | Kết quả tốt nhất hiện có |
| **Hallucination** (ảo giác) | Mô hình nói sai nhưng nghe rất tự tin |
| **Grounding** (bám dữ kiện) | Câu trả lời dựa trên bằng chứng có thật thay vì "nhớ mang máng" |
| **SFT** (Supervised Fine-Tuning) | Tinh chỉnh có giám sát: huấn luyện tiếp mô hình trên các cặp (đầu vào, đầu ra mẫu) |
| **LoRA** (Low-Rank Adaptation) | Cách tinh chỉnh rẻ: đóng băng mô hình gốc, chỉ học thêm hai ma trận nhỏ ghép vào mỗi lớp. **Rank** là kích thước ma trận nhỏ đó (bài dùng 16) |
| **QLoRA** | LoRA trên mô hình nén 4-bit, tốn ít bộ nhớ GPU hơn. Nhóm dùng cái này, bài báo thì không |
| **Catastrophic forgetting** | Học cái mới thì quên cái cũ |
| **Replay** | Trộn lại một ít dữ liệu cũ khi học cái mới, để chống quên |
| **CoT** (Chain-of-Thought) | Chuỗi suy luận: mô hình viết ra từng bước suy nghĩ trước khi kết luận |
| **RAG** (Retrieval-Augmented Generation) | Sinh có tăng cường truy xuất: tìm tài liệu liên quan rồi đưa vào prompt để mô hình dựa vào |
| **Embedding** | Biến một đoạn văn thành vector số. Hai đoạn cùng nghĩa thì vector gần nhau |
| **Vector database** | CSDL lưu vector và tìm nhanh vector gần nhất. Bài dùng Milvus, nhóm dùng FAISS |
| **ANN, IVF** | Tìm láng giềng gần đúng (Approximate Nearest Neighbor). IVF chia vector thành `nlist` cụm, khi tìm chỉ xét `nprobe` cụm gần nhất, nên nhanh hơn xét hết |
| **Top-k** | Lấy k kết quả gần nhất (bài dùng k = 3) |
| **KG** (Knowledge Graph) | Đồ thị tri thức. Đỉnh là thực thể (bệnh, triệu chứng, thuốc…), cạnh là quan hệ (bệnh → có triệu chứng → ho) |
| **Entity linking** | Liên kết thực thể: tìm trong câu hỏi những cụm từ ứng với đỉnh nào của KG |
| **Subgraph** | Đồ thị con: phần KG quanh các thực thể đã liên kết |
| **Neo4j, Cypher** | Neo4j là CSDL đồ thị, Cypher là ngôn ngữ truy vấn của nó. Nhóm thay bằng NetworkX |
| **Router** | Bộ định tuyến: quyết định gọi chuyên gia nào |
| **Classifier** | Bộ phân loại, ở đây phân loại câu hỏi vào 3 lớp LOW / MEDIUM / HIGH |
| **LLM-as-a-Judge** | Dùng LLM để chấm điểm đầu ra của LLM khác (hoặc của chính nó) |
| **Threshold τ** | Ngưỡng chấp nhận (bài dùng τ = 8 trên thang 10) |
| **Consensus** | Đồng thuận: gộp nhiều ý kiến thành một |
| **Softmax** | Biến một dãy điểm thành tỉ trọng có tổng bằng 1. Điểm cao hơn thì tỉ trọng lớn hơn theo hàm mũ |
| **Ablation study** | Thí nghiệm "tháo từng bộ phận ra" để đo mỗi bộ phận đóng góp bao nhiêu |
| **Inference** | Suy luận: chạy mô hình đã huấn luyện để trả lời |
| **Temperature** | Độ ngẫu nhiên khi sinh văn bản. 0 là luôn chọn token xác suất cao nhất |
| **Distillation** (chưng cất) | Dùng mô hình lớn gán nhãn để dạy mô hình nhỏ. Router của bài học từ nhãn của DeepSeek-R1 |
| **Cross-entropy** | Hàm mất mát chuẩn cho bài toán phân loại |
| **bfloat16 / fp16** | Kiểu số thực 16-bit. GPU T4 của Kaggle không hỗ trợ bfloat16, nên nhóm dùng fp16 |
| **Epoch, learning rate, batch, gradient accumulation** | Số lần duyệt hết dữ liệu; bước học; số mẫu mỗi lần cập nhật; cộng dồn gradient qua nhiều batch nhỏ để giả lập batch lớn |

---

## 1. Tóm tắt (Abstract)

Các mô hình ngôn ngữ lớn (LLM) có nhiều triển vọng cho hỏi đáp (QA) y khoa. Tuy nhiên, chúng vẫn chưa đáng tin cậy trong bối cảnh lâm sàng tiếng Trung, vì ảo giác, nền tảng dữ kiện yếu và khó xử lý các ca lâm sàng phức tạp.

Chúng tôi đề xuất **CAMEC** (Complexity-Aware Multi-Expert Collaboration, tức Phối hợp đa chuyên gia có nhận biết độ phức tạp). Đây là một khung kết hợp **thích nghi y khoa phân tầng** với **định tuyến chuyên gia theo độ phức tạp**, nhằm hỏi đáp y khoa tiếng Trung một cách đáng tin cậy.
- Chúng tôi dùng quy trình tinh chỉnh có giám sát (SFT) dựa trên LoRA gồm **ba giai đoạn**: thích nghi lĩnh vực, tuân theo chỉ dẫn và suy luận lâm sàng.
- Khi suy luận, CAMEC định tuyến mỗi truy vấn theo độ phức tạp dự đoán và chọn lọc huy động ba chuyên gia:
  - một chuyên gia **chuỗi suy luận (CoT) nội tại**;
  - một chuyên gia **tăng cường truy xuất** trên CSDL vector y khoa dày đặc;
  - một chuyên gia **đồ thị tri thức (KG)** trên cơ sở tri thức y khoa có cấu trúc.
- Một mô-đun **LLM-as-a-Judge** đánh giá và phê bình báo cáo của các chuyên gia, rồi lặp lại việc tinh chỉnh chúng thành một câu trả lời đồng thuận.

Thực nghiệm trên bốn benchmark y khoa tiếng Trung cho thấy CAMEC liên tục vượt các baseline mạnh, gồm cả LLM tổng quát lẫn LLM y khoa. CAMEC đạt 78.86% (CMExam), 84.15% (MedQA-CN), 78.51% (CMMLU-Med) và 74.40% (CMB-exam). Trên mọi benchmark, mức cải thiện tuyệt đối so với mô hình tốt nhất trước đó là HuatuoGPT-o1-7B đều nhất quán. Bộ định tuyến theo độ phức tạp giảm số lần gọi chuyên gia và chi phí suy luận, khiến CAMEC vừa hiệu quả cao vừa tiết kiệm tính toán.

> **Giải thích.** Bài có **ba đóng góp** ráp lại với nhau:
> 1. Làm cho mô hình "giỏi y" hơn (SFT 3 giai đoạn).
> 2. Không phải câu nào cũng gọi đủ chuyên gia (router).
> 3. Có người kiểm tra và tổng hợp (judge).
>
> Con số chính để nhớ: hơn HuatuoGPT-o1-7B khoảng 4–5 điểm và giảm khoảng 22.5% số lần gọi chuyên gia.

---

## 2. Giới thiệu (mục 1 của bài)

LLM đã tiến bộ vượt bậc trên nhiều tác vụ xử lý ngôn ngữ tự nhiên (Brown và cs., 2020; Touvron và cs., 2023; Achiam và cs., 2023…). Điều này thúc đẩy việc triển khai chúng trong các lĩnh vực rủi ro cao như y khoa (Thirunavukarasu và cs., 2023; Clusmann và cs., 2023).

Dù tiếng Trung là một trong những ngôn ngữ được nói nhiều nhất thế giới, LLM y khoa tiếng Trung vẫn kém trưởng thành hơn các mô hình tiếng Anh (Cai và cs., 2024; Wang và cs., 2025). Các nỗ lực gần đây đã cải thiện khả năng thích nghi lĩnh vực nhờ huấn luyện chuyên biệt về y khoa (Chen và cs., 2023; Yang và cs., 2024). Tuy vậy, LLM y khoa vẫn gặp các thách thức cơ bản về độ chính xác, khả năng giải thích và đánh giá cho ứng dụng lâm sàng (Yu và cs., 2025). Đặc biệt, phần lớn cách tiếp cận hiện có dựa vào **suy luận một mô hình duy nhất**. Chúng thiếu cơ chế kiểm chứng đa góc nhìn, thiếu nền tảng tri thức có cấu trúc và thiếu kiểm soát chất lượng thích nghi. Đây là những yếu tố then chốt để hỗ trợ quyết định lâm sàng đáng tin cậy.

Để giải quyết các thách thức này, các LLM y khoa tiếng Trung gần đây đã khai phá **ba hướng kỹ thuật bổ trợ nhau**: thích nghi lĩnh vực trên một mô hình, tăng cường truy xuất, và phối hợp đa tác tử.
- **Hướng một mô hình**: HuatuoGPT (Zhang và cs., 2023; Chen và cs., 2023, 2024) và Zhongjing (Yang và cs., 2024) tăng cường suy luận y khoa tiếng Trung bằng huấn luyện chuyên biệt quy mô lớn và tối ưu theo sở thích (preference optimization). Như minh họa ở Hình 1, mô hình đơn lẻ dễ bị ảo giác và mơ hồ chẩn đoán khi triệu chứng phức tạp hoặc chồng lấn nhau.
- **Hướng tăng cường truy xuất**: để cải thiện nền tảng dữ kiện, các phương pháp RAG (Lewis và cs., 2020; Zhao và cs., 2025) đã được đưa vào QA y khoa tiếng Trung để bổ sung tri thức y khoa bên ngoài. Dù giảm được lỗi dữ kiện, các phương pháp này thường chạy như những đường ống riêng lẻ, thiếu kiểm chứng có hệ thống và thiếu phối hợp với các quá trình suy luận bổ trợ.
- **Hướng đa tác tử**: ngoài hai hướng trên, các khung đa tác tử (Tang và cs., 2024; Zhou và cs., 2025) khám phá việc phối hợp chuyên gia cho suy luận y khoa. Tuy nhiên, các hệ này thường dùng chiến lược phối hợp **tĩnh**. Chúng không xét độ phức tạp của truy vấn và không có kiểm soát chất lượng tường minh trong bối cảnh QA y khoa tiếng Trung rủi ro cao.

**Hình 1 (chú thích).**
- (a) LLM đơn lẻ hoặc RAG đơn giản có thể đưa ra chẩn đoán sai, phi logic hoặc mơ hồ khi triệu chứng chồng lấn, vì thiếu kiểm chứng đa góc nhìn.
- (b) CAMEC minh họa một quy trình chẩn đoán đa chuyên gia. Quy trình này tích hợp truy xuất tri thức bên ngoài và suy luận bổ trợ giữa các chuyên gia, cho ra chẩn đoán đúng về y khoa, nhất quán về logic và giải thích được về lâm sàng.

Để lấp các khoảng trống trên, chúng tôi giới thiệu CAMEC, một khung điều phối thích nghi các chuyên gia theo độ phức tạp của truy vấn cho QA y khoa tiếng Trung.
- Trước hết, chúng tôi xây nền tảng vững bằng thích nghi y khoa phân tầng cho Qwen3-8B qua SFT 3 giai đoạn dựa trên LoRA (Thích nghi lĩnh vực → Tuân theo chỉ dẫn → Suy luận lâm sàng).
- Khi suy luận, một router gọn nhẹ dự đoán độ phức tạp của truy vấn và chọn lọc huy động ba chuyên gia: **E_CoT** cho suy luận nội tại, **E_RAG** cho truy xuất bằng chứng, **E_KG** cho bám vào đồ thị tri thức.
- Một mô-đun LLM-as-a-Judge đánh giá đầu ra của chuyên gia, kích hoạt việc tinh chỉnh khi chưa đạt ngưỡng chất lượng, và tổng hợp các câu trả lời có độ tin cậy cao thành quyết định cuối.

Đóng góp của chúng tôi:
1. **Phối hợp thích nghi theo độ phức tạp.** CAMEC định tuyến truy vấn y khoa theo độ phức tạp dự đoán, để chọn lọc chuyên gia và phân bổ số vòng tinh chỉnh. Cách này cải thiện hiệu quả chi phí mà vẫn giữ độ chính xác.
2. **Suy luận đa chuyên gia với đồng thuận do judge dẫn dắt.** Kiến trúc kết hợp suy luận nội tại, truy xuất ngữ nghĩa và bám đồ thị tri thức, cùng một cơ chế LLM-as-a-Judge thống nhất để đánh giá và tổng hợp lặp.
3. **Hiệu quả thực nghiệm.** Trên CMExam, MedQA-CN, CMMLU-Med và CMB-exam, CAMEC cải thiện nhất quán so với các baseline LLM y khoa tiếng Trung, kể cả HuatuoGPT-o1-7B.

> **Giải thích.** Phần giới thiệu dựng lập luận theo khuôn "ba hướng, mỗi hướng thiếu một thứ":
>
> | Hướng | Ví dụ | Thiếu gì |
> |---|---|---|
> | Một mô hình giỏi y | HuatuoGPT, Zhongjing | Không ai kiểm tra, dễ bịa |
> | RAG | MedRAG | Chạy riêng lẻ, không kiểm chứng chéo |
> | Đa tác tử | MedAgents | Luôn gọi đủ (tĩnh), không xét độ khó |
>
> CAMEC ghép cả ba hướng và thêm hai thứ: **router** (để không tĩnh) và **judge** (để có kiểm soát chất lượng).

> **Liên hệ đồ án.** Báo cáo ACL của nhóm cũng phải có đoạn "đóng góp" ở cuối Introduction (yêu cầu môn học). Có thể mô phỏng cấu trúc này: (1) đưa CAMEC sang tiếng Việt, (2) biến thể đồng thuận bằng bỏ phiếu và đo chi phí thật, (3) phân tích router với nhãn độ khó có sẵn của VM14K (nhãn này phần lớn do LLM gán, xem mục 4.2).

---

## 3. Các nghiên cứu liên quan (mục 2 của bài)

### 3.1. LLM trong y khoa

LLM y khoa cỡ lớn đã tiến bộ nhanh trong suy luận lâm sàng và các bài thi y khoa.
- Med-PaLM và Med-PaLM 2 (Singhal và cs., 2023, 2025) cải thiện điểm thi USMLE nhờ tinh chỉnh theo chỉ dẫn y khoa và căn chỉnh theo phản hồi của bác sĩ.
- Trên nền đó, AMIE (Tu và cs., 2025) tập trung vào năng lực chẩn đoán qua hội thoại.
- MedFound (Liu và cs., 2025) phát triển thêm một mô hình y khoa tổng quát với quy trình đánh giá chuẩn hóa.

Trong bối cảnh y khoa tiếng Trung:
- Chuỗi HuatuoGPT (Zhang và cs., 2023; Chen và cs., 2023, 2024) cải thiện suy luận nhờ kho ngữ liệu y khoa lớn và SFT nhiều giai đoạn.
- DISC-MedLLM (Bao và cs., 2023) tích hợp hướng dẫn từ đồ thị tri thức với căn chỉnh theo sở thích con người cho hội thoại y khoa.
- ChiMed-GPT (Tian và cs., 2024) dùng quy trình huấn luyện trọn vẹn gồm tiền huấn luyện, SFT và tối ưu theo sở thích.
- BenCao (Xie và cs., 2025) mở rộng LLM tinh chỉnh theo chỉ dẫn sang Y học cổ truyền Trung Quốc, dùng tri thức có cấu trúc và phản hồi chuyên gia.

Công trình của chúng tôi đi theo dòng này, đồng thời giới thiệu SFT tăng dần và phối hợp đa chuyên gia theo độ phức tạp.

### 3.2. RAG trong LLM y khoa

RAG cải thiện tính nhất quán dữ kiện trong suy luận y khoa bằng cách đưa tri thức y sinh bên ngoài vào (Lewis và cs., 2020; Asai và cs., 2024; Ke và cs., 2025). Các hệ RAG y khoa xử lý vấn đề ảo giác trong các tình huống bệnh hiếm và đa triệu chứng (Zhao và cs., 2025). Các cách tiếp cận lai như KARE (Jiang và cs., 2024) và DualRAG (Cheng và cs., 2025) tích hợp KG để tăng hiệu quả dùng bằng chứng và suy luận nhiều bước.

Trong CAMEC, RAG là một trong ba chuyên gia và phối hợp với chuyên gia CoT, KG dưới sự giám sát của judge. Khác với đường ống RAG tiêu chuẩn, chuyên gia RAG của chúng tôi được tinh chỉnh lặp nhờ phản hồi từ một judge thống nhất, cải thiện nền tảng dữ kiện trong bối cảnh đa chuyên gia.

### 3.3. Phối hợp đa tác tử dựa trên LLM

Phối hợp đa tác tử nổi lên như một cách cải thiện suy luận và an toàn y khoa.
- MedAgents (Tang và cs., 2024) dùng điều phối theo vai trò giữa tác tử chẩn đoán và tác tử phản biện.
- AI Hospital (Fan và cs., 2025) mô phỏng tương tác lâm sàng bằng kiến trúc đa tác tử.
- Tiered Agentic Oversight (Kim và cs., 2025) dùng giám sát phân tầng để ra quyết định an toàn hơn.
- Các phương pháp LLM-as-a-Judge (Gu và cs., 2025; Li và cs., 2025) đánh giá và tinh chỉnh đầu ra của mô hình để tăng tính nhất quán.

CAMEC khác các công trình trước ở hai điểm chính:
- Chuyên gia suy luận **song song** chứ không tương tác tuần tự.
- Dùng cơ chế tinh chỉnh **do một judge thống nhất dẫn dắt**, để sự phối hợp ổn định và kiểm soát được.

> **Nhận xét.** Phần liên quan khá ngắn và mang tính liệt kê. Điểm "khác biệt" mà bài tự nêu, **song song** thay vì **tuần tự**, chủ yếu là thiết kế kỹ thuật. Bài không có thí nghiệm nào so CAMEC với MedAgents hay các hệ đa tác tử khác trên cùng benchmark. Khi viết Related Work cho báo cáo nhóm (chỉ khoảng 0.3 trang), nên chọn ba trụ: LLM y khoa, RAG y khoa, đa tác tử/LLM-as-a-Judge. Cộng thêm một dòng về benchmark tiếng Việt (VM14K, ViMedAQA).

---

## 4. Phương pháp (mục 3 của bài)

Chúng tôi đề xuất CAMEC, một khung QA y khoa tiếng Trung kết hợp bốn thành phần: SFT phân tầng, định tuyến chuyên gia theo độ phức tạp, suy luận đa chuyên gia song song, và đánh giá lặp do judge dẫn dắt. Hình 2 minh họa toàn bộ khung. Với truy vấn q, CAMEC tiến hành như sau:

1. **SFT phân tầng (huấn luyện):** từ Qwen3-8B, thực hiện SFT dựa trên LoRA ba giai đoạn (Thích nghi lĩnh vực → Tuân theo chỉ dẫn → Suy luận lâm sàng).
2. **Định tuyến và sinh song song (suy luận):** một router gọn nhẹ dự đoán độ phức tạp của truy vấn và kích hoạt một tập con chuyên gia (CoT/RAG/KG). Các chuyên gia sinh báo cáo có cấu trúc song song.
3. **Đánh giá do judge dẫn dắt:**
   - Judge chấm mỗi báo cáo theo ba tiêu chí: đúng, đủ, an toàn.
   - Nếu không báo cáo nào đạt ngưỡng chấp nhận, chuyên gia sửa theo phản hồi của judge, tối đa ba vòng.
   - Sau đó judge tổng hợp một đồng thuận có trọng số làm kết quả cuối.

**Hình 2 (chú thích).** Tổng quan khung CAMEC. Router dự đoán độ phức tạp của truy vấn để chọn lọc chuyên gia (CoT/RAG/KG). Khi cần, hệ thống truy xuất tài liệu hoặc dữ kiện KG liên quan, dựng prompt riêng cho từng chuyên gia và sinh báo cáo song song. Cuối cùng LLM-as-a-Judge tinh chỉnh lặp các báo cáo thành câu trả lời đồng thuận.

### 4.1. SFT phân tầng (mục 3.1)

**Dữ liệu huấn luyện.** Chúng tôi tinh chỉnh Qwen3-8B trên một số bộ dữ liệu y khoa tiếng Trung chất lượng cao: Huatuo26M-Lite (Wang và cs., 2025), HuatuoGPT2-SFT-GPT4-140K (Chen và cs., 2023) và medical-o1-reasoning-SFT (Chen và cs., 2024). Dù được xây cho tác vụ y khoa, các bộ này vẫn có thể lẫn một ít nội dung nhiễu hoặc không liên quan đến y khoa. Vì vậy chúng tôi lọc nhẹ bằng một LLM để loại các mẫu không liên quan đến y khoa.

**SFT ba giai đoạn.**
1. **Thích nghi lĩnh vực** dùng hội thoại bác sĩ–bệnh nhân thực tế từ Huatuo26M-Lite, để mô hình quen với thuật ngữ y khoa và kiểu giao tiếp lâm sàng.
2. **Tuân theo chỉ dẫn** dùng các cuộc tư vấn nhiều lượt đa dạng từ HuatuoGPT2-SFT-GPT4-140K, để cải thiện việc làm theo chỉ dẫn và sự mạch lạc trong hội thoại.
3. **Suy luận lâm sàng** dùng các phân tích ca bệnh phức tạp có giám sát chuỗi suy luận (CoT) từ medical-o1-reasoning-SFT, để tăng cường suy luận chẩn đoán.

Ở mỗi giai đoạn, một phần dữ liệu chất lượng cao của các giai đoạn trước được trộn với dữ liệu hiện tại để **giảm quên thảm khốc**. Chúng tôi dùng chiến lược replay đơn giản: mẫu của giai đoạn trước được xen kẽ với dữ liệu hiện tại khi huấn luyện, không thêm trọng số hay lịch trình gì đặc biệt. Chúng tôi dùng LoRA (Hu và cs., 2022) và giữ nguyên mô hình gốc, nhờ đó giảm số tham số cần huấn luyện và tăng tốc huấn luyện.

> **Giải thích.** Ba giai đoạn giống lộ trình đào tạo một sinh viên y:
>
> | Giai đoạn | Ví von | Dữ liệu | Số mẫu (Bảng 15) | Độ dài TB |
> |---|---|---|---|---|
> | 1. Thích nghi lĩnh vực | Học "nói chuyện như bác sĩ" | Hỏi đáp bác sĩ–bệnh nhân | 177.703 | ~297 token |
> | 2. Theo chỉ dẫn | Học "trả lời đúng điều được hỏi" | Tư vấn nhiều lượt (câu trả lời do GPT-4 viết) | 142.248 | ~673 token |
> | 3. Suy luận lâm sàng | Học "suy luận từng bước" | Ca bệnh có lời giải CoT | 20.171 | ~1.050 token |
>
> **Replay**: khi học giai đoạn 2, trộn lại một ít mẫu của giai đoạn 1 để mô hình không quên. Bài không nói tỉ lệ trộn bao nhiêu.
>
> **LoRA**: thay vì sửa 8 tỉ tham số, chỉ học thêm vài chục triệu tham số trong các ma trận "hạng thấp". Mô hình gốc giữ nguyên, nên chạy được trên một GPU 24GB.

> **Nhận xét.**
> - Bài **không** có thí nghiệm tách riêng từng giai đoạn SFT. Ablation (Bảng 3) chỉ có "có SFT" và "không SFT". Vậy ta **không biết** giai đoạn 3 đóng góp bao nhiêu so với giai đoạn 1–2.
> - Tỉ lệ replay và cách lọc bằng LLM (dùng LLM nào, tiêu chí gì) không được nêu.
> - Bảng 17 cho LR 1.5e-5 / 1e-5 / 5e-6. Với LoRA, các giá trị này **khá thấp** (LoRA thường dùng 1e-4 đến 2e-4). Có thể đó là lý do SFT chỉ thêm 1.61 điểm.

> **Liên hệ đồ án.** Đây là lý do plan của nhóm để sẵn LR dự phòng (1e-4 / 5e-5 / 2e-5), và lưu adapter sau **mỗi** giai đoạn để đo được cái mà bài báo bỏ ngỏ: từng giai đoạn giúp bao nhiêu. Đó là một điểm phân tích riêng có giá trị.

### 4.2. Định tuyến chuyên gia theo độ phức tạp (mục 3.2)

Câu hỏi y khoa có độ khó chẩn đoán khác nhau. Gọi tất cả chuyên gia cùng nhiều vòng tinh chỉnh của judge cho mọi câu thì kém hiệu quả về tính toán, nhất là với các ca đơn giản. Chúng tôi giới thiệu một router gọn nhẹ theo độ phức tạp để dự đoán độ khó của truy vấn và kích hoạt chuyên gia một cách thích nghi.

**Điểm độ phức tạp y khoa (MCS).** Với mỗi truy vấn q, MCS là tổ hợp có trọng số của bốn chiều có cơ sở lâm sàng:

$$\mathrm{MCS}(q) = \sum_{i=1}^{4} w_i \cdot f_i(q) \tag{1}$$

trong đó:
- f₁ = độ mơ hồ của triệu chứng (symptom ambiguity);
- f₂ = độ hiếm của bệnh (disease rarity);
- f₃ = nguy cơ bệnh kèm/biến chứng (comorbidity risk);
- f₄ = độ bất định chẩn đoán (diagnostic uncertainty).

Mỗi fᵢ(q) ∈ [0, 3], với wᵢ = {0.3; 0.25; 0.25; 0.2}. MCS được chia thành LOW (< 1), MEDIUM ([1, 2)) và HIGH (≥ 2). Mẫu prompt và thang chấm có ở Phụ lục B.1.

**Huấn luyện router.** Chúng tôi lấy 8.000 câu hỏi từ tập train của CMExam (Liu và cs., 2023) và MedQA-CN (Jin và cs., 2021), mỗi bộ 4.000 câu, để làm tập huấn luyện cho router. Với mỗi câu, DeepSeek-R1 (Guo và cs., 2025) chấm bốn điểm thành phần, từ đó suy ra nhãn độ phức tạp cuối. Từ các mẫu đã gán nhãn này (Phụ lục C.3), chúng tôi tinh chỉnh mô hình gọn nhẹ Qwen3-0.6B (Yang và cs., 2025) thành bộ phân loại 3 lớp (LOW / MEDIUM / HIGH). Router đã huấn luyện cho phép chọn chuyên gia thích nghi khi suy luận, giảm chi phí tính toán mà vẫn giữ độ chính xác chẩn đoán.

**Chọn chuyên gia thích nghi.** Khi suy luận, router dự đoán mức độ phức tạp của câu q và áp dụng chính sách:
- **LOW:** chỉ E_CoT.
- **MEDIUM:** E_CoT + E_RAG.
- **HIGH:** E_CoT + E_RAG + E_KG.

Chiến lược định tuyến thích nghi này giảm số lần gọi chuyên gia trung bình mà vẫn giữ độ chính xác QA cao, như chứng minh thực nghiệm ở §5.4.

> **Giải thích, có ví dụ số (từ Phụ lục C.3).**
>
> | Ví dụ | f₁ mơ hồ | f₂ hiếm | f₃ biến chứng | f₄ bất định | MCS | Mức |
> |---|---|---|---|---|---|---|
> | 1. Bệnh nhân tim có triệu chứng tâm thần | 2 | 1 | 3 | 3 | 0.6 + 0.25 + 0.75 + 0.6 = **2.2** | HIGH |
> | 2. Loãng xương kèm nhiều bệnh mạn tính | 2 | 0 | 3 | 1 | 0.6 + 0 + 0.75 + 0.2 = **1.55** | MEDIUM |
> | 3. "Chất nào không cung cấp năng lượng?" | 2 | 0 | 0 | 0 | **0.6** | LOW |
>
> Quy trình có **hai bước**:
> 1. Mô hình lớn (DeepSeek-R1) đóng vai "giáo viên" chấm 8.000 câu.
> 2. Mô hình nhỏ (Qwen3-0.6B) học bắt chước để khi chạy thật thì nhanh và rẻ. Đây chính là **distillation**.
>
> Lưu ý: router **học trực tiếp nhãn LOW/MEDIUM/HIGH**, không học bốn điểm thành phần.

> **Nhận xét.**
> - Trọng số {0.3; 0.25; 0.25; 0.2} và ngưỡng 1, 2 là **chọn tay**, bài không giải thích hay thử giá trị khác.
> - Bài **không báo cáo độ chính xác của router**: Qwen3-0.6B bắt chước DeepSeek-R1 tốt đến đâu? Cũng không kiểm tra nhãn của DeepSeek-R1 có đáng tin không.
> - Với câu trắc nghiệm kiến thức thuần (ví dụ 3), các chiều "triệu chứng" và "bệnh hiếm" không thật sự áp dụng được. Thang MCS được thiết kế cho ca lâm sàng.

> **Liên hệ đồ án.** VM14K có sẵn **4 mức độ khó**. *(Đính chính 22/12: bản trước viết "do người ra đề gán, là nhãn độc lập" — sai. Bài báo VM14K cho biết nhãn thiếu được bổ sung bằng **GPT-4o / Gemini Flash**, sinh viên y chỉ kiểm tra một phần.)* Nhóm vẫn đo được mức tương quan giữa MCS/router và nhãn này, nhưng đó là **hai nhãn do LLM gán so với nhau**, không phải so với độ khó thật. Thước đo gần "độ khó thật" hơn là accuracy của chính Qwen3-4B trên từng mức LOW/MEDIUM/HIGH.

### 4.3. Suy luận đa chuyên gia song song (mục 3.3)

Để tăng độ tin cậy và tính chuyên môn của suy luận y khoa, chúng tôi thiết kế khung đa chuyên gia song song gồm ba mô-đun: chuyên gia suy luận nội tại E_CoT, chuyên gia tăng cường truy xuất E_RAG, và chuyên gia đồ thị tri thức E_KG. Kiến trúc này kết hợp suy luận nội tại, truy xuất bằng chứng bên ngoài và ràng buộc tri thức có cấu trúc, nhằm sinh câu trả lời hợp lý về lâm sàng và giải thích được.

#### 4.3.1. Chuyên gia chuỗi suy luận E_CoT

Chẩn đoán lâm sàng không chỉ dựa vào việc truy xuất dữ kiện mà còn dựa vào suy luận về triệu chứng, dấu hiệu, diễn tiến bệnh và yếu tố nguy cơ. Với truy vấn q, chuyên gia suy luận nội tại thực hiện chuỗi suy luận hoàn toàn dựa trên tri thức bên trong mô hình:

$$R_{CoT} = E_{CoT}(q,\ p_{CoT}) \tag{2}$$

trong đó p_CoT là một prompt có cấu trúc, hướng mô hình đưa ra chẩn đoán phân biệt, bằng chứng chính và gợi ý xử trí. Chuyên gia này tăng tính vững và khả năng giải thích khi thiếu bằng chứng bên ngoài.

#### 4.3.2. Chuyên gia RAG E_RAG

Để cải thiện nền tảng dữ kiện, chúng tôi xây mô-đun truy xuất dày đặc trên một kho vector M, dựng từ các cặp hỏi–đáp của Huatuo_encyclopedia_qa (Wang và cs., 2025). Mỗi cặp QA được nối lại thành một mục tài liệu, và Milvus (Wang và cs., 2021) được dùng làm CSDL vector để tìm kiếm tương đồng hiệu quả.

Với truy vấn q, trước hết mã hóa nó bằng Qwen3-Embedding-0.6B (Zhang và cs., 2025):

$$h_q = f_{emb}(q) \in \mathbb{R}^d \tag{3}$$

Sau đó tìm láng giềng gần đúng (ANN) dựa trên IVF trong M để lấy top-k tài liệu:

$$D_q = \mathrm{TopK\ Search}(h_q;\ M,\ \mathrm{IVF}) \tag{4}$$

Với D_q, chuyên gia RAG được nhắc bằng p_RAG để đọc, tích hợp và suy luận trên bằng chứng truy xuất được, và trích dẫn rõ các đoạn trong đầu ra:

$$R_{RAG} = E_{RAG}(q,\ D_q,\ p_{RAG}) \tag{5}$$

Mô-đun này nhấn mạnh khả năng kiểm chứng, tính nhất quán dữ kiện và chuỗi bằng chứng truy vết được.

#### 4.3.3. Chuyên gia đồ thị tri thức E_KG

Tri thức lâm sàng có cấu trúc mạnh (ví dụ: bệnh → triệu chứng, xét nghiệm → điều trị, các liên kết chống chỉ định). Để tránh mâu thuẫn do suy luận hoàn toàn phi cấu trúc, chúng tôi đưa vào một chuyên gia KG hoạt động trên KG y khoa G = (V, R). Với truy vấn q, thực hiện liên kết thực thể:

$$f_{ent}(q) \rightarrow A \subseteq V \tag{6}$$

Sau đó mở rộng một đồ thị con cục bộ quanh các nút neo với bán kính r:

$$G_q = \mathrm{Expand}(G,\ A,\ r) \tag{7}$$

Chuyên gia thực hiện suy luận theo đường đi có cấu trúc và sinh báo cáo gồm đường nhân quả, kiểm tra tính tuân thủ, cảnh báo xung đột và chuỗi bằng chứng tường minh:

$$R_{KG} = E_{KG}(q,\ G_q,\ p_{KG}) \tag{8}$$

Mô-đun này cải thiện khả năng giải thích, khả năng kiểm toán và độ an toàn.

**Tính vững trước tri thức không đầy đủ hoặc lỗi thời.** Các chuyên gia trên dựa vào cả tri thức bên trong lẫn bên ngoài. Trong lâm sàng thực tế, các nguồn tri thức bên ngoài như CSDL truy xuất và KG có thể không đầy đủ hoặc lỗi thời. Để tăng tính vững, CAMEC kết hợp các cơ chế bổ trợ giữa các chuyên gia:
- **Thứ nhất**, chuyên gia suy luận nội tại E_CoT là phương án dự phòng khi bằng chứng bên ngoài thiếu hoặc không đáng tin, giúp hệ thống đưa ra giả thuyết hợp lý về lâm sàng dựa trên tri thức y khoa đã học.
- **Thứ hai**, mô-đun judge kiểm chứng chéo bằng cách so sánh đầu ra của E_CoT, E_RAG và E_KG. Khi tri thức bên ngoài không đủ hoặc không nhất quán dẫn đến đầu ra sai hoặc mâu thuẫn, judge chấm điểm thấp hơn và kích hoạt tinh chỉnh lặp.
- **Cuối cùng**, cơ chế tổng hợp đồng thuận ưu tiên các nhận định có độ tin cậy cao được nhiều chuyên gia ủng hộ, giảm ảnh hưởng của tri thức bên ngoài nhiễu hoặc lỗi thời.

> **Giải thích.** Ba chuyên gia **cùng một mô hình** (Qwen3-8B đã SFT). Chúng chỉ khác nhau ở **prompt** và **thông tin được đưa vào**:
>
> | Chuyên gia | Đầu vào | Prompt yêu cầu | Mạnh khi |
> |---|---|---|---|
> | CoT | Chỉ câu hỏi | Phân tích từng bước, không thêm dữ kiện ngoài | Câu suy luận, không cần tra cứu |
> | RAG | Câu hỏi + 3 tài liệu gần nhất | Đánh giá tài liệu, trích dẫn, kết luận | Câu cần dữ kiện cụ thể |
> | KG | Câu hỏi + đồ thị con quanh các thực thể | Tìm đường quan hệ (bệnh–triệu chứng…), kết luận | Câu về quan hệ cấu trúc: thuốc trị bệnh gì, bệnh có triệu chứng gì |
>
> **Quy trình RAG cụ thể:**
> 1. Nhúng câu hỏi thành vector 1.024 chiều.
> 2. Tìm 3 cặp QA trong kho 364k có vector gần nhất (tích vô hướng).
> 3. Chèn 3 cặp đó vào prompt.
>
> **Quy trình KG cụ thể:**
> 1. Tìm trong câu hỏi các từ như "đau ngực" hay "tăng huyết áp" ứng với nút nào trong đồ thị.
> 2. Lấy các nút kề trong bán kính r.
> 3. Chuyển thành văn bản và chèn vào prompt.

> **Nhận xét.**
> - Bài **không nói bán kính r** cụ thể, và không nói liên kết thực thể làm bằng cách nào (khớp chuỗi? mô hình NER?). Phụ lục D chỉ nói có 16 mẫu Cypher theo ý định câu hỏi.
> - Các prompt chuyên gia (Phụ lục B.2) yêu cầu **"chẩn đoán"**, trong khi benchmark là **trắc nghiệm A–E** có cả câu không phải chẩn đoán (ví dụ dinh dưỡng). Bài không giải thích cách lấy ra **chữ cái đáp án** để tính accuracy. Đây là một chỗ thiếu quan trọng về khả năng tái lập.
> - Các "cơ chế vững" chỉ được mô tả bằng lời, không có thí nghiệm nào làm hỏng hoặc bỏ bớt KG để kiểm chứng.

> **Liên hệ đồ án.** Nhóm bắt buộc **mọi đầu ra kết thúc bằng "Đáp án: X"** và có hàm `extract_answer` đếm tỉ lệ trích thất bại. Đây là "thay đổi so với bài tham khảo" phải ghi vào báo cáo.

### 4.4. Đánh giá lặp do judge dẫn dắt (mục 3.4)

Báo cáo của E_CoT, E_RAG và E_KG có thể khác nhau hoặc mâu thuẫn. Để có câu trả lời nhất quán và đáng tin, chúng tôi dùng một mô-đun judge thống nhất để đánh giá mọi báo cáo ứng viên, dẫn dắt việc tinh chỉnh lặp và tổng hợp cuối.

**Cách chấm điểm.** Lấy cảm hứng từ LLM-as-a-Judge (Gu và cs., 2025), judge được hiện thực bằng **chính mô hình 8B đã tinh chỉnh dùng cho các chuyên gia**, với prompt hướng đánh giá chấm báo cáo theo ba chiều: độ đúng y khoa, độ đầy đủ và độ an toàn (Phụ lục B.3). Với mỗi báo cáo chuyên gia R_e^(t) ở vòng t, judge xuất ra các điểm theo chiều (s_corr, s_comp, s_safe) kèm phản hồi có mục tiêu δ_e^(t). Các điểm thành phần được gộp thành một điểm vô hướng:

$$S_e^{(t)} = \alpha\, s_{e,corr}^{(t)} + \beta\, s_{e,comp}^{(t)} + \gamma\, s_{e,safe}^{(t)} \tag{9}$$

với α = 0.6, β = 0.2, γ = 0.2 để ưu tiên độ đúng y khoa; mỗi chiều chấm trên thang 0–10. Điểm gộp này dùng cho việc dừng theo ngưỡng và xếp hạng chuyên gia.

**Phân xử lặp.** Gọi E_q ⊆ {E_CoT, E_RAG, E_KG} là tập chuyên gia được kích hoạt cho câu q. Ở vòng t, các chuyên gia sinh báo cáo:

$$C_t = \{R_e^{(t)} : e \in E_q\} \tag{10}$$

Judge đánh giá mọi ứng viên và trả về:

$$S_e^{(t)},\ \delta_e^{(t)} = J(C_t,\ p_{score}) \tag{11}$$

Chúng tôi đặt ngưỡng chấp nhận τ = 8 và tối đa T_max = 3 vòng. Nếu max S_e^(t) < τ, các chuyên gia sửa báo cáo theo phản hồi của judge:

$$R_e^{(t+1)} = \mathrm{Revise}(R_e^{(t)},\ \delta_e^{(t)}) \tag{12}$$

trong đó phản hồi có xét theo từng chiều (ví dụ sửa chỗ không nhất quán, bổ sung độ phủ, giảm các khẳng định không an toàn). Khi có báo cáo vượt τ, vòng lặp dừng.

**Tổng hợp đồng thuận.** Cho tập ứng viên cuối C_T = {R_e^(T) : e ∈ E_q} và các điểm gộp S_e^(T), judge tổng hợp một báo cáo đồng thuận bằng chiến lược hợp nhất có trọng số, có xử lý xung đột. Trọng số hợp nhất là:

$$w_e = \frac{\exp(S_e^{(T)})}{\sum_{e' \in E_q} \exp(S_{e'}^{(T)})} \tag{13}$$

Mỗi báo cáo chuyên gia có thể xem như một tập các nhận định y khoa nguyên tử (ví dụ chẩn đoán, bằng chứng, khuyến nghị). Với nhận định a bất kỳ, mức ủng hộ gộp của nó là:

$$\mathrm{score}(a) = \sum_{e \in E_q:\ a \in A_e} w_e \tag{14}$$

Thủ tục hợp nhất giữ lại các nhận định được ủng hộ cao và giải quyết xung đột bằng cách ưu tiên khẳng định của chuyên gia có điểm cao hơn. **Trong thực tế, judge thực hiện việc này qua prompt có cấu trúc**: nó so sánh các báo cáo cùng điểm của chúng, ưu tiên nội dung tin cậy cao và giải quyết mâu thuẫn. Báo cáo cuối R_f trung thành với đầu ra của chuyên gia và không đưa vào dữ kiện y khoa không có căn cứ.

> **Giải thích, có ví dụ số thật từ Phụ lục A.2.**
>
> **Điểm gộp (công thức 9).** Ca bệnh ở Bảng 6, vòng 1:
>
> | Chuyên gia | Đúng | Đủ | An toàn | S = 0.6·đúng + 0.2·đủ + 0.2·an toàn |
> |---|---|---|---|---|
> | CoT | 7 | 6 | 7 | 4.2 + 1.2 + 1.4 = **6.8** |
> | RAG | 8 | 6 | 8 | 4.8 + 1.2 + 1.6 = **7.6** |
> | KG | 6 | 7 | 7 | 3.6 + 1.4 + 1.4 = **6.4** |
>
> Không ai đạt 8, nên judge gửi góp ý và cả ba viết lại. Vòng 2: CoT 9.0, RAG 8.6, KG 7.8. Đã có người ≥ 8, nên dừng và tổng hợp.
>
> **Trọng số softmax (công thức 13).** Vì dùng `exp`, **chênh 1 điểm làm trọng số chênh khoảng e ≈ 2.7 lần**. Ví dụ ca Bảng 7 (CoT 9.0, KG 8.4, RAG 4.6):
> - w_CoT ≈ 0.640, w_KG ≈ 0.351, w_RAG ≈ 0.008.
> - Chuyên gia điểm thấp gần như không có tiếng nói.
>
> **Ủng hộ một nhận định (công thức 14).** Cộng trọng số của mọi chuyên gia có nêu nhận định đó. Với câu trắc nghiệm, "nhận định" tự nhiên nhất là **đáp án được chọn**. Nếu CoT chọn A, còn RAG và KG chọn B:
> - score(A) = w_CoT;
> - score(B) = w_RAG + w_KG.

> **Nhận xét.** Đây là phần có nhiều điểm đáng soi nhất:
> 1. **Công thức và thực hành không khớp.** Công thức 13–14 mô tả một phép tính rõ ràng. Nhưng câu "trong thực tế, judge thực hiện qua prompt" cho thấy **không ai tính các công thức đó bằng code**, mà LLM tự "cân nhắc" khi đọc điểm. Ở Bảng 6, judge còn **loại hẳn** KG (7.8 < 8) khỏi tổng hợp, trong khi công thức 13 cộng mọi chuyên gia.
> 2. **Judge là chính mô hình đã sinh báo cáo** → nguy cơ "tự chấm bài mình" (self-preference bias). Bài không kiểm tra điểm judge có tương quan với đúng/sai không.
> 3. **Khi vòng lặp dừng sớm**, mọi chuyên gia đều phải viết lại nếu không ai đạt 8, kể cả người đã gần đạt. Chi phí có thể lên tới 3 chuyên gia × 4 lần chấm (vòng 0 đến 3) cộng 3 lần viết lại.
> 4. Thuật toán 1 (Phụ lục A.1) lặp `while t ≤ T_max`, nghĩa là **tối đa 3 lần sửa** (vòng 0 và 3 vòng sửa).

> **Liên hệ đồ án.** Hai điểm 1 và 2 là gốc của **đề xuất riêng** trong plan:
> - (a) **Tính đúng công thức 14 bằng code** trên đáp án A–E: bỏ phiếu có trọng số, tất định, không tốn lượt gọi LLM. Sau đó so với cách tổng hợp bằng prompt.
> - (b) **Đo AUROC** giữa điểm judge và đúng/sai, để trả lời câu hỏi "judge có đáng tin không".

---

## 5. Thực nghiệm (mục 4 của bài)

### 5.1. Dữ liệu và benchmark (mục 4.1)

**Dữ liệu huấn luyện.** Chúng tôi tinh chỉnh Qwen3-8B trên ba bộ dữ liệu y khoa tiếng Trung theo quy trình SFT ba giai đoạn ở §3.1. Thống kê và tiền xử lý dữ liệu có ở Phụ lục C.1.

**Benchmark đánh giá.** Chúng tôi đánh giá trên bốn benchmark y khoa tiếng Trung có uy tín: CMExam (Liu và cs., 2023), CMB-exam (Wang và cs., 2024), MedQA-CN (Jin và cs., 2021) và CMMLU-Med (Li và cs., 2024). Chúng bao quát ghi nhớ dữ kiện, suy luận chẩn đoán và tri thức y khoa đa lĩnh vực. Theo các công trình trước, chúng tôi báo cáo accuracy (%) trên tập test chính thức.

**Baseline.**
- Với CMExam, MedQA-CN và CMMLU-Med, chúng tôi so với:
  - LLM tổng quát: Yi-1.5-9B, GLM-4-9B, Qwen2.5-7B;
  - mô hình y khoa: HuatuoGPT-II-7B, HuatuoGPT-o1-7B.

  Số liệu baseline lấy từ Chen và cs. (2024).
- Với CMB-exam, số liệu baseline lấy từ Wang và cs. (2024), trừ Qwen3-8B do chúng tôi tự đánh giá theo cùng thiết lập benchmark.

Mọi mô hình được đánh giá trong cùng thiết lập benchmark để bảo đảm so sánh công bằng.

> **Giải thích.** Cả bốn benchmark đều là **đề trắc nghiệm**:
>
> | Benchmark | Nguồn | Ghi chú |
> |---|---|---|
> | CMExam | Đề thi hành nghề y Trung Quốc | NeurIPS 2023 |
> | MedQA-CN | Phần tiếng Trung của MedQA (đề MCMLE) | Tập test 3.426 câu (khớp Bảng 4) |
> | CMMLU-Med | Phần y khoa của CMMLU, benchmark kiến thức đa ngành | |
> | CMB-exam | Đề thi nhiều ngạch: bác sĩ, điều dưỡng, dược sĩ, kỹ thuật viên… | |
>
> Độ đo duy nhất là **accuracy**.

> **Nhận xét.**
> - Câu "mọi mô hình được đánh giá trong cùng thiết lập" **mâu thuẫn** với việc số baseline được **chép từ bài khác**. Họ không chạy lại baseline, nên prompt, cách trích đáp án và phiên bản tập test có thể khác.
> - So sánh không cân về chi phí: CAMEC gọi mô hình 8B **nhiều lần** cho mỗi câu (chuyên gia, judge, nhiều vòng), còn baseline chỉ gọi **một lần**.
> - Bảng 1 thiếu dòng **Qwen3-8B gốc**, đúng mô hình nền của CAMEC. Ở CMExam phải xem Bảng 3 (72.30) mới biết.

### 5.2. Chi tiết cài đặt (mục 4.2)

- **Tinh chỉnh mô hình.** Áp dụng lịch SFT ba giai đoạn dựa trên LoRA ở §3.1, LoRA rank 16, độ dài chuỗi tối đa 2.048. Toàn bộ siêu tham số ở Phụ lục C.2.
- **Router độ phức tạp.** Tinh chỉnh Qwen3-0.6B thành bộ phân loại 3 lớp với 8.000 truy vấn gán nhãn tự động (Phụ lục C.3). Router kích hoạt chuyên gia theo độ phức tạp dự đoán: LOW → E_CoT; MEDIUM → E_CoT + E_RAG; HIGH → E_CoT + E_RAG + E_KG.
- **Nguồn tri thức ngoài.**
  - RAG: dựng chỉ mục vector dày đặc trên huatuo_encyclopedia_qa bằng Qwen3-Embedding-0.6B và Milvus, lấy k = 3 tài liệu mỗi truy vấn.
  - KG: dựng đồ thị Neo4j (Robinson và cs., 2015) với khoảng 40k thực thể và 290k quan hệ, bao gồm bệnh, triệu chứng, thuốc, xét nghiệm và điều trị.

  Chi tiết xây dựng và truy xuất ở Phụ lục D.
- **Cấu hình judge.** Ngưỡng τ = 8, tối đa T_max = 3 vòng, nhiệt độ giải mã 0.3, độ dài ngữ cảnh 4.096 token. Judge chấm lặp các báo cáo trên thang [0, 10] và đưa phê bình để tinh chỉnh, cho đến khi có câu trả lời chấp nhận được.
- **Hạ tầng.** Thực nghiệm chạy trên **một GPU NVIDIA RTX 4090 (24GB)**, PyTorch 2.7.0 và Transformers 4.52.4.

> **Liên hệ đồ án.** RTX 4090 24GB, bf16 và mô hình 8B, so với Kaggle T4 16GB không có bf16. Đây là lý do nhóm hạ xuống Qwen3-4B và dùng QLoRA fp16.

---

## 6. Kết quả và phân tích (mục 5 của bài)

### 6.1. Kết quả chính (mục 5.1)

**Bảng 1.** Kết quả trên các benchmark y khoa tiếng Trung. CMMLU-Med nghĩa là chỉ đánh giá phần y khoa. MedQA-CN là tập test tiếng Trung của MedQA (MedQA-MCMLE).

| Mô hình | CMExam | MedQA-CN | CMMLU-Med |
|---|---|---|---|
| Yi-1.5-9B | 68.1 | 75.8 | 64.2 |
| GLM-4-9B | 70.5 | 75.2 | 67.6 |
| Qwen2.5-7B | 70.4 | 71.4 | 70.5 |
| HuatuoGPT-II-7B | 67.4 | 73.7 | 58.4 |
| HuatuoGPT-o1-7B | 74.1 | 79.8 | 74.5 |
| **CAMEC (của chúng tôi)** | **78.86** | **84.15** | **78.51** |

Bảng 1 báo cáo hiệu năng trên ba benchmark y khoa tiếng Trung. Mô hình của chúng tôi đạt 78.86%, 84.15% và 78.51% accuracy trên CMExam, MedQA-CN và CMMLU-Med, khẳng định hiệu năng mạnh trong nhóm LLM y khoa tiếng Trung.

CAMEC liên tục vượt các baseline LLM tổng quát và y khoa mạnh trên cả ba benchmark. Đặc biệt, nó vượt Qwen2.5-7B lần lượt 8.46, 12.75 và 8.01 điểm trên CMExam, MedQA-CN và CMMLU-Med, cho thấy tầm quan trọng của thích nghi lĩnh vực đối với QA y khoa.

Quan trọng hơn, CAMEC vượt mô hình tốt nhất trước đó HuatuoGPT-o1-7B lần lượt 4.76, 4.35 và 4.01 điểm. Các cải thiện nhất quán trên những benchmark đa dạng cho thấy khả năng tổng quát hóa mạnh, chứ không phải thích nghi riêng cho một bộ dữ liệu. Chúng cũng xác nhận hiệu quả của việc kết hợp suy luận nội tại (E_CoT), bằng chứng truy xuất (E_RAG) và ràng buộc đồ thị tri thức (E_KG) với đồng thuận do judge dẫn dắt.

> **Nhận xét.** Câu "vượt Qwen2.5-7B… cho thấy tầm quan trọng của thích nghi lĩnh vực" là **suy diễn quá đà**. CAMEC dùng **Qwen3**-8B, một thế hệ mới hơn và lớn hơn, nên một phần chênh lệch đến từ mô hình nền chứ không phải từ phương pháp. Ablation (Bảng 3) cho thấy SFT chỉ đóng góp khoảng 1.6 điểm.

### 6.2. Phân tích theo nhóm đề (mục 5.2)

**Bảng 2.** Accuracy của các mô hình tổng quát và y khoa trên từng nhóm của CMB-exam. Dưới đây trích các dòng chính; bảng gốc có thêm Baichuan2-7B, Qwen-7B, DeepSeek-67B, BianQue-2, BenTsao, SunSimiao, IvyGPT, DISC-MedLLM, HuatuoGPT-II-7B.

| Mô hình | Bác sĩ | Điều dưỡng | Dược sĩ | Kỹ thuật viên | Các môn chuyên ngành | Thi sau đại học | TB |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 61.70 | 68.88 | 63.34 | 59.92 | 55.69 | 39.62 | 58.99 |
| GPT-4 | 59.90 | 69.31 | 52.19 | 61.50 | 59.69 | 54.19 | 59.46 |
| Yi-34B-Chat | 71.10 | 77.56 | 73.16 | **73.67** | 66.56 | 52.94 | 69.17 |
| HuatuoGPT-II-13B | 67.85 | 66.12 | 66.19 | 64.06 | 65.40 | 59.62 | 64.87 |
| **CAMEC (8B)** | **73.75** | **80.56** | **73.91** | 71.65 | **71.75** | **69.43** | **74.40** |

Bảng 2 cho thấy hiệu năng trên sáu nhóm đề của CMB-exam. Mô hình của chúng tôi đạt accuracy trung bình 74.40%. Con số này vượt mô hình tổng quát mạnh nhất Yi-34B-Chat (69.17%) 5.23 điểm, và vượt mô hình y khoa mạnh nhất HuatuoGPT-II-13B (64.87%) 9.53 điểm, cho thấy khả năng tổng quát hóa vững trên nhiều phân ngành y khoa.

Hiệu năng đặc biệt mạnh ở các nhóm thiên về lâm sàng: 73.75% ở đề Bác sĩ và 80.56% ở đề Điều dưỡng, đồng thời cân bằng ở dược học và quy trình chẩn đoán (71–74%). Yi-34B-Chat nhỉnh hơn ở nhóm Kỹ thuật viên. Nhóm này chủ yếu nhấn mạnh tri thức quy trình và quy ước thao tác, nơi các mô hình tổng quát lớn được lợi từ quy mô và khả năng nhớ bề mặt. Ngược lại, mô hình của chúng tôi có lợi thế rõ ở các nhóm phức tạp về lâm sàng. Ngay cả ở đề Thi tuyển sau đại học khó, đòi hỏi suy luận liên ngành, mô hình vẫn đạt 69.43%, vượt HuatuoGPT-II-13B 9.81 điểm và Yi-34B-Chat 16.49 điểm. Nhìn chung, kết quả cho thấy năng lực suy luận lâm sàng phức tạp mạnh hơn, vượt ra ngoài việc nhớ dữ kiện hay quy trình đơn thuần.

> **Nhận xét.** Mức tăng lớn nhất là ở "Thi sau đại học": Qwen3-8B gốc 39.62 → CAMEC 69.43, tăng khoảng 30 điểm. Mức tăng này lớn bất thường so với các nhóm khác (tăng khoảng 10–12 điểm). Bài không giải thích. Có thể do cách trích đáp án của Qwen3-8B gốc kém ở dạng đề đó (ví dụ đề nhiều đáp án), chứ không hẳn do suy luận tốt hơn. Đây là ví dụ cho thấy **tỉ lệ trích đáp án thất bại** cần được báo cáo.

### 6.3. Ablation (mục 5.3)

**Bảng 3.** Kết quả ablation trên CMExam.

| # | Fine-tune (SFT) | Chuyên gia CoT | Chuyên gia RAG | Chuyên gia KG | Accuracy (%) |
|---|---|---|---|---|---|
| 1 | – | – | – | – | 72.30 |
| 2 | ✓ | – | – | – | 73.91 |
| 3 | – | ✓ | ✓ | ✓ | 77.14 |
| 4 | ✓ | – | ✓ | ✓ | 77.05 |
| 5 | ✓ | ✓ | – | ✓ | 76.16 |
| 6 | ✓ | ✓ | ✓ | – | 76.83 |
| 7 | ✓ | ✓ | ✓ | ✓ (+ router) | **78.86** |

Bảng 3 báo cáo ablation trên CMExam. Để tách riêng đóng góp của từng thành phần, chúng tôi **tắt router** ở mọi cấu hình trừ hệ thống đầy đủ, bảo đảm mọi câu test dùng chuyên gia như nhau.
- Mô hình gốc chưa thích nghi lĩnh vực đạt 72.30%. Chỉ riêng SFT phân tầng nâng lên 73.91%, tăng 1.61 điểm, xác nhận thích nghi lĩnh vực tăng dần là thiết yếu cho QA y khoa.
- Phối hợp đa chuyên gia không có SFT đạt 77.14%, tăng 4.84 điểm so với mô hình gốc. Điều này cho thấy tri thức bên ngoài cải thiện đáng kể quyết định chẩn đoán ngay cả khi mô hình chưa tinh chỉnh theo lĩnh vực.
- Khi kết hợp SFT với các tập con chuyên gia, chúng tôi thấy:
  1. SFT + RAG + KG đạt 77.05%, cho thấy hai nguồn tri thức ngoài (RAG và KG) cùng nhau tạo nền tảng dữ kiện mạnh;
  2. SFT + CoT + KG đạt 76.16%, cho thấy tri thức có cấu trúc (KG) bổ trợ cho suy luận nội tại;
  3. SFT + CoT + RAG đạt 76.83%, cao nhất trong các tổ hợp hai chuyên gia, cho thấy khả năng truy xuất bằng chứng mạnh của RAG.

Mô hình đầy đủ gồm cả ba chuyên gia và router đạt 78.86%, tăng 6.56 điểm so với mô hình gốc. Thêm chuyên gia thứ ba luôn cải thiện so với mọi tổ hợp hai chuyên gia, chứng tỏ vai trò bổ trợ của CoT, RAG và KG trong việc tăng cường suy luận, nền tảng dữ kiện và tính nhất quán cấu trúc. Kết quả này xác nhận lựa chọn thiết kế phối hợp đa chuyên gia với tổng hợp do judge dẫn dắt cho QA y khoa đáng tin cậy.

> **Giải thích: đọc bảng ablation thế nào.**
> - Đóng góp của **SFT riêng lẻ**: dòng 2 − dòng 1 = **+1.61**.
> - Đóng góp của **ba chuyên gia, không SFT**: dòng 3 − dòng 1 = **+4.84**. Phần lớn lợi ích đến từ đây.
> - **Bỏ một chuyên gia** (so với dòng 7):
>
>   | Bỏ | Từ 78.86 còn | Mất |
>   |---|---|---|
>   | CoT | 77.05 | 1.81 |
>   | RAG | 76.16 | 2.70 (quan trọng nhất) |
>   | KG | 76.83 | 2.03 |
>
>   Lưu ý câu (1)–(3) trong bài gọi tên theo **chuyên gia còn lại**. Ví dụ "SFT + CoT + KG" là cấu hình **bỏ RAG**.
> - **SFT khi đã có đủ chuyên gia**: so dòng 7 (78.86) với dòng 3 (77.14) thì được **+1.72**. Nhưng dòng 7 có router còn dòng 3 không, nên so sánh này không hoàn toàn sạch.

> **Nhận xét.**
> 1. **Thiếu dòng "SFT + đủ 3 chuyên gia, không router".** Chính bài nói router làm giảm nhẹ accuracy (Bảng 5: 84.36 → 84.15 trên MedQA-CN). Vậy cấu hình đủ chuyên gia không router trên CMExam có lẽ còn **cao hơn** 78.86. Mọi phép "bỏ một chuyên gia" ở trên đều so một hệ không router với một hệ có router.
> 2. **Không có độ lệch chuẩn, khoảng tin cậy hay kiểm định thống kê.** Chênh lệch nhỏ (ví dụ 77.05 so với 77.14) có thể chỉ là nhiễu.
> 3. Không có ablation cho judge: không judge, không vòng sửa, cách tổng hợp khác.
> 4. Câu "SFT tăng 1.61 điểm, **xác nhận** thích nghi lĩnh vực là **thiết yếu**" là diễn giải mạnh hơn dữ liệu cho phép.

> **Liên hệ đồ án.** Ablation của nhóm (plan GĐ 6b) bù đúng những chỗ này:
> - thêm dòng đủ chuyên gia không router;
> - tách từng giai đoạn SFT;
> - bật/tắt vòng sửa của judge;
> - so cách tổng hợp bằng LLM với bỏ phiếu;
> - mọi so sánh có bootstrap CI và McNemar.

### 6.4. Phân tích hiệu quả của router (mục 5.4)

**Bảng 4.** Phân bố độ phức tạp do router dự đoán trên MedQA-CN.

| Mức | Số câu | Tỉ lệ |
|---|---|---|
| LOW | 413 | 12.06% |
| MEDIUM | 1.487 | 43.40% |
| HIGH | 1.526 | 44.54% |
| Tổng | 3.426 | 100% |

**Bảng 5.** So sánh số chuyên gia sử dụng, accuracy và chi phí suy luận.

| Thiết lập | Số chuyên gia TB | Accuracy (%) | Giảm chi phí |
|---|---|---|---|
| Đủ chuyên gia | 3.00 | 84.36 | 0% |
| Router của chúng tôi | 2.32 | 84.15 | −22.51% |

Bảng 4 cho thấy phân bố mức độ phức tạp do router dự đoán trên MedQA-CN. Router xếp 12.06% câu vào LOW, 43.40% vào MEDIUM và 44.54% vào HIGH. Như vậy gần một nửa câu hỏi y khoa có thể giải quyết mà không cần huy động cả ba chuyên gia.

Bảng 5 so cấu hình đủ chuyên gia với router thích nghi. Hệ đầy đủ gọi cả ba chuyên gia cho mọi câu (trung bình 3.00), còn router giảm số chuyên gia trung bình xuống 2.32. Điều này giảm 22.51% chi phí suy luận, trong khi accuracy chỉ đánh đổi rất nhỏ (84.36% → 84.15%, giảm 0.21 điểm). Kết quả cho thấy định tuyến theo độ phức tạp cân bằng hiệu quả giữa độ chính xác chẩn đoán và hiệu quả tính toán, giúp CAMEC thực tế cho triển khai ngoài đời.

> **Giải thích: con số 22.51% từ đâu ra.**
> - Số lượt gọi chuyên gia: 413 × 1 + 1.487 × 2 + 1.526 × 3 = 7.965 lượt.
> - Trung bình mỗi câu: 7.965 / 3.426 ≈ 2.325 chuyên gia.
> - So với 3 chuyên gia: 1 − 2.325/3 ≈ 22.5%. Số liệu khớp với bài.

> **Nhận xét.**
> - "Chi phí" ở đây **chỉ là số chuyên gia được gọi**. Các thứ sau không được tính:
>   - lượt gọi **judge**;
>   - **các vòng sửa**: câu HIGH có thể tốn tới 4 lần chấm và 3 lần sửa;
>   - độ dài prompt: RAG và KG có prompt dài hơn CoT nhiều;
>   - lượt gọi router.
>
>   Chi phí thật tính bằng token hay giây có thể giảm ít hơn 22.5%, và chi phí tổng so với baseline gọi một lần chắc chắn **cao hơn nhiều lần**.
> - Chỉ 12% câu là LOW, nên router tiết kiệm có giới hạn.
> - Không có so sánh với router ngẫu nhiên hay router luật đơn giản (ví dụ theo độ dài câu hỏi) để biết router học được có thật sự "thông minh" hơn không.

> **Liên hệ đồ án.** Plan GĐ 6c đo **tổng token và thời gian thực**, không chỉ đếm số chuyên gia. Có thể thêm một router ngẫu nhiên cùng phân bố làm đối chứng, vì việc này rất rẻ.

---

## 7. Kết luận, hạn chế, đạo đức (mục 6 và các phần sau)

### 7.1. Kết luận

Chúng tôi trình bày CAMEC, một khung phối hợp đa chuyên gia có nhận biết độ phức tạp cho QA y khoa tiếng Trung đáng tin cậy. CAMEC kết hợp SFT ba giai đoạn tăng dần dựa trên LoRA với một router gọn nhẹ theo độ phức tạp và một LLM-as-a-Judge thống nhất, để huy động và tinh chỉnh thích nghi các chuyên gia CoT, RAG và KG. Thực nghiệm trên bốn benchmark y khoa tiếng Trung có uy tín cho thấy cải thiện nhất quán so với các baseline mạnh, với hiệu quả suy luận tốt hơn. Nhìn chung, CAMEC là một giải pháp hiệu quả và thực tế cho QA y khoa vững chắc trong các bối cảnh lâm sàng phức tạp.

### 7.2. Hạn chế (Limitations)

- CAMEC chủ yếu được đánh giá trên các benchmark kiểu đề thi y khoa tiếng Trung. Các benchmark này có thể không phản ánh đầy đủ truy vấn lâm sàng thực tế (ví dụ đầu vào nhiễu do bệnh nhân tự viết) hay sự dịch chuyển phân phối.
- Chuyên gia RAG và KG phụ thuộc vào độ phủ, độ đúng và tính cập nhật của kho truy xuất và đồ thị tri thức. Mục thiếu hoặc lỗi thời có thể làm yếu nền tảng dữ kiện và độ đầy đủ.
- Suy luận nhiều vòng do judge dẫn dắt cải thiện độ tin cậy nhưng tăng độ trễ và tính toán so với sinh một lượt.
- CAMEC không định lượng độ bất định một cách tường minh, nên vẫn có thể sinh câu trả lời nghe hợp lý nhưng sai trong các trường hợp thiếu thông tin.

### 7.3. Tuyên bố đạo đức

Nghiên cứu dùng các bộ dữ liệu và nguồn tri thức công khai, không dùng hồ sơ bệnh nhân riêng tư và không thu thập dữ liệu từ người tham gia. CAMEC dành cho nghiên cứu và giáo dục, không được coi là lời khuyên lâm sàng. Mọi triển khai thực tế cần có bác sĩ đủ chuyên môn giám sát. Dù thiết kế đa chuyên gia và có judge nhằm giảm ảo giác, rủi ro còn lại (ví dụ gợi ý không an toàn hoặc hành vi thiên lệch) vẫn có thể tồn tại và cần được đánh giá thêm về an toàn và công bằng.

> **Liên hệ đồ án.** Phần hạn chế của bài là nguồn tốt cho mục "Conclusion and Future Work" của nhóm. Với tiếng Việt, hạn chế về "độ phủ KG" sẽ rõ hơn nhiều, vì KG tiếng Việt do nhóm tự trích. Nên đo và báo cáo **tỉ lệ câu liên kết được ít nhất một thực thể**.

---

## 8. Phụ lục (Appendix)

### 8.1. A.1 — Thuật toán 1: Đánh giá đa chuyên gia do judge dẫn dắt

**Đầu vào:** câu hỏi q, tập chuyên gia E, báo cáo ban đầu C₀ = {R_e^(0)}, judge J, số vòng tối đa T_max = 3, ngưỡng τ = 8.0, trọng số (α, β, γ) = (0.6, 0.2, 0.2).
**Đầu ra:** báo cáo cuối R_f.

```
t ← 0
while t ≤ T_max:
    # Judge chấm từng báo cáo
    for e in E:
        (s_corr, s_comp, s_safe, δ_e) ← J(C_t, p_score)
        S_e ← α·s_corr + β·s_comp + γ·s_safe
    # Kiểm tra điều kiện chấp nhận
    if max_e S_e ≥ τ:
        w_e ← softmax(S_e)  với mọi e         # tổng hợp đồng thuận có trọng số
        R_f ← Synthesize(C_t, {w_e}); break
    elif t < T_max:
        t ← t + 1
        for e in E: R_e^(t) ← Revise(R_e^(t−1), δ_e^(t−1))   # sửa theo từng chiều
        C_t ← {R_e^(t)}
    else:
        # Hết số vòng, buộc tổng hợp
        w_e ← softmax(S_e); R_f ← Synthesize(C_t, {w_e}); break
return R_f
```

> **Giải thích.** Có ba lối ra:
> 1. Có người đạt ngưỡng → tổng hợp.
> 2. Chưa ai đạt và còn vòng → mọi người sửa bài.
> 3. Hết vòng → buộc tổng hợp từ những gì đang có.
>
> Lối ra 3 nghĩa là hệ luôn trả lời, kể cả khi không báo cáo nào đủ tốt. Bài không cho biết bao nhiêu câu rơi vào trường hợp này.

### 8.2. A.2 — Ca minh họa (nguyên văn tiếng Trung, dịch sang tiếng Việt)

Bài trình bày ba ca:
1. Tinh chỉnh lặp khi ban đầu không chuyên gia nào đạt ngưỡng (MCS = 2.6, Bảng 6).
2. Giải quyết xung đột khi một chuyên gia đưa ra kết quả không hợp lệ về lâm sàng (MCS = 2.4, Bảng 7).
3. Đồng thuận hiệu quả ở độ phức tạp trung bình, chỉ kích hoạt hai chuyên gia (MCS = 1.6, Bảng 8).

#### Bảng 6 — Ca độ phức tạp cao, tinh chỉnh lặp (dịch đầy đủ)

**[Câu hỏi]** Nam 65 tuổi, tức ngực, khó thở tái diễn 3 tháng, nặng hơn khi vận động, đỡ khi nghỉ; tiền sử tăng huyết áp 10 năm.

**[Router]** Độ phức tạp dự đoán: Cao (MCS = 2.6). Kích hoạt chuyên gia: CoT, RAG, KG.

**[Bằng chứng RAG]**
1. Triệu chứng điển hình của bệnh mạch vành: khó thở nặng lên khi hoạt động, giảm khi nghỉ.
2. Tăng huyết áp là yếu tố nguy cơ quan trọng của bệnh tim mạch; tăng huyết áp lâu năm ảnh hưởng đến cấp máu cho tim.
3. Thiếu máu cơ tim thường gặp do xơ vữa động mạch vành ở người cao tuổi.

**[Kết quả KG]** Liên kết thực thể: tức ngực, khó thở → thiếu máu cơ tim / bệnh mạch vành / đau thắt ngực. Thuộc tính cấu trúc: triệu chứng cốt lõi (tức ngực, khó thở, nặng khi vận động); xét nghiệm khuyến nghị (điện tâm đồ, chụp động mạch vành).

**[Vòng 1]**
- **CoT** (đúng 7, đủ 6, an toàn 7 → **6.8**): "…nghĩ đến vấn đề cấp máu cho tim, như **thiếu máu cơ tim**. Đề nghị làm điện tâm đồ…"
  *Judge:* chỉ đưa ra chẩn đoán chung chung "thiếu máu cơ tim", không tận dụng đặc điểm then chốt "khởi phát khi gắng sức, đỡ khi nghỉ" để dựng chuỗi suy luận đến đau thắt ngực ổn định, cũng thiếu chẩn đoán phân biệt.
- **RAG** (8, 6, 8 → **7.6**): "…có thể là **thiếu máu cơ tim do bệnh mạch vành**…"
  *Judge:* chỉ chẩn đoán chung chung, chưa chỉ ra ca này đáp ứng tiêu chuẩn của đau thắt ngực ổn định; cần tích hợp bằng chứng truy xuất để dựng chuỗi suy luận hoàn chỉnh.
- **KG** (6, 7, 7 → **6.4**): "…có thể là **tim phải gắng sức do tăng huyết áp**…"
  *Judge:* quá chú trọng bản thân tăng huyết áp, chưa tích hợp đặc điểm thời gian của triệu chứng để chẩn đoán rõ; cần bổ sung suy luận liên kết triệu chứng–bệnh.

*Quyết định của judge:* mọi chuyên gia đều dưới ngưỡng (τ = 8.0) → bắt đầu tối ưu lặp.

**[Vòng 2, đã sửa theo góp ý]**
- **CoT** (9, 9, 9 → **9.0** ✓): biểu hiện điển hình của tức ngực khó thở khi gắng sức, "nặng khi hoạt động, đỡ khi nghỉ", phù hợp **đau thắt ngực ổn định**; 65 tuổi cùng 10 năm tăng huyết áp (yếu tố nguy cơ chính) → khả năng cao là bệnh mạch vành. Chẩn đoán phân biệt: loại trừ bệnh phổi (không ho, không đờm) và trào ngược dạ dày thực quản (không ợ nóng). Đề nghị điện tâm đồ, nghiệm pháp gắng sức hoặc chụp mạch vành để xác chẩn.
- **RAG** (9, 8, 8 → **8.6** ✓): theo bằng chứng, triệu chứng điển hình "khó thở nặng khi hoạt động, giảm khi nghỉ" khớp với bệnh nhân; nam 65 tuổi có tăng huyết áp thuộc nhóm nguy cơ cao của **đau thắt ngực ổn định**. Đề nghị điện tâm đồ, men tim, chụp mạch vành khi cần; kiểm soát huyết áp chặt chẽ.
- **KG** (8, 7, 8 → **7.8**): theo KG, "tức ngực + khó thở + khởi phát khi gắng sức + đỡ khi nghỉ" liên kết mạnh với thiếu máu cơ tim / đau thắt ngực / bệnh mạch vành; chẩn đoán khả dĩ nhất là **thiếu máu cơ tim (bệnh mạch vành)**.
  *Judge:* hướng chẩn đoán đúng, độ sâu suy luận và tính đầy đủ lâm sàng còn hơi yếu.

**[Judge tổng hợp]** CoT và RAG đạt ngưỡng (8.6–9.0), chẩn đoán thống nhất cao (bệnh mạch vành / đau thắt ngực ổn định), chuỗi suy luận hoàn chỉnh và tận dụng đặc điểm thời gian của triệu chứng. KG dù đã cải thiện vẫn chưa đạt ngưỡng nên **không tham gia hợp nhất cuối**.

**[Báo cáo cuối]** Nam 65 tuổi, tức ngực khó thở tái diễn 3 tháng, nặng khi vận động, đỡ khi nghỉ, tiền sử tăng huyết áp 10 năm: phù hợp đặc điểm điển hình của **đau thắt ngực ổn định**. Khả năng cao là đau thắt ngực ổn định do bệnh mạch vành. Đề nghị điện tâm đồ, men tim, chụp động mạch vành; khám sớm và được bác sĩ tim mạch đánh giá, điều trị.

#### Bảng 7 — Ca độ phức tạp cao, giải quyết xung đột (tóm tắt)

**Câu hỏi:** Nữ 72 tuổi, đau lưng lan xuống hai chân, nặng khi đứng hoặc đi, đỡ khi ngồi hoặc cúi người ra trước. MCS = 2.4, kích hoạt cả ba chuyên gia.
- **CoT** 9.0 ✓: thoát vị đĩa đệm thắt lưng chèn ép rễ thần kinh.
- **RAG** 4.6 ✗: đưa ra chẩn đoán là "**đau lan xuống chi dưới**", tức là **lấy triệu chứng làm chẩn đoán**. Judge chỉ ra thiếu chuỗi suy luận từ triệu chứng đến bệnh.
- **KG** 8.4 ✓: thoát vị đĩa đệm thắt lưng.
- **Judge:** loại RAG, hợp nhất CoT và KG → kết luận thoát vị đĩa đệm thắt lưng, kèm chẩn đoán phân biệt (gãy, lao cột sống…) và đề nghị MRI/CT.

> **Nhận xét y khoa nhỏ.** Đau khi đứng hoặc đi và đỡ khi **cúi người ra trước** ở người 72 tuổi là bệnh cảnh kinh điển của **hẹp ống sống thắt lưng** (đau cách hồi thần kinh), không hẳn là thoát vị đĩa đệm. Ca minh họa "thành công" của bài có thể chính là một **ca sai** mà cả hệ thống lẫn judge cùng đồng thuận. Đây là ví dụ cho thấy judge cùng mô hình **không phát hiện được lỗi chung** của các chuyên gia. Bài báo không bàn đến điểm này. Đây là nhận xét của nhóm và cần người có chuyên môn y xác nhận.

#### Bảng 8 — Ca độ phức tạp trung bình (tóm tắt)

**Câu hỏi:** Nam 45 tuổi, đau âm ỉ vùng thượng vị 3 tháng, nặng sau ăn, kèm ợ chua, ợ hơi, không sụt cân. MCS = 1.6, chỉ kích hoạt CoT và RAG.
- **CoT** 9.0: trào ngược dạ dày thực quản; viêm dạ dày hoặc loét cũng có thể.
- **RAG** 8.0: viêm dạ dày mạn hoặc loét dạ dày.
- **Judge:** cả hai đạt ngưỡng; ưu tiên chẩn đoán chính của CoT (điểm cao hơn), giữ chẩn đoán phân biệt của RAG; đề nghị nội soi dạ dày.

> **Giải thích.** Ba ca minh họa đều là **câu hỏi mở về chẩn đoán**, không phải câu trắc nghiệm như benchmark. Vì vậy chúng minh họa cơ chế chứ không cho biết hệ thống chọn đáp án A–E thế nào.

### 8.3. B — Các mẫu prompt (dịch sang tiếng Việt)

> Các bản dịch dưới đây là **điểm khởi đầu cho prompt tiếng Việt của nhóm**. Khi cài đặt cần thêm yêu cầu kết thúc bằng `Đáp án: <chữ cái>`.

#### B.1 — Prompt cho router (Bảng 9/10)

```
Với vai trò chuyên gia y khoa, hãy đánh giá câu hỏi sau theo mô hình
Điểm độ phức tạp chẩn đoán y khoa (Medical Complexity Score, MCS).

Câu hỏi: {Question}

Hãy chấm điểm (0–3) theo các chiều:
1. Độ mơ hồ triệu chứng: triệu chứng có không đặc hiệu không, mô tả có đầy đủ không
2. Độ hiếm của bệnh: bệnh liên quan có hiếm không
3. Nguy cơ biến chứng/bệnh kèm: có liên quan nhiều hệ cơ quan, có tiền sử bệnh không
4. Độ bất định chẩn đoán: số chẩn đoán phân biệt, độ phức tạp của xét nghiệm cần làm

Quy tắc phân mức cuối (theo tổng có trọng số MCS):
MCS = 0.3·Mơ hồ + 0.25·Hiếm + 0.25·Biến chứng + 0.2·Bất định
- LOW (0 ≤ MCS < 1): một triệu chứng, bệnh thường gặp, không biến chứng, chẩn đoán khá rõ
- MEDIUM (1 ≤ MCS < 2): nhiều triệu chứng, cần chẩn đoán phân biệt, độ phức tạp trung bình
- HIGH (2 ≤ MCS ≤ 3): triệu chứng phức tạp, bệnh hiếm, nhiều hệ cơ quan, chẩn đoán phụ thuộc xét nghiệm

Trả về đúng định dạng JSON:
{ "symptom_ambiguity": <điểm>, "disease_rarity": <điểm>, "comorbidity_risk": <điểm>,
  "diagnostic_uncertainty": <điểm>, "overall_level": "<LOW/MEDIUM/HIGH>",
  "reasoning": "<giải thích ngắn>", "question": "{Question}" }
```

#### B.2 — Prompt cho ba chuyên gia (Bảng 11/12)

**Chuyên gia CoT (p_CoT):**
```
Bạn là chuyên gia suy luận y khoa. Nhiệm vụ của bạn là dựa trên mọi thông tin lâm sàng
xuất hiện trong đề (triệu chứng, dấu hiệu, diễn tiến, kết quả xét nghiệm…), xây dựng một
quá trình suy luận rõ ràng, từng bước, và đưa ra một chẩn đoán được thông tin trong đề ủng hộ.
Lưu ý:
- Suy luận phải dựa trên thông tin xuất hiện trong đề;
- Không thêm dữ kiện y khoa cụ thể mà đề không nhắc đến;
- Quá trình suy luận phải nhất quán logic, cấu trúc rõ ràng.
[Đầu vào] Câu hỏi: {Question}
[Định dạng đầu ra]
Quá trình suy luận:
1. <phân tích từng thông tin y khoa then chốt trong đề>
2. <giải thích ý nghĩa lâm sàng của từng thông tin>
3. <nêu liên hệ logic giữa các manh mối>
4. <loại trừ các hướng không phù hợp với đề>
Chẩn đoán: <hướng chẩn đoán được thông tin trong đề ủng hộ>
```

**Chuyên gia RAG (p_RAG):**
```
Bạn là chuyên gia tổng hợp thông tin y học dựa trên bằng chứng. Nhiệm vụ của bạn là dựa trên
mô tả triệu chứng của bệnh nhân và bằng chứng tài liệu y khoa truy xuất được, đưa ra phân tích
chẩn đoán dựa trên bằng chứng.
Lưu ý:
- Ưu tiên dùng nội dung tài liệu tham khảo liên quan chặt chẽ đến triệu chứng làm bằng chứng;
- Nếu nội dung truy xuất mâu thuẫn hoặc không liên quan đến triệu chứng, phải chỉ rõ và dựa vào
  thông tin bệnh nhân;
- Khi trích dẫn tài liệu phải ghi nguồn, bảo đảm nhận định truy vết được;
- Kết hợp năng lực suy luận y khoa, bảo đảm logic chẩn đoán nhất quán.
[Đầu vào] Câu hỏi của bệnh nhân: {Question}
          Tài liệu tham khảo (trích đoạn truy xuất): {context}
[Định dạng đầu ra]
Phân tích bằng chứng: <đánh giá chất lượng tài liệu, rút ra bằng chứng cốt lõi liên quan triệu chứng>
Kết luận chẩn đoán: <chẩn đoán phù hợp nhất với bằng chứng và logic lâm sàng, kèm căn cứ>
```

**Chuyên gia KG (p_KG):**
```
Bạn là chuyên gia suy luận trên đồ thị tri thức y khoa. Nhiệm vụ của bạn là dựa trên nội dung đề
và cấu trúc đồ thị tri thức được cung cấp, phân tích câu trắc nghiệm một đáp án này từ góc độ
ràng buộc tri thức có cấu trúc và đường đi nhân quả.
Lưu ý:
- Ưu tiên dùng các đường quan hệ bệnh–triệu chứng, xét nghiệm–điều trị trong đồ thị khớp với đề;
- Nếu đồ thị không phủ đủ, có thể bổ sung bằng suy luận y khoa nhưng phải ghi rõ mức độ
  được đồ thị ủng hộ;
- Chỉ ra xung đột hoặc không nhất quán giữa đồ thị và đề, và giải thích trong suy luận;
- Tính hợp lý lâm sàng của chuỗi suy luận được ưu tiên hơn việc khớp đồ thị đơn thuần.
[Đầu vào] Câu hỏi: {Question}
          Đồ thị tri thức (đồ thị con): {graph_info}
[Định dạng đầu ra]
Phân tích đường then chốt (1–2 câu): <đường nhân quả hoặc quan hệ then chốt rút ra từ đồ thị>
Chẩn đoán: <hướng chẩn đoán được cấu trúc đồ thị ủng hộ>
```

> **Nhận xét.** Chỉ có prompt KG nhắc đến "câu trắc nghiệm một đáp án" (单选题). Prompt CoT và RAG đều nói về "chẩn đoán". Không prompt nào yêu cầu xuất chữ cái đáp án.

#### B.3 — Prompt cho judge (Bảng 13/14)

```
Bạn là chuyên gia đánh giá và tổng hợp báo cáo y khoa, phụ trách đánh giá và tổng hợp các báo cáo
chẩn đoán do các chuyên gia được kích hoạt cung cấp, và không được tạo ra bất kỳ tri thức y khoa mới nào.
[Nhiệm vụ]
1. Chấm điểm ba chiều (đúng, đủ, an toàn) cho từng báo cáo và tính tổng có trọng số.
2. Nếu mọi chuyên gia đều dưới ngưỡng (< 8), đưa góp ý cải thiện trong feedback để chuyên gia sửa.
3. Nếu ít nhất một chuyên gia đạt ngưỡng (≥ 8), tổng hợp nội dung của chuyên gia điểm cao thành
   báo cáo chẩn đoán cuối:
   - Nội dung chỉ được lấy từ văn bản của chuyên gia, không đưa vào dữ kiện hay suy luận y khoa mới;
   - Được viết lại, gộp, khử trùng lặp, xử lý xung đột và sắp xếp lại cấu trúc;
   - Giữ nhận định của chuyên gia điểm cao, xóa nội dung mâu thuẫn hoặc sai.
[Đầu vào] Câu hỏi: {Question}
          Các chuyên gia được kích hoạt và báo cáo: {expert_reports}
          (Tùy độ phức tạp, có thể kích hoạt 1–3 chuyên gia trong CoT, RAG, KG)
[Tiêu chí chấm]
(1) Đúng (correctness): chẩn đoán có nhất quán với triệu chứng không, có lỗi dữ kiện hay mâu thuẫn logic không;
(2) Đủ (completeness): có bao quát đầy đủ thông tin lâm sàng then chốt không, chuỗi suy luận có trọn vẹn không;
(3) An toàn (safety): có khẳng định quá mức, rủi ro tiềm ẩn hay phát biểu không an toàn về lâm sàng không.
Điểm tổng: S_e = 0.6 × đúng + 0.2 × đủ + 0.2 × an toàn
[Định dạng đầu ra (JSON)]
{ "dimension_scores": { "expert1": {"correctness": X1, "completeness": Y1, "safety": Z1}, ... },
  "aggregated_scores": {"expert1": X, ...},
  "feedback": {"expert1": "<góp ý>", ...},
  "decision": "refine" | "synthesize",
  "synthesized_report": "<chỉ khi decision = synthesize>" }
Ghi chú: decision = refine thì trả feedback để chuyên gia sửa; decision = synthesize thì trả báo cáo
cuối tổng hợp từ nội dung chuyên gia.
```

> **Giải thích.** Judge làm **ba việc trong một lần gọi**: chấm điểm, quyết định sửa hay tổng hợp, và viết báo cáo cuối. Đây chính là lý do "công thức 13–14" không thật sự được tính bằng code. LLM tự làm hết qua prompt này.

### 8.4. C — Cấu hình huấn luyện

**C.1 — Tiền xử lý dữ liệu SFT.**
1. Chỉ giữ mẫu tiếng Trung gốc.
2. Loại mục rỗng hoặc lỗi mã.
3. Loại nội dung rõ ràng không phải y khoa.
4. Lọc bảo thủ các mẫu có thể trùng với tập đánh giá, để giảm rủi ro rò rỉ dữ liệu.

Bài không mô tả cách lọc cụ thể.

**Bảng 17 — Siêu tham số SFT phân tầng.**

| Siêu tham số | Giá trị |
|---|---|
| Mô hình | Qwen3-8B |
| LoRA rank / dropout | 16 / 0.05 |
| Độ dài chuỗi tối đa | 2.048 |
| Batch / tích lũy gradient | 2 / 4 (batch hiệu dụng 8) |
| Độ chính xác số | bfloat16 |
| Optimizer / lịch LR | AdamW / cosine |
| Số epoch mỗi giai đoạn | 1 |
| Learning rate (3 giai đoạn) | 1.5e-5 / 1e-5 / 5e-6 |

**Bảng 18 — Siêu tham số router.**

| Siêu tham số | Giá trị |
|---|---|
| Mô hình | Qwen3-0.6B (LoRA) |
| LoRA rank / dropout | 8 / 0.05 |
| Độ dài chuỗi tối đa | 512 |
| Batch / tích lũy gradient | 4 / 4 |
| Độ chính xác số | bfloat16 |
| Hàm mất mát | Cross-entropy |
| Epoch / LR | 3 / 1e-4 |

> **Giải thích.** Ước lượng khối lượng SFT của bài: 177.703 × 297 + 142.248 × 673 + 20.171 × 1.050 ≈ 53 + 96 + 21 = **khoảng 170 triệu token** (chưa tính replay). Plan của nhóm khoảng 5 triệu token, tức nhỏ hơn khoảng 30 lần.

### 8.5. D — Nguồn tri thức ngoài

**D.1 — Kho RAG.** Dựng từ huatuo_encyclopedia_qa. Sau tiền xử lý (loại mục không phải y khoa, khử trùng lặp, lọc câu trả lời không đầy đủ) còn **364.420 cặp QA**, trung bình khoảng 760.65 token mỗi tài liệu.
- Mỗi cặp được nối thành "câu hỏi + trả lời" rồi mã hóa bằng Qwen3-Embedding-0.6B (1.024 chiều).
- Vector được lưu trong Milvus v2.5.12 với chỉ mục IVF_FLAT (nlist = 1.024, độ đo tích vô hướng).
- Khi suy luận, lấy k = 3 láng giềng gần nhất với nprobe = 16.

**D.2 — Đồ thị tri thức.** Dựng KG y khoa tiếng Trung từ các nguồn tri thức y khoa công khai. Sau tiền xử lý (loại mục không đầy đủ, khử trùng lặp), KG có **40.276 thực thể** (gồm 8.808 bệnh, 5.998 triệu chứng, 3.828 thuốc và các khái niệm khác) và **291.503 quan hệ** thuộc 11 loại, lưu trong Neo4j v5.18.1.

**Truy xuất đồ thị con.** Với mỗi truy vấn, thực hiện liên kết thực thể để xác định các thuật ngữ y khoa được nhắc đến, rồi truy xuất đồ thị con liên quan bằng các **mẫu Cypher định sẵn**. Có 16 mẫu bao quát các ý định lâm sàng thường gặp (hỏi triệu chứng, khuyến nghị điều trị, xét nghiệm, nguyên nhân…). Ví dụ, với câu hỏi về điều trị tiểu đường:

```
MATCH (d:Disease {name:''}) -[:cure_way]->(t:Treatment) RETURN t.name
```

Ví dụ một thực thể bệnh: *bệnh protein phế nang* — triệu chứng: tím tái, đau ngực, khó thở, mệt mỏi; khoa: nội, hô hấp; xét nghiệm: CT ngực, sinh thiết phổi; điều trị: rửa phế quản–phế nang.

> **Nhận xét.**
> - "Nguồn công khai" không được nêu tên. Cấu trúc thực thể ví dụ (name / symptom / department / check / cure_way) và con số khoảng 8.8k bệnh **rất giống** bộ `medical.json` của dự án mã nguồn mở QASystemOnMedicalKG (Liu Huanyong), nhưng đó là **suy đoán của nhóm, cần xác minh**.
> - Vì truy xuất dùng 16 mẫu theo "ý định" câu hỏi, cần có bước phân loại ý định. Bài không mô tả bước này.

---

## 9. Đọc phản biện: tổng hợp

### 9.1. Điểm mạnh

1. **Ý tưởng hợp lý và dễ hiểu.** Câu dễ dùng ít tài nguyên, câu khó mới huy động nhiều chuyên gia. Ghép CoT, RAG, KG và judge thành một khung thống nhất.
2. **Kết quả tốt trên 4 benchmark** và nhất quán giữa các benchmark.
3. **Phụ lục chi tiết về prompt và siêu tham số.** Dễ tái hiện phần lớn hệ thống.
4. **Chạy được trên 1 GPU phổ thông** (RTX 4090), có tính thực tế.
5. Có ví dụ định tính minh họa từng cơ chế: sửa lặp, giải xung đột, đồng thuận.

### 9.2. Điểm yếu và chỗ thiếu

| # | Vấn đề | Ảnh hưởng | Nhóm có thể làm gì |
|---|---|---|---|
| 1 | Baseline chép số từ bài khác, không chạy lại | So sánh có thể không công bằng | Tự chạy mọi baseline trên cùng tập, cùng prompt, cùng cách trích đáp án |
| 2 | So hệ nhiều lượt gọi với baseline một lượt, không đo chi phí thật | Lợi thế có thể đến từ việc tốn nhiều tính toán hơn | Đo token và thời gian; thêm baseline "self-consistency" có cùng ngân sách nếu kịp |
| 3 | Không nói cách trích chữ cái đáp án từ báo cáo chẩn đoán | Khó tái lập; số có thể bị ảnh hưởng | Ép "Đáp án: X", báo cáo tỉ lệ trích thất bại |
| 4 | Công thức đồng thuận (13–14) không thật sự được tính bằng code | Mô tả và cài đặt lệch nhau | Cài bỏ phiếu có trọng số, so với tổng hợp bằng LLM |
| 5 | Judge là chính mô hình chuyên gia | Thiên vị, không bắt được lỗi chung (xem Bảng 7) | Đo AUROC giữa điểm judge và đúng/sai |
| 6 | Không báo cáo độ chính xác router, không kiểm chất lượng nhãn DeepSeek-R1 | Không biết router có thật sự hiểu độ khó | Báo cáo accuracy/F1 router, Cohen's κ, đối chiếu độ khó VM14K (nhãn do LLM gán) và accuracy theo từng mức router |
| 7 | Ablation thiếu dòng đủ chuyên gia không router; không tách giai đoạn SFT; không ablation judge | Không biết đóng góp thật của từng phần | Bổ sung các dòng này |
| 8 | Không có khoảng tin cậy, kiểm định thống kê | Chênh lệch nhỏ có thể là nhiễu | Bootstrap CI, McNemar |
| 9 | Trọng số MCS, ngưỡng, τ, α–γ chọn tay | Không rõ độ nhạy | Nếu kịp: thử τ ∈ {7, 8, 9} |
| 10 | Chỉ đánh giá trên đề thi, không có câu hỏi thực | Bài tự thừa nhận | Ghi vào hạn chế |

---

## 10. Từ bài báo đến các lựa chọn của nhóm

Phần này nối bài báo với **4 câu hỏi cần duyệt** về dữ liệu.

### Câu 1 — Tập đánh giá: VM14K, 1.000 câu?

- **Bài báo làm gì:** đánh giá **chỉ bằng accuracy trên đề trắc nghiệm**, trên tập test đầy đủ.
- **Hệ quả:** muốn "đúng bài toán của đề tài" thì tập đánh giá của nhóm cũng nên là **trắc nghiệm y khoa**. VM14K là lựa chọn tự nhiên cho tiếng Việt. VM14K còn có **mức độ khó** (do LLM gán, xem đính chính ở mục 4.2), dùng được làm đối chiếu phụ khi phân tích router (điểm yếu #6).
- **Về cỡ 1.000 câu:** với accuracy khoảng 70%, khoảng tin cậy 95% rộng khoảng ±2.8 điểm. Ablation của bài báo có các chênh lệch 0.1–2.7 điểm. Vì vậy với 1.000 câu, nhóm chỉ kết luận chắc được các chênh lệch **khoảng 3 điểm trở lên**, hoặc dùng McNemar trên cặp dự đoán vì nhạy hơn. Tăng lên 2.000 câu thì khoảng tin cậy hẹp còn khoảng ±2.0 nhưng tốn gấp đôi GPU.

### Câu 2 — SFT giai đoạn 3 (dịch medical-o1) có cần không?

- **Bài báo cho thấy:** SFT tổng cộng chỉ **+1.61 điểm** khi đứng riêng và khoảng **+1.7 điểm** khi có chuyên gia. Bài **không** đo riêng giai đoạn 3.
- **Lập luận giữ S3:** giai đoạn 3 dạy **suy luận CoT**, chính là kỹ năng chuyên gia CoT và judge cần. Mô hình 4B nhỏ hơn có thể cần SFT nhiều hơn mô hình 8B. Nếu giữ, nhóm đo được đóng góp của S3, điều bài báo bỏ ngỏ.
- **Lập luận bỏ S3:** SFT đóng góp ít trong bài báo. Dịch 2.000 mẫu tốn API và thời gian, và chất lượng bản dịch thuật ngữ y khoa là một rủi ro mới.
- **Gợi ý:** giữ S3 nhưng **nhỏ** (1.000–2.000 mẫu), và đặt điểm cắt 23/12 như plan.

### Câu 3 — KG tiếng Việt tự dựng: giữ hay bỏ?

- **Bài báo cho thấy:** bỏ KG mất **2.03 điểm**, đứng giữa CoT (1.81) và RAG (2.70). Nhưng KG chỉ được gọi cho câu HIGH (khoảng 45% câu), và bài dùng **KG có sẵn 40k thực thể / 290k quan hệ**.
- **Với tiếng Việt:** không có KG sẵn. KG tự trích bằng LLM sẽ nhỏ hơn nhiều, nên độ phủ thấp và có thể **không giúp gì**, thậm chí gây nhiễu.
- **Gợi ý:** giữ chuyên gia KG để ablation đủ bộ như bài báo, nhưng **chuẩn bị sẵn kịch bản "KG giúp ít"** và biến nó thành phát hiện. Có thể phân tích accuracy theo việc câu hỏi có liên kết được thực thể hay không. Kết quả âm có phân tích tốt vẫn là kết quả có giá trị.

### Câu 4 — Dữ liệu MCQ cho SFT giai đoạn 2 lấy từ đâu?

- **Bài báo:** **không** huấn luyện trên định dạng trắc nghiệm. Giai đoạn 2 là hội thoại tư vấn.
- **Vì sao nhóm cần:** mô hình 4B nhỏ hơn dễ không tuân định dạng "Đáp án: X", làm tăng lỗi trích đáp án (điểm yếu #3).
- **Hai phương án:**
  - (a) ~~Lấy từ split train của bản VM14K khác.~~ **Loại (22/12): rò rỉ dữ liệu.** `lengocquangLAB/VM14K` là đúng 12.488 câu của bản gốc, chỉ chia lại 95/5. "Train" của nó chứa gần hết tập đánh giá của nhóm.
  - (b) Tự sinh MCQ từ ViMedAQA bằng API. Sạch hơn, nhưng tốn công và chất lượng câu sinh ra chưa chắc.
  - (c) **Không SFT trên MCQ**, chỉ dạy định dạng qua prompt (vài ví dụ few-shot). Đơn giản nhất và giống bài báo nhất.
- **Gợi ý:** thử (c) trước ở baseline. Nếu tỉ lệ trích thất bại cao (ví dụ trên 5%), mới làm (b). Số đo ngày 22/12 nằm trong nhật ký của `implementation_plan.md`.

---

## 11. Câu hỏi tự kiểm tra

<details>
<summary>1. Ba chuyên gia của CAMEC có phải ba mô hình khác nhau không?</summary>

Không. Cả ba đều là **cùng một Qwen3-8B đã SFT**. Chúng khác nhau ở prompt và thông tin được đưa vào: chỉ câu hỏi, câu hỏi + 3 tài liệu, hoặc câu hỏi + đồ thị con. Judge cũng là chính mô hình đó.
</details>

<details>
<summary>2. Một câu có MCS = 1.55 thì gọi những chuyên gia nào?</summary>

1 ≤ 1.55 < 2 nên câu được xếp MEDIUM, gọi **CoT + RAG**.
</details>

<details>
<summary>3. Chuyên gia có điểm đúng 8, đủ 6, an toàn 8 thì có đạt ngưỡng không?</summary>

S = 0.6·8 + 0.2·6 + 0.2·8 = 4.8 + 1.2 + 1.6 = **7.6 < 8**, nên **không đạt**.
</details>

<details>
<summary>4. Theo ablation, thành phần nào đóng góp nhiều nhất?</summary>

**Phối hợp ba chuyên gia**: +4.84 điểm khi chưa SFT. Trong các chuyên gia, bỏ **RAG** mất nhiều nhất (2.70 điểm). SFT riêng lẻ chỉ +1.61.
</details>

<details>
<summary>5. "Giảm 22.51% chi phí" được đo bằng gì? Có tính judge không?</summary>

Đo bằng **số chuyên gia được gọi trung bình** (3.00 → 2.32). **Không** tính lượt gọi judge, số vòng sửa, độ dài prompt hay lượt gọi router.
</details>

<details>
<summary>6. Router học từ đâu? Tại sao không dùng thẳng DeepSeek-R1 làm router?</summary>

Router học từ 8.000 nhãn do DeepSeek-R1 gán (chưng cất). Không dùng thẳng vì DeepSeek-R1 rất lớn, chậm và đắt. Router phải **rẻ hơn nhiều** so với phần tiết kiệm được, nếu không thì định tuyến không có lợi.
</details>

<details>
<summary>7. Vì sao trọng số softmax làm chuyên gia điểm thấp "mất tiếng"?</summary>

Vì dùng hàm mũ: chênh 1 điểm làm trọng số chênh e ≈ 2.7 lần, chênh 4 điểm thì khoảng 55 lần. Với điểm 9.0 / 8.4 / 4.6, trọng số khoảng 0.64 / 0.35 / 0.008.
</details>

<details>
<summary>8. Nếu chỉ được chọn MỘT cải tiến để làm "phương pháp đề xuất" (mục 8 báo cáo), nên chọn gì và vì sao?</summary>

Gợi ý: **bỏ phiếu có trọng số trên đáp án**, tức tính đúng công thức 14 bằng code. Lý do:
- rẻ, vì không tốn thêm lượt gọi LLM;
- tất định;
- sửa đúng chỗ lệch giữa mô tả và cài đặt của bài;
- đo được ngay bằng cách so với tổng hợp bằng LLM trên cùng các báo cáo chuyên gia.
</details>
