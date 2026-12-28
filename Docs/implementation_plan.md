# Kế hoạch thực hiện đồ án CK — ViCAMEC

*Lập ngày 17/12/2026. Hạn nộp báo cáo: **31/12/2026** (không có seminar). Còn 14 ngày.*

## 0. Tóm tắt các quyết định đã chốt

| Vấn đề | Quyết định | Lý do |
|---|---|---|
| Bài toán | Hỏi đáp y khoa **trắc nghiệm**, phối hợp nhiều chuyên gia theo độ phức tạp (theo CAMEC) | Đúng bài toán của đề tài; trắc nghiệm có độ đo tự động rõ ràng (accuracy) |
| Dữ liệu | **Tiếng Việt là chính** (VM14K), **tiếng Trung đối chứng** (tập con CMExam) | Điểm cộng dữ liệu tiếng Việt; vẫn so được với bài báo |
| Phạm vi | **Gần đầy đủ**: SFT LoRA 3 giai đoạn + router + 3 chuyên gia + judge | Nhóm chọn; có điểm cắt (mục 4) nếu trễ |
| Tính toán | Kaggle/Colab miễn phí (T4 16GB) + API LLM rẻ cho việc phụ (dịch, gán nhãn, trích bộ ba KG) | Nhóm chọn |
| Mô hình | Qwen3-4B (chuyên gia + judge), Qwen3-0.6B (router), Qwen3-Embedding-0.6B (RAG) | Bản thu nhỏ đúng họ mô hình của bài báo, chạy vừa T4 |
| Báo cáo | ACL Short Paper, tiếng Anh, ≤ 4 trang | Yêu cầu môn học |
| Nhóm | Kiên (nhóm trưởng), Huy, Phát, Đăng | |

Dữ liệu GK (Hán–Việt chính sử) **không dùng**: khác lĩnh vực, ghép vào chỉ để lấy điểm cộng sẽ khiên cưỡng. Điểm cộng lấy từ dữ liệu tiếng Việt.

## 1. Đối chiếu yêu cầu môn học → nơi đáp ứng

| Yêu cầu (LM-code_requirements) | Đáp ứng ở |
|---|---|
| Mô tả bài toán, ví dụ, hình minh họa | Báo cáo §2 + Hình 1 (sơ đồ pipeline) — GĐ 7 |
| Dữ liệu: nguồn, quy mô, chia tập, tiền xử lý, chất lượng | GĐ 1; bảng thống kê + kiểm tra rò rỉ |
| Phương pháp, khác gì so với bài tham khảo | GĐ 2–5; bảng "CAMEC vs ViCAMEC" trong README |
| Ít nhất 1 baseline | GĐ 1: zero-shot, CoT, SFT-only |
| Độ đo tự động | Accuracy (tổng, theo mức khó, theo chuyên khoa) + chi phí |
| Phân tích định lượng + ablation | GĐ 6: bảng chính, ablation, router |
| Phân tích định tính, error analysis | GĐ 6: gán nhãn lỗi 60–100 câu sai |
| Hướng phát triển từ kết quả | Báo cáo §7, viết từ bảng lỗi |
| Mục 8: phương pháp đề xuất | Bỏ phiếu có trọng số thay cho tổng hợp bằng LLM + đo chi phí bằng token (mục 6) |
| Mục 9: link Drive code + dữ liệu | GĐ 7 |

## 2. Kiến trúc hệ thống

```
                 ┌──────────────────────── offline ────────────────────────┐
                 │ SFT 3 giai đoạn (QLoRA) → adapter Qwen3-4B              │
                 │ Gán nhãn MCS bằng API → huấn luyện router Qwen3-0.6B    │
                 │ Kho RAG: nhúng QA tiếng Việt → FAISS                    │
                 │ KG: trích bộ ba bằng API → NetworkX + từ điển bí danh   │
                 └─────────────────────────────────────────────────────────┘
câu hỏi ─► router ─► {CoT} | {CoT, RAG} | {CoT, RAG, KG}
              mỗi chuyên gia: báo cáo + "Đáp án: X"
           ─► judge (cùng Qwen3-4B, nhiệt độ 0.3): điểm đúng/đủ/an toàn 0–10 + góp ý
              max S < 8 và t < 3 → chuyên gia sửa theo góp ý → chấm lại
           ─► đồng thuận: (a) judge tổng hợp bằng prompt (như bài báo)
                          (b) bỏ phiếu: score(X) = Σ_e softmax(S_e) · [đáp án của e = X]
           ─► đáp án cuối
```

Thay đổi so với bài báo (phải nêu trong báo cáo):
1. Mô hình 4B thay 8B. QLoRA fp16 thay bf16, vì T4 không hỗ trợ bf16.
2. Dữ liệu SFT nhỏ hơn khoảng 30 lần, bằng tiếng Việt.
3. FAISS thay Milvus, NetworkX thay Neo4j. Trừ quy mô, chức năng truy xuất tương đương.
4. KG tiếng Việt tự dựng bằng cách trích bộ ba bằng LLM. Bài báo dùng KG công khai có sẵn.
5. Mọi đầu ra đều phải kết thúc bằng `Đáp án: <chữ cái>`. Bài báo dùng báo cáo chẩn đoán tự do, nên phải thêm bước trích đáp án.
6. Thêm cách đồng thuận (b) và đo chi phí thật (token, giây), không chỉ đếm số chuyên gia.

## 3. Các giai đoạn

Ký hiệu: **[K]** Kiên, **[H]** Huy, **[P]** Phát, **[Đ]** Đăng. Ngày là ngày *xong*. Các giai đoạn 2, 3, 4 chạy **song song**.

### GĐ 0 — Khởi động (17–18/12) · [K] chủ trì, cả nhóm

- [ ] Tạo repo GitHub **private** `NLP-CK-24TNT` (xong 17/12) và mời Huy, Phát, Đăng làm collaborator.
- [x] Tạo khung thư mục như README, kèm `requirements.txt`, `.gitignore` (`.env`, `data/raw/`, `models/`, `*.safetensors`) và `.env.example`.
- [ ] Mỗi người tạo tài khoản Kaggle đã xác minh số điện thoại (khoảng 30 giờ GPU/tuần mỗi người) và một API key (DeepSeek hoặc Gemini) **chung cho nhóm, lưu trong `.env`**.
- [ ] Đọc lại bài CAMEC §3 và phụ lục B (prompt). Mỗi người phải giải thích được phần mình làm.
- [x] Chốt định dạng dữ liệu chung `MCQItem`: `{id, lang, question, options{A..E}, answer, specialty, difficulty, source}`.

**Đầu ra:** repo chạy được `pip install -r requirements.txt` và một notebook Kaggle mẫu load được Qwen3-4B.

### GĐ 1 — Dữ liệu và baseline (18–21/12) · [Đ] dữ liệu, [K] khung đánh giá

**1a. Tải và chuẩn hóa dữ liệu** [Đ]
- [x] VM14K (Kiên làm 22/12 vì baseline cần; `scripts/prepare_eval.py`):
  - kiểm tra 2 bản trên HF (`AnonymouseV/VM14K` và `lengocquangLAB/VM14K`), xem split nào thật sự công khai, giấy phép (CC BY-NC 4.0) và cột độ khó/chuyên khoa;
  - **tập đánh giá cố định**: 1.000 câu, lấy mẫu phân tầng theo mức khó và chuyên khoa, seed 42. Lưu danh sách id vào `data/splits/vm14k_eval.txt`;
  - phần còn lại (9.847 câu, `data/processed/vm14k_pool.jsonl`): dùng làm dữ liệu gán nhãn router, **không** dùng cho SFT để tránh lệch phân phối;
  - kết quả kiểm tra: `lengocquangLAB/VM14K` là **đúng 12.488 câu** của `AnonymouseV/VM14K`, chỉ chia lại 95/5. **Cấm dùng "train" của bản này để SFT**, vì nó chứa gần hết tập đánh giá.
- [x] CMExam: lấy 500 câu test (seed 42) làm tập đối chứng tiếng Trung.
- [ ] Kho văn bản tiếng Việt: ViMedAQA, ViHealthQA, hungnm/vietnamese-medical-qa. Ghi giấy phép từng bộ.
- [ ] **Kiểm tra rò rỉ** (`src/vicamec/data/leakage.py`):
  - chuẩn hóa (bỏ dấu câu, viết thường) rồi so hash hoặc n-gram 8 giữa tập đánh giá và (dữ liệu SFT ∪ kho RAG ∪ dữ liệu router);
  - với tập đánh giá vs kho RAG: tìm câu gần trùng bằng embedding, cosine > 0.95;
  - loại các mục trùng và ghi số lượng vào báo cáo.
- [x] Bảng thống kê: số câu, độ dài trung bình, phân bố mức khó và chuyên khoa → `results/data_stats.json` (tập đánh giá; còn thiếu dữ liệu SFT/RAG).

**1b. Khung đánh giá** [K]
- [x] `eval/extract.py`: trích đáp án bằng regex `Đáp án:\s*([A-E])`, fallback chữ cái cuối cùng xuất hiện. Đếm **tỉ lệ trích thất bại**, vì đó cũng là lỗi cần báo cáo.
- [x] `eval/metrics.py`: accuracy tổng, theo mức khó, theo chuyên khoa; khoảng tin cậy 95% bằng bootstrap (1.000 lần lấy mẫu); McNemar test khi so hai hệ thống.
- [x] Mỗi lần chạy ghi `results/<setup>/<split>/<run>/predictions.jsonl` (câu, đầu ra thô, đáp án trích, số token, thời gian) và `metrics.json`.
- [ ] Chạy suy luận bằng **vLLM** trên Kaggle (T4, fp16), tắt chế độ thinking của Qwen3 trừ khi cấu hình bật. *Code và notebook 01 đã viết, **chưa chạy thử trên Kaggle**.*
- [x] Thêm backend **Ollama** chạy trên laptop (RTX 3050 6GB, Qwen3-4B 4-bit Q4_K_M) để có số sớm. Số 4-bit (`local-q4`) để riêng, **không trộn** với số fp16.

**1c. Baseline** [K]
- [x] B1: Qwen3-4B zero-shot, trả lời thẳng. *(`local-q4`; fp16 chưa)*
- [x] B2: Qwen3-4B + CoT (prompt CoT của bài báo, dịch sang tiếng Việt). *(`local-q4`; fp16 chưa)*
- [x] B3: Qwen3-4B + RAG đơn (không judge). Chạy được khi xong GĐ 3. *(23/12, `local-q4`: VM14K 48,0%, CMExam 64,8%; bản fp16 chưa chạy)*
- [ ] Chạy B1, B2 trên cả VM14K-eval và CMExam-500. *Bản 4-bit xong 22/12 (số ở §8). Còn bản fp16 trên Kaggle.*

**Đầu ra:** có số baseline trước 21/12. Đây là "lưới an toàn": nếu các phần sau trễ, vẫn có kết quả để viết báo cáo.

### GĐ 2 — SFT phân tầng 3 giai đoạn (19–24/12) · [H]

| Giai đoạn | Mục tiêu | Dữ liệu (dự kiến) | Số mẫu |
|---|---|---|---|
| S1 Domain adaptation | Thuật ngữ, văn phong y khoa tiếng Việt | ViHealthQA + vietnamese-medical-qa | ~6.000 |
| S2 Instruction following | Theo định dạng chỉ dẫn, trả lời có cấu trúc | ViMedAQA (dạng instruction) + 1.000 câu MCQ định dạng "Đáp án: X" | ~4.000 |
| S3 Clinical reasoning | Suy luận CoT lâm sàng | medical-o1-reasoning-SFT (bản en), dịch 2.000 mẫu sang tiếng Việt bằng API | ~2.000 |

- [ ] Lọc dữ liệu: bỏ mẫu rỗng hoặc lỗi mã, bỏ mẫu không phải y khoa (lọc nhanh bằng API, giống bài báo), cắt độ dài ≤ 1.024 token.
- [ ] **Replay**: mỗi giai đoạn trộn thêm 10–20% mẫu của giai đoạn trước, giống bài báo, để giảm quên.
- [ ] Huấn luyện bằng Unsloth (hoặc PEFT + bitsandbytes), QLoRA 4-bit:
  - rank 16, alpha 32, dropout 0.05; max_len 1024;
  - batch 2 × grad_accum 4; AdamW, lịch cosine, 1 epoch mỗi giai đoạn;
  - LR 1.5e-5 / 1e-5 / 5e-6 như bài báo. Nếu loss gần như không giảm, thử 1e-4 / 5e-5 / 2e-5. LoRA trên mô hình nhỏ thường cần LR cao hơn; ghi lại lựa chọn này;
  - fp16 (T4).
- [ ] Ước lượng thời gian: khoảng 12.000 mẫu × 400 token ≈ 5 triệu token, vào khoảng 1–2 giờ T4 cho cả 3 giai đoạn. Cần đo thực tế ở S1 rồi điều chỉnh.
- [ ] Lưu adapter sau **mỗi** giai đoạn (S1, S1+S2, S1+S2+S3) lên Kaggle Dataset hoặc HF (private). Ablation cần cả 3 bản.
- [ ] Kiểm tra nhanh: chạy B1 với từng adapter trên 200 câu VM14K-eval để xem giai đoạn nào giúp hay hại.

**Đầu ra:** adapter `sft_s3` (bản chính) + `sft_s1`, `sft_s12`; bảng accuracy theo giai đoạn.
**Rủi ro:** dịch S3 bằng API có thể lỗi thuật ngữ → kiểm tay 30 mẫu. Nếu tệ quá thì dùng S3 bằng tiếng Anh và ghi rõ trong báo cáo.

### GĐ 3 — Chuyên gia RAG và KG (19–23/12) · [P]

**3a. RAG**
- [x] Gộp kho văn bản tiếng Việt thành tài liệu dạng "câu hỏi + trả lời"; khử trùng lặp; bỏ các mục trùng với tập đánh giá (kết quả 1a). *(22/12: 37.248 đoạn từ ViMedAQA, ViHealthQA, vietnamese-medical-qa; bỏ 18 trùng lặp, 0 rò rỉ)*
- [x] Nhúng bằng Qwen3-Embedding-0.6B trên Kaggle; dựng FAISS `IndexFlatIP` (kho < 50k tài liệu) hoặc `IVFFlat` (nlist 1.024, nprobe 16, giống bài báo); lấy top-k=3. *(chạy trên laptop RTX 4060; notebook 03 chạy lại được trên Kaggle)*
- [x] Kho tiếng Trung (đối chứng): khoảng 50k mục huatuo_encyclopedia_qa, nhúng tương tự. *(49.974 đoạn; bỏ 25 trùng lặp, 1 rò rỉ)*
- [x] Đánh giá nhanh truy xuất: tự gán 50 câu VM14K-eval xem top-3 có tài liệu liên quan không (precision@3 thủ công). *(24/12, nhãn máy gán trên đúng đoạn văn chuyên gia thấy: precision@3 0,147, hit@3 0,26, precision@1 0,18. Nhãn do Claude gán theo tiêu chí trong `scripts/eval_retrieval.py`, cột `relevant_machine`)*
- [ ] Phát rà thủ công 150 dòng trong `data/processed/retrieval_label_vm14k_eval.csv` (sửa cột `relevant`, ghi lý do ở `note`), rồi chạy `python scripts/eval_retrieval.py score --split vm14k_eval --reviewer "Phát"`. Lệnh này ghi số nhãn đã sửa và tách kết quả máy gán với kết quả người rà trong `results/rag_stats.json`. *(hạn 25/12 theo `PHAN_CONG.md`)*
- [x] Đối chiếu ID của 4 tệp ngữ cảnh và dự đoán B3/KG với commit dữ liệu `29dba0b` trước lượt chạy 27/12: `scripts/check_rag_kg.py` → `results/rag_kg_checks.json`. *(24/12: đạt hết, không cần chạy lại)*
- [x] Ví dụ truy xuất và liên kết thực thể sai cho Kiên và Đăng: `Docs/rag_kg_errors.md`. *(24/12)*
- [x] `experts/rag.py`: xuất `context_rag_<split>.jsonl` (định dạng ở `data/README.md`). Prompt p_RAG đã có trong `prompts.py`.

**3b. KG**
- [x] Bên Trung: kiểm tra nguồn KG công khai mà bài báo có vẻ dùng. Số liệu 8.808 bệnh khớp với bộ `medical.json` của dự án QASystemOnMedicalKG, **cần xác minh**. Nếu đúng thì nạp thẳng vào NetworkX. *(đã xác minh: 8.808 bệnh, 5.998 triệu chứng, 3.828 thuốc, đúng như phụ lục D.2)*
- [x] Bên Việt:
  - trích bộ ba từ các tài liệu về bệnh trong ViMedAQA/ViHealthQA bằng API, prompt JSON; *(chưa có API key nên dùng Qwen3-4B Q4 chạy local qua Ollama; 609 bài bệnh + 442 bài thuốc của ViMedAQA, 0 lỗi. Notebook 03 cho phép chạy lại bằng DeepSeek)*
  - 8 loại quan hệ: `trieu_chung`, `nguyen_nhan`, `xet_nghiem`, `dieu_tri`, `thuoc`, `bien_chung`, `chuyen_khoa`, `phong_ngua`; *(thêm `chong_chi_dinh`, `tac_dung_phu` từ bài thuốc)*
  - mục tiêu ~2.000–3.000 thực thể bệnh; *(2.094 thực thể bệnh, tổng 11.973 thực thể, 20.821 cạnh)*
  - chuẩn hóa tên thực thể (viết thường, bỏ khoảng trắng thừa) và dựng từ điển bí danh.
- [x] Liên kết thực thể: khớp chuỗi dài nhất trên câu hỏi; nếu không khớp được thì tìm thực thể gần nhất bằng embedding (cosine > 0.8). Mở rộng đồ thị con bán kính r=1 rồi chuyển thành văn bản (tối đa 30 cạnh). *(khớp cả câu hỏi lẫn phương án; ngưỡng 0.8 một mình cho nhiều liên kết sai nên thêm điều kiện chung ≥ 2 âm tiết/chữ, xem docstring `experts/kg.py`)*
- [x] Ghi thống kê KG (số thực thể, số quan hệ, độ phủ: % câu đánh giá liên kết được ≥ 1 thực thể). *(`results/kg_stats.json`)*
- [x] `experts/kg.py`: xuất `context_kg_<split>.jsonl`. Prompt p_KG đã có trong `prompts.py`.

**Đầu ra:** `faiss_vi.index`, `faiss_zh.index`, `kg_vi.json.gz`, `kg_zh.json.gz` (JSON nén thay cho gpickle: nạp pickle có thể chạy mã); hai chuyên gia chạy được trên 20 câu mẫu.
**Rủi ro:** độ phủ KG tiếng Việt thấp → vẫn giữ nguyên chuyên gia KG; đưa độ phủ vào phân tích như một hạn chế (đúng như mục Limitations của bài báo).

### GĐ 4 — Router theo độ phức tạp (19–23/12) · [Đ]

- [ ] Gán nhãn MCS bằng API: khoảng 3.000 câu tiếng Việt (lấy từ `data/processed/vm14k_pool.jsonl`) + 1.000 câu CMExam train, dùng prompt phụ lục B.1 (dịch sang tiếng Việt). Lưu cả 4 điểm thành phần và lời giải thích.
- [ ] Tính MCS = 0.3·f1 + 0.25·f2 + 0.25·f3 + 0.2·f4 → LOW (<1) / MEDIUM ([1,2)) / HIGH (≥2). Xem phân bố nhãn; nếu lệch nặng, ghi lại, không tự đổi ngưỡng.
- [ ] Kiểm tra chất lượng nhãn: gán lại 100 câu lần 2 (hoặc bằng API khác), tính Cohen's κ.
- [ ] Huấn luyện Qwen3-0.6B làm bộ phân loại 3 lớp (LoRA rank 8, max_len 512, 3 epoch, LR 1e-4, cross-entropy). Chia train/dev 90/10.
- [ ] Báo cáo accuracy và macro-F1 của router trên dev. **Bài báo không báo cáo số này**, nên đây là điểm cộng phân tích.
- [ ] Gán nhãn router cho cả VM14K-eval (`router_vm14k_eval.jsonl`, định dạng ở `data/README.md`); so với cột độ khó của VM14K (Spearman ρ, ma trận nhầm lẫn) **và** với accuracy của B1 theo từng mức. Lưu ý: độ khó của VM14K phần lớn do GPT-4o / Gemini Flash gán, không phải nhãn độc lập.

**Đầu ra:** adapter router + `results/router_eval.json`.
**Phương án dự phòng:** nếu fine-tune lỗi, dùng trực tiếp nhãn API làm router "oracle" và ghi rõ.

### GĐ 5 — Judge và tích hợp pipeline (22–25/12) · [K]

- [x] `experts/cot.py`: prompt p_CoT (phụ lục B.2).
- [x] `judge/score.py`:
  - prompt phụ lục B.3, đầu ra JSON;
  - parse chịu lỗi (dò JSON trong văn bản, thử lại tối đa 2 lần);
  - S = 0.6·đúng + 0.2·đủ + 0.2·an toàn.
- [x] `judge/loop.py`: Algorithm 1 của bài báo, với τ = 8, T_max = 3. Chuyên gia sửa báo cáo theo góp ý.
- [x] `judge/consensus.py`:
  - (a) tổng hợp bằng LLM;
  - (b) bỏ phiếu có trọng số softmax(S).
  - Ghi cả hai đáp án vào predictions để so trong cùng một lần chạy.
- [x] `pipeline.py`:
  - chạy theo lô bằng vLLM: mỗi vòng gom mọi câu đang chờ thành một batch, vì gọi tuần tự từng câu sẽ quá chậm;
  - hỗ trợ cờ `--no-router`, `--experts cot,rag,kg`, `--no-sft`, `--consensus llm|vote`;
  - ghi log số vòng, số token, thời gian cho mỗi câu.
- [x] Chạy thử đầu đến cuối; ước lượng thời gian. *Đã chạy thẳng 1.500 câu với 1 chuyên gia (CoT) + judge: 82 phút trên laptop (đã có sẵn báo cáo CoT trong cache). Chưa chạy với RAG/KG/router.*

**Đầu ra:** pipeline đầy đủ chạy được trên VM14K-eval.

### GĐ 6 — Thực nghiệm và phân tích (24–28/12) · cả nhóm, [K] điều phối

**6a. Bảng kết quả chính** (VM14K-eval 1.000 câu; CMExam-500 đối chứng)

| Hệ thống | VM14K | CMExam-500 |
|---|---|---|
| B1 Qwen3-4B zero-shot | | |
| B2 + CoT | | |
| B3 + RAG đơn | | |
| SFT (S1+S2+S3) zero-shot | | — |
| **ViCAMEC đầy đủ** | | |
| (tham khảo) số công bố của VM14K / CAMEC | | |

Bên tiếng Trung không có SFT tiếng Trung, nên so "base + chuyên gia" với base. Đây chính là dòng "không SFT + 3 chuyên gia" trong ablation của bài báo.

**6b. Ablation** (giống Bảng 3 của bài báo, tắt router khi ablation):
- [ ] base; chỉ SFT; 3 chuyên gia không SFT; SFT + {RAG, KG}; SFT + {CoT, KG}; SFT + {CoT, RAG}; đầy đủ.
- [ ] SFT theo giai đoạn: S1 / S1+S2 / S1+S2+S3.
- [ ] Đồng thuận: LLM tổng hợp vs bỏ phiếu.
- [ ] Judge: không vòng sửa (T_max = 0) vs T_max = 3.

**6c. Hiệu quả router** (giống Bảng 4–5, nhưng đo đầy đủ hơn):
- [ ] Phân bố LOW/MEDIUM/HIGH; số chuyên gia trung bình; số vòng judge trung bình; **tổng token sinh ra và thời gian thực**; accuracy.
- [ ] Accuracy theo mức khó của VM14K × nhãn router: router có gọi thêm chuyên gia đúng ở các câu khó không?

**6d. Phân tích định tính và lỗi** [Đ] + cả nhóm
- [ ] Lấy ngẫu nhiên 80 câu hệ thống đầy đủ làm sai; mỗi người gán nhãn 20 câu theo bảng loại lỗi:
  - truy xuất sai hoặc không liên quan;
  - KG không liên kết được hoặc sai;
  - judge chấm cao một báo cáo sai;
  - đồng thuận chọn sai dù có chuyên gia đúng;
  - thiếu kiến thức;
  - đọc sai câu hỏi (phủ định "KHÔNG đúng");
  - lỗi trích đáp án.
- [ ] Đo xem điểm judge có dự đoán được đúng/sai không: AUROC của S_max so với đúng/sai. Trả lời câu hỏi "judge cùng mô hình có thiên vị không".
- [ ] Chọn 3 ví dụ cho phụ lục: 1 câu sửa thành công qua vòng judge, 1 câu chuyên gia mâu thuẫn và judge giải đúng, 1 câu thất bại. Giống Bảng 6–8 của bài báo.

**Đầu ra:** `results/*.csv` + hình (biểu đồ accuracy theo mức khó, đường accuracy–chi phí).

### GĐ 7 — Báo cáo và nộp bài (26–31/12) · [K] biên tập, mỗi người viết phần mình

- [ ] Overleaf với template ACL (acl-org/acl-style-files), chế độ `[review]` → `[final]`; **không chỉnh font, lề, giãn dòng**.
- [ ] Phân bổ khoảng 4 trang:

| Mục | Độ dài | Người viết |
|---|---|---|
| Abstract + §1 Intro (kèm đóng góp) | 0.5 trang | K |
| §2 Problem (Hình 1 + ví dụ) | 0.4 | Đ |
| §3 Related Work | 0.3 | P |
| §4 Method (khác gì CAMEC) | 0.8 | H + P |
| §5 Experimental Setup | 0.5 | Đ |
| §6 Results & Analysis | 1.3 | K + cả nhóm |
| §7 Conclusion & Future Work | 0.2 | K |

- [ ] §8 Summarization of the proposed method: bỏ phiếu có trọng số + đo chi phí thật + router đối chiếu độ khó. Viết đúng mức đã làm được.
- [ ] §9: zip code + dữ liệu đã xử lý (không kèm dữ liệu gốc nếu giấy phép cấm phân phối lại; khi đó để script tải) → Google Drive, chia sẻ "ai có link"; dán link.
- [ ] Phụ lục: prompt tiếng Việt, ví dụ dữ liệu, siêu tham số, bảng chi tiết theo chuyên khoa.
- [ ] Kiểm tra cuối (30/12): số trong báo cáo khớp `results/`; mọi bảng/hình có nguồn; references đủ (CAMEC, VM14K, ViMedAQA, ViHealthQA, Qwen3, LoRA/QLoRA, FAISS, vLLM, medical-o1, CMExam…).
- [ ] 31/12: nộp PDF. Ngày dự phòng.

## 4. Điểm cắt (nếu trễ)

| Mốc kiểm tra | Nếu chưa xong | Cắt thế nào |
|---|---|---|
| 21/12 baseline B1, B2 | Chưa có số | Giảm VM14K-eval xuống 500 câu |
| 23/12 SFT S3 | S3 chưa chạy | Dùng adapter S1+S2; báo cáo SFT 2 giai đoạn |
| 23/12 KG tiếng Việt | Độ phủ < 30% hoặc chưa dựng | Giữ KG tiếng Trung; bên Việt ghi "KG coverage" là hạn chế, ablation bỏ KG |
| 23/12 router | Fine-tune lỗi | Dùng nhãn API trực tiếp (router oracle) |
| 25/12 pipeline đầy đủ | Chưa chạy được | Bỏ vòng sửa (T_max = 0), giữ judge + đồng thuận |
| 28/12 thực nghiệm | Thiếu GPU | Ablation trên 300 câu con, bảng chính trên toàn tập |

Nguyên tắc: **có số trước, đẹp sau.** Mỗi giai đoạn xong phải có kết quả lưu trong `results/` trước khi chuyển tiếp.

## 5. Ngân sách tính toán (ước lượng, cần đo lại)

- Kaggle: khoảng 30 giờ GPU/tuần mỗi tài khoản, 4 tài khoản → khoảng 240 giờ cho 2 tuần.
- Suy luận hệ thống đầy đủ: 1.000 câu × (≤3 chuyên gia + judge) × (≤3 vòng). Với vLLM theo lô trên T4, dự kiến vài giờ cho một cấu hình. Ablation có 7–10 cấu hình → **dùng lại báo cáo chuyên gia** giữa các cấu hình khi được (lưu cache theo khóa câu–chuyên gia–adapter).
- API: dịch khoảng 2.000 mẫu S3, gán nhãn khoảng 4.000 câu router, trích bộ ba khoảng 3.000 tài liệu. Kiểm tra bảng giá hiện tại trước khi chạy; đặt giới hạn chi tiêu trên tài khoản API.

## 6. Đề xuất riêng của nhóm (cho §8 báo cáo)

1. **Bỏ phiếu có trọng số thay cho tổng hợp bằng LLM.** Với câu trắc nghiệm, "mệnh đề" ở công thức (14) của bài báo chính là đáp án được chọn. Tính trực tiếp thì tất định, không tốn lượt gọi LLM, và tránh trường hợp judge viết ra đáp án không chuyên gia nào chọn.
2. **Đo chi phí thật.** Bài báo chỉ đếm số chuyên gia (giảm 22.5%). Nhóm đo thêm token và thời gian, tính cả các vòng judge.
3. **Kiểm chứng router.** Báo cáo độ chính xác router và đối chiếu với nhãn độ khó của VM14K (phần lớn do LLM gán) và với accuracy của mô hình nền theo từng mức. Bài báo không có phần này.

## 7. Câu hỏi còn mở

- [ ] Mã đề tài `<LMxx>`. Điền vào README và báo cáo.
- [ ] MSSV và họ tên đầy đủ của Phát cho trang tên báo cáo. *(MSSV: 24122046; còn thiếu họ tên đầy đủ)*
- [x] VM14K: bản chuẩn là `AnonymouseV/VM14K`, không có split train (bản kia chỉ chia lại cùng dữ liệu).
- [ ] VM14K: giấy phép dữ liệu chưa xác nhận được (repo HF không gắn thẻ). Khi nộp Drive, chỉ kèm danh sách id + script cho tới khi rõ.
- [ ] Thầy có yêu cầu nộp kèm GitHub không, hay chỉ cần Drive?
- [ ] Câu VM14K-eval `cb7ed068f479459e835fb25420f9efcc` có phần câu hỏi chỉ là "xxcfd" (câu hỏng). Giữ hay bỏ khỏi tập đánh giá? (Kiên quyết; bỏ thì phải chạy lại mọi baseline)
- [ ] Câu VM14K-eval `f92b91f7d9974a5493df8fff7f6d76b4` là câu ngữ pháp tiếng Anh, không thuộc y khoa. Cùng câu hỏi như trên (Kiên quyết)

## 8. Nhật ký

| Ngày | Việc | Ghi chú |
|---|---|---|
| 17/12 | Lập README + kế hoạch | |
| 17/12 | Dựng khung repo, push lần đầu | Đã viết và test: trích đáp án, độ đo, MCS, điểm judge, bỏ phiếu, kiểm tra rò rỉ (18 test) |
| 22/12 | Tập đánh giá (GĐ 1a), bộ đánh giá, backend vLLM/Ollama, judge, đồng thuận, pipeline | 34 test. Đã chạy thật bằng Ollama. **Chưa chạy lần nào trên Kaggle** (notebook 01, 05) |
| 22/12 | B1, B2 (`local-q4`, 4-bit, chưa SFT) | VM14K: B1 52,6%, B2 52,0% (p=0,75). CMExam: B1 69,4%, B2 66,8% (p=0,19). CoT không hơn trả lời thẳng mà tốn khoảng 38 lần token |
| 22/12 | B2 + judge (`local-q4`) | VM14K 50,8%, CMExam 66,8%. Sửa bài: VM14K 40 câu sai→đúng, 52 câu đúng→sai (p=0,25). Judge chấp nhận 49% (VM14K) và 84% (CMExam) bài sai; AUROC 0,62 và 0,66 |
| 22/12 | Kiểm tra trích đáp án | B1: 1 câu không trích được (VM14K); B2: 0 câu, 0 bị cắt; B2 + judge: 5 câu vì sau khi sửa mô hình từ chối chọn |
| 22/12 | Báo cáo LaTeX: bản nháp các mục của Kiên, có Abstract, §6, §7 | 4 trang kể cả tài liệu tham khảo; các chỗ `\todo` còn chờ số của cả nhóm |
| 22/12 | **Trễ so với kế hoạch khoảng 3–4 ngày** | Baseline fp16, SFT, RAG/KG, router chưa có. Các điểm cắt 23/12 và 25/12 ở §4 cần xem lại |
| 22/12 | GĐ 3a RAG (Phát) | Kho vi 37.248 đoạn, zh 49.974 đoạn; Qwen3-Embedding-0.6B + FAISS FlatIP; ngữ cảnh trung bình 749 token (VM14K), 808 (CMExam). Văn bản phương án đúng có trong ngữ cảnh 10,6% / 12,1% số câu, phương án sai 7,8% / 8,0% |
| 22/12 | GĐ 3b KG (Phát) | zh: `medical.json`, 22.307 thực thể, 247.151 cạnh. vi: 11.973 thực thể, 20.821 cạnh. Liên kết được (chuỗi / thêm embedding): VM14K 80,1% / 93,4%, CMExam 64,4% / 84,0%; phương án đúng được liên kết 24% |
| 22/12 | Smoke test 20 câu (`local-q4`, Phát) | B3 (RAG) và KG-only chạy hết pipeline trên cả hai tập: 20/20 trích được đáp án, 0 bị cắt. Chưa chạy đủ 1.000/500 câu |
| 23/12 | B3 và KG-only đủ 1.000/500 câu (`local-q4`, Phát) | VM14K: B3 48,0%, KG 43,4%; CMExam: B3 64,8%, KG 62,6%. Đều thấp hơn B1 (p ≤ 0,02). RAG giúp khi tài liệu chứa đáp án (61,5% so với 51,0% của B1 trên 96 câu) và hại khi không chứa (46,8% so với 53,9%). B1/B2 chạy lại cùng ngày để kiểm định ghép cặp: 52,5/69,4 và 51,3/68,6 (B2 CMExam lệch 1,8 điểm so với 22/12 vì Ollama không tất định với câu trả lời dài) |
| 23/12 | Precision@3 truy xuất (Phát) | 50 câu VM14K: precision@3 0,14, hit@3 0,26, precision@1 0,16. Nhãn do Claude gán, chờ Phát rà lại |
| 24/12 | Đối chiếu ID trước lượt chạy 27/12 (Phát, theo `PHAN_CONG.md`) | `data/splits` giống hệt giữa `b0ff20d` và `29dba0b`. 4 tệp ngữ cảnh đủ 1.000/500 dòng, đúng thứ tự, không thiếu, thừa, trùng hay rỗng. Dự đoán B3/KG phủ đủ ID. Ngữ cảnh tạo ngày 22/12, trước lượt chạy 23/12, nên không cần chạy lại. Rà lại rò rỉ theo quy tắc của nhóm (`find_leaks`): vi 3 câu, zh 5 câu bị đánh dấu, đều chỉ chung cụm từ (≤ 1 phương án trong một tài liệu), nên giữ nguyên kho |
| 24/12 | Bảng gán nhãn precision@3 (Phát) | Bảng cũ cắt tài liệu ở 1.200 ký tự, trong khi chuyên gia thấy tới 420 token (29 dòng bị ảnh hưởng). Đã dựng lại bảng với đúng đoạn văn chuyên gia thấy, tách cột máy gán và cột người rà. Máy gán: precision@3 0,147, hit@3 0,26, precision@1 0,18 (1 nhãn đổi 0→1). Người rà: chưa có |
| 24/12 | Ví dụ lỗi RAG/KG (Phát) | `Docs/rag_kg_errors.md`. Lỗi mới: bài "Suy thận" bị gộp vào "Bệnh suy thận mạn" qua bí danh chung (4 câu B1 đúng, KG sai); 20 nút KG tiếng Việt lẫn chữ Hán (31 ngữ cảnh VM14K). Khi KG có cạnh câu hỏi–phương án (32 câu VM14K), 22 câu cạnh trỏ tới phương án sai; trong 17 câu KG sai, KG chọn đúng phương án có cạnh ở 12 câu |
