# Router MCS · bàn giao cho Kiên

## Kết quả ngày 24/12/2026

[Thống kê đầy đủ và ma trận nhầm lẫn](../results/router_eval.json) ghi kết quả phân loại MCS. Đã gán 4.000 nhãn bằng Qwen3-1.7B cục bộ, gồm 1.275 LOW, 2.153 MEDIUM và 572 HIGH. Lần chấm lại trùng 90/100 mức, Cohen’s κ = 0,824. Mô hình chỉ chọn mã lý do A–D, không chọn E hoặc F. Một số mã lý do không khớp điểm thành phần. Chưa có chuyên gia y tế xác nhận nhãn.

| Mô hình trên 400 câu dev | Accuracy | Macro-F1 | Đúng trong 57 câu HIGH |
|---|---:|---:|---:|
| Luôn MEDIUM | 54,50% | 0,235 | 0 |
| Epoch 1 | 61,50% | 0,498 | 10 |
| Epoch 2 | 60,50% | 0,551 | 22 |
| **Epoch 3 được chọn** | **59,00%** | **0,567** | **32** |

Epoch 3 tăng 4,5 điểm phần trăm accuracy so với luôn MEDIUM. Đổi lại, mô hình dự đoán HIGH cho 82 câu, trong đó chỉ 32 câu được teacher gán HIGH (precision 39,0%). Có 46 câu MEDIUM chuyển thành HIGH, có thể làm tăng chi phí gọi KG. Theo ngôn ngữ, accuracy là 60,13% trên 301 câu Việt và 55,56% trên 99 câu Trung. Macro-F1 tương ứng là 0,558 và 0,561.

| Tập đánh giá của Kiên | LOW | MEDIUM | HIGH | Số chuyên gia trung bình mỗi câu |
|---|---:|---:|---:|---:|
| VM14K | 391 | 450 | 159 | 1,768 |
| CMExam | 188 | 147 | 165 | 1,954 |

Spearman ρ giữa mức router và độ khó VM14K là 0,298. Các số trên là kế hoạch gọi chuyên gia trước vòng judge. Chưa đo mức thay đổi accuracy y khoa, token hay thời gian của hệ thống đầy đủ.

Đã kiểm tra 47 test trên nhánh này và 77 test khi ghép mã Kiên b0ff20d, Huy d07324f, Phát 571a2d6. Tạo mới hai tập đánh giá bằng script của Kiên rồi nhập bảng CSV trong thư mục thử cho hai file JSONL giống từng byte với kết quả chạy trực tiếp. Nạp lại adapter cũng cho cùng dự đoán dev và hai tập đánh giá. Notebook đã kiểm tra cú pháp, chưa chạy trên Kaggle.

## Phân loại câu mới bằng adapter

Giải nén adapter vào `models/router/`. Cài `requirements-router.txt` và dự án. File đầu vào JSONL có các trường `id`, `lang`, `question`, `options` (ánh xạ chữ cái sang nội dung). Không cần đáp án. Chạy từ gốc repo.

```bash
python -m vicamec.router.infer --input data/processed/new_questions.jsonl --output data/processed/new_routes.jsonl
```

Trên máy Đăng, runtime CUDA cục bộ được tách từ wheel chính thức đã kiểm tra SHA-256 để tiết kiệm dung lượng. Trong PowerShell tại repo, dùng `$env:PYTHONPATH='models/torch-runtime;src'` và `.venv\Scripts\python` nếu muốn dùng GPU của lần chạy này. Máy khác dùng PyTorch cài theo GPU riêng.

## Dùng các dự đoán đã có

Chạy từ thư mục gốc của nhánh `feat/dang/router`, hoặc sau khi tích hợp nhánh này. Dùng môi trường đã cài dự án và các thư viện đánh giá của Kiên.

```bash
python scripts/prepare_eval.py
python -m vicamec.router.routes
```

Lệnh thứ hai đối chiếu SHA-256 của hai JSONL đánh giá và thứ tự ID với [bảng phân tuyến](../results/router). Sau đó lệnh tạo lại `data/processed/router_vm14k_eval.jsonl` và `data/processed/router_cmexam_eval.jsonl`. Lệnh này thay thế hai file router cục bộ. Mỗi dòng chỉ gồm `id` và `level`. Kiểm tra cuối gọi trực tiếp `assign_experts` của Kiên với `configs/full.yaml`.

| Mức | Chuyên gia |
|---|---|
| LOW | CoT |
| MEDIUM | CoT, RAG |
| HIGH | CoT, RAG, KG |

Trong pipeline, cần chuẩn bị thêm ngữ cảnh của Phát và adapter SFT của Huy nếu dùng SFT. Các bảng CSV chỉ lưu quyết định phân tuyến trên 1.500 câu đã chốt. Để phân loại câu mới, cần adapter thực tế. Không dùng `--resample` hay ghép kết quả theo vị trí dòng giữa các phiên bản dữ liệu.

## Tái lập lần chạy

1. Làm theo [hướng dẫn chuẩn bị dữ liệu](../data/README.md#training-pools-and-compatibility-checks), sau đó cài `requirements-router.txt` với PyTorch phù hợp GPU. Dùng Python 3.12. Lần chạy cục bộ dùng PyTorch 2.8.0+cu128, GPU RTX 3050 Laptop 6 GB và BF16.
2. Chuẩn bị Ollama cục bộ với `qwen3:1.7b` (ID đã dùng `8f68893c685c`). Lệnh gán nhãn chỉ gọi localhost. Mỗi lần chạy kiểm tra hai kho ứng viên theo SHA-256. Đổi nguồn, mô hình hoặc prompt cần tách khỏi cache cũ.
3. Chạy các lệnh sau. Nhãn lưu dần sau mỗi câu trong `data/processed/router_labels.jsonl` và `router_repeat.jsonl`. Có thể tiếp tục nếu bị ngắt giữa các câu. Tránh chạy hai tiến trình gán nhãn đồng thời.

```bash
ollama pull qwen3:1.7b
python -m vicamec.router.label
ollama stop qwen3:1.7b
python -m vicamec.router.train
python -m vicamec.router.train --adapter models/router
python -m pytest -q
```

Nếu đã có Qwen3-0.6B cục bộ, thêm `--base models/Qwen3-0.6B` vào cả hai lệnh train. Lần nạp adapter dùng lại hai file nhãn để kiểm tra dev, lưu thống kê vào `data/processed/router_reload.json`. Chỉ chạy `python -m vicamec.router.routes --export` khi muốn thay bảng phân tuyến của nhóm bằng lần chạy mới. Notebook [04_router](../notebooks/04_router.ipynb) là phương án huấn luyện trên Kaggle với nhãn đã tạo cục bộ.

## Phương pháp và giới hạn

- Lấy mẫu không hoàn lại với seed 42, gồm 3.000 câu Việt và 1.000 câu Trung. Đầu vào là câu hỏi và lựa chọn, không có đáp án, độ khó hay chuyên khoa. Nguồn Việt chỉ lấy từ kho giữ lại của Kiên.
- [Prompt song ngữ](../src/vicamec/router/label.py) dựa trên phụ lục B.1 của [CAMEC](2026.acl-long.1781.pdf), thêm ba ví dụ chấm điểm từ bài báo. Mỗi lượt chấm một câu, tắt thinking, nhiệt độ 0,35. Teacher trả bốn điểm nguyên 0–3 và một mã lý do A–F. Chuỗi giải thích tiếng Việt là diễn giải cố định theo mã. Lý do có thể không nhất quán với điểm. Chỉ bốn điểm quyết định nhãn.
- MCS = 0,30 × mơ hồ + 0,25 × độ hiếm + 0,25 × bệnh kèm + 0,20 × bất định. LOW dưới 1, MEDIUM từ 1 đến dưới 2, HIGH từ 2. Không điều chỉnh ngưỡng theo kết quả.
- Bản thử cho nhiều câu trong một lượt bị lặp điểm. Prompt không có ví dụ cũng thiên mạnh về LOW. Loại bỏ toàn bộ nhãn thử, chấm lại với một prompt cố định. Để tránh dùng các câu đã xem khi chọn prompt trong dev, giữ 367 câu đầu và 25 câu dài nhất theo số ký tự trong train. Tách 400 câu dev từ phần còn lại, phân tầng theo ngôn ngữ và mức MCS. File `router_membership.jsonl` ghi lại phân chia.
- [Qwen3-0.6B](../configs/router.yaml) học phân loại ba lớp với LoRA rank 8, alpha 16, dropout 0,05 trên q_proj và v_proj, đồng thời học lớp phân loại. Giới hạn 512 token, batch 4, tích lũy 4 bước, AdamW 1e-4, 3 epoch. Cross-entropy dùng trọng số √(N / (3 × số mẫu lớp)) từ train. Chọn checkpoint theo macro-F1 dev. Đây là chỉ số chọn mô hình trên nhãn máy, không phải độ chính xác trả lời y khoa hay kết quả trên tập kiểm thử độc lập.
- Gán lại 100 câu cùng teacher với thứ tự và seed khác. Cohen’s κ đo độ lặp lại của teacher. Ma trận dev có hàng là nhãn máy và cột là dự đoán. Ma trận VM14K đối chiếu thứ tự Easy, Medium, Challenging, Hard với LOW, MEDIUM, HIGH, theo [khung độ khó VM14K](https://arxiv.org/html/2506.01305v1). Chỉ có 7 câu Hard. Không suy diễn quan hệ nhân quả từ Spearman.
- Độ chính xác B1 theo mức cần dự đoán từng câu. Checkout hiện chỉ có số tổng hợp B1. Trên máy có file gốc VM14K, chạy lệnh sau để kiểm tra ID và đáp án rồi tính kết quả theo nhóm.

```bash
python -m vicamec.router.routes --b1 results/local-q4/vm14k_eval/b1_zeroshot/predictions.jsonl
```
