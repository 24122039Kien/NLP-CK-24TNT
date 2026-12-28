# Quy tắc làm việc với Git

Nhánh `main` chứa khuôn mẫu có sẵn. Mỗi thành viên pull về, làm phần của mình trên **nhánh riêng**, rồi mở
Pull Request vào `main`. Được thêm hoặc sửa các file, thư mục liên quan khi cần. Không push thẳng lên `main`.

> Cách commit của từng thành viên cũng được tính vào đánh giá.

## 1. Tên nhánh

```
<loại-nhánh>/<tên-thành-viên>/<tên-tính-năng>
```

| Tiền tố | Dùng khi | Ví dụ |
|---|---|---|
| `feat/` | Phát triển thuật toán hoặc tính năng mới | `feat/huy/sft-lora`, `feat/phat/rag-index` |
| `fix/` | Sửa lỗi logic hoặc thuật toán | `fix/kien/judge-parse` |
| `docs/` | Viết báo cáo, cập nhật README | `docs/dang/problem-section` |
| `perf/` | Tối ưu thời gian chạy hoặc bộ nhớ | `perf/phat/faiss-batch` |
| `test/` | Viết bộ test hoặc script benchmark | `test/dang/router-labels` |

## 2. Commit message

```
<type>(<scope>): <mô tả ngắn gọn hành động đã làm>
```

- **type** (bắt buộc):
  - `feat`: thêm tính năng, thuật toán mới;
  - `fix`: sửa lỗi;
  - `refactor`: viết lại code cho sạch hơn mà không đổi logic hay thêm tính năng;
  - `perf`: tối ưu hiệu năng;
  - `docs`: tài liệu, docstring, file Markdown, báo cáo;
  - `test`: thêm test case;
  - `chore`: cấu hình môi trường, thư viện trong `requirements.txt`.
- **scope** (nên có): module chịu tác động, ví dụ `data`, `sft`, `rag`, `kg`, `router`, `judge`, `eval`, `pipeline`, `report`.
- **mô tả**: dưới 72 ký tự, dùng thể mệnh lệnh hoặc mô tả trực tiếp hành động.

Ví dụ: `feat(rag): build FAISS index from ViMedAQA`

- **Atomic commit:** mỗi commit chỉ giải quyết đúng một vấn đề nhỏ.
- **Không commit code lỗi:** chạy `python -m pytest` trước khi commit.
- Không commit `.env`, khóa API, dữ liệu gốc hay file mô hình.

## 3. Quy trình cho mỗi nhiệm vụ

```bash
# 1. Đồng bộ main mới nhất
git checkout main
git pull origin main

# 2. Tạo nhánh
git checkout -b feat/phat/rag-index

# 3. Code, rồi commit từng phần nhỏ
git status
git add src/vicamec/experts/rag.py
git commit -m "feat(rag): retrieve top-3 documents for a question"

# 4. Cập nhật theo main trước khi nộp; nếu có conflict thì sửa trên máy mình rồi commit
git fetch origin
git merge origin/main

# 5. Đẩy nhánh lên GitHub
git push -u origin feat/phat/rag-index
```

6. Trên GitHub chọn **New Pull Request**: base là `main`, compare là nhánh của mình. Mô tả đã làm gì và kiểm tra
   thế nào, rồi chọn người rà soát ở mục **Reviewers**.
