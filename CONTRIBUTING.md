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
| `feat/` | Phát triển thuật toán hoặc tính năng mới | `feat/huy/claim-extraction`, `feat/phat/retrieval` |
| `fix/` | Sửa lỗi logic hoặc thuật toán | `fix/kien/triple-parse` |
| `docs/` | Viết báo cáo, cập nhật README | `docs/dang/problem-section` |
| `perf/` | Tối ưu thời gian chạy hoặc bộ nhớ | `perf/phat/bm25-batch` |
| `test/` | Viết bộ test hoặc script benchmark | `test/dang/answer-extraction` |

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
- **scope** (nên có): module chịu tác động, ví dụ `data`, `retrieval`, `extraction`, `graph`, `summary`, `eval`, `pipeline`, `report`.
- **mô tả**: dưới 72 ký tự, dùng thể mệnh lệnh hoặc mô tả trực tiếp hành động.

Ví dụ: `feat(retrieval): fuse BM25 and dense rankings with RRF`

- **Atomic commit:** mỗi commit chỉ giải quyết đúng một vấn đề nhỏ.
- **Không commit code lỗi:** chạy `python -m pytest` trước khi commit.
- Không commit `.env`, khóa API, dữ liệu gốc hay file mô hình.

## 3. Quy trình cho mỗi nhiệm vụ

```bash
# 1. Đồng bộ main mới nhất
git checkout main
git pull origin main

# 2. Tạo nhánh
git checkout -b feat/phat/retrieval

# 3. Code, rồi commit từng phần nhỏ
git status
git add src/claims/retrieval.py
git commit -m "feat(retrieval): retrieve 3 passages from each corpus"

# 4. Cập nhật theo main trước khi nộp; nếu có conflict thì sửa trên máy mình rồi commit
git fetch origin
git merge origin/main

# 5. Đẩy nhánh lên GitHub
git push -u origin feat/phat/retrieval
```

6. Trên GitHub chọn **New Pull Request**: base là `main`, compare là nhánh của mình. Mô tả đã làm gì và kiểm tra
   thế nào, rồi chọn người rà soát ở mục **Reviewers**.
