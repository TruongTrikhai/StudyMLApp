# StudyMLApp

StudyMLApp là ứng dụng học máy chạy trên máy cá nhân. Bạn có thể xem đường hồi quy thay đổi sau mỗi bước học, hoặc kéo ngưỡng phân lớp để quan sát biên quyết định. Python tính dự đoán và loss, rồi gửi kết quả qua WebSocket để giao diện React vẽ lên canvas.

## Chạy ứng dụng

Cần có Git, Node.js từ 22.12, uv và pnpm 10.32.1 hoặc Corepack. Backend dùng Python 3.11 hoặc 3.12. Lần chạy đầu cần Internet để tải các gói phụ thuộc.

```shell
git clone https://github.com/TruongTrikhai/StudyMLApp.git
cd StudyMLApp
```

**Windows · PowerShell**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\dev-local.ps1
```

**Linux hoặc macOS · Bash**

```bash
bash ./dev-local.sh
```

Script cài các phụ thuộc theo lockfile và khởi động cả hai dịch vụ. Mở [Studio trên máy của bạn](http://127.0.0.1:5173/). Giữ terminal mở trong lúc sử dụng và nhấn `Ctrl+C` trong terminal đã khởi động dịch vụ để dừng. Trên Windows, nếu Studio đã chạy, script sẽ in địa chỉ của phiên hiện tại.

## Thử hai mô hình

Trong danh mục **Linear / Logistic Regression**, chọn một bộ dữ liệu rồi bấm **Chạy mô hình**.

| Chế độ | Có thể thử gì? |
| --- | --- |
| Linear Regression | Chạy 40 bước mặc định trên 7 điểm thuộc đường `y = 2x + 1`. So đường dự đoán với đường tham chiếu, theo dõi độ dốc tiến về 2, hệ số chặn tiến về 1 và MSE tiến về 0. |
| Logistic Regression | Xem xác suất thuộc lớp 1 bên cạnh từng điểm. Kéo **Ngưỡng phân lớp** và quan sát đường biên cùng số điểm được phân lớp đúng. |

Mở **Bài học** ngay dưới biểu đồ để xem trực giác, công thức và giả mã. Bạn có thể chỉnh tốc độ học, số bước hoặc hủy phiên đang chạy.

## Phát triển và kiểm thử

Chạy các lệnh sau từ thư mục gốc của repo. Nếu dùng Corepack, thay `pnpm` bằng `corepack pnpm`.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -v
pnpm --filter studio-frontend test
pnpm --filter studio-frontend build
```

Bộ kiểm thử frontend gọi Python để tạo gói tensor và kiểm tra TypeScript giải mã đúng giá trị. Để thêm khung thuật toán mới, chạy `pnpm new-plugin ten-thuat-toan --engine=spatial-manifold`. CLI tạo metadata, bài học MDX, adapter vẽ, bộ dữ liệu mẫu và Python runner. Registry tự nhận plugin mới.

| Thư mục | Nội dung |
| --- | --- |
| `frontend/src/plugins/` | Giao diện theo thuật toán, bộ dữ liệu mẫu và bài học |
| `frontend/src/core/` | Kết nối phiên tính và giải mã tensor |
| `backend/app/runners/` | Các thuật toán tính toán bằng Python và NumPy |
| `tests/fixtures/` | Dữ liệu kiểm thử dùng chung giữa Python và TypeScript |
