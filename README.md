# StudyMLApp

StudyMLApp là ứng dụng học máy chạy trên máy cá nhân. Bạn có thể xem đường hồi quy thay đổi sau mỗi bước học, kéo ngưỡng phân lớp để quan sát biên quyết định hoặc lần theo các nhánh của cây CART. Python huấn luyện mô hình và gửi kết quả qua WebSocket để giao diện React hiển thị.

## Cài tất cả thư viện sau khi clone

Máy cần có Git, Node.js từ 22.12 (kèm npm) và uv. Lần cài đầu cần Internet. uv sẽ tìm Python 3.11 hoặc 3.12 phù hợp và có thể tải Python nếu máy còn thiếu. [Tải Node.js](https://nodejs.org/en/download) · [Hướng dẫn cài uv](https://docs.astral.sh/uv/getting-started/installation/)

```shell
git clone https://github.com/TruongTrikhai/StudyMLApp.git
cd StudyMLApp
```

Từ thư mục `StudyMLApp`, chạy **một lệnh** trên Windows, macOS hoặc Linux để cài thư viện cho cả frontend và backend.

```shell
node --run setup
```

Lệnh dùng pnpm theo phiên bản của dự án để cài các gói JavaScript từ `pnpm-lock.yaml`. uv tạo môi trường Python tại `backend/.venv` và cài các gói từ `backend/uv.lock`. Bạn có thể chạy lại lệnh này sau khi kéo mã mới.

## Chạy ứng dụng

Từ cùng thư mục, chọn lệnh phù hợp với hệ điều hành.

**Windows · PowerShell**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\dev-local.ps1
```

**Linux hoặc macOS · Bash**

```bash
bash ./dev-local.sh
```

Mở [Studio trên máy của bạn](http://127.0.0.1:5173/). Trên Windows, lệnh trên nhận diện frontend ở cổng 5173 và backend ở cổng 8000. Nếu một dịch vụ của Studio đã chạy, lệnh dùng lại dịch vụ đó rồi cài phụ thuộc và khởi động phần còn thiếu. Nếu cả hai đã sẵn sàng, lệnh in địa chỉ để mở. Giữ terminal đã khởi động dịch vụ mở trong lúc sử dụng. Nhấn `Ctrl+C` để dừng các dịch vụ do terminal đó khởi động.

## Thử các mô hình

Để kiểm tra PyTorch, mở **Môi trường cục bộ → Thiết bị và lớp PyTorch** và bấm **Kiểm tra PyTorch**. Studio chạy hai điểm `(2, 1)` và `(−1, 3)` qua một mạng nhỏ. Kết quả hiển thị phiên bản PyTorch, thiết bị của tensor đầu ra và ba lớp theo thứ tự thực thi. Mỗi lớp được gọi một lần. Kích thước lần lượt là `2 × 3` (hidden), `2 × 3` (relu) và `2 × 1` (output).

Runner tự chọn CUDA khi PyTorch dùng được GPU NVIDIA, tiếp đến MPS trên máy Mac hỗ trợ Metal, rồi CPU. Lệnh `node --run setup` ở trên đã bao gồm PyTorch. Trên Windows x64 và Linux x86-64, lần cài đầu tải bản CUDA 12.8 dung lượng vài GB. [Hướng dẫn PyTorch với uv](https://docs.astral.sh/uv/guides/integration/pytorch/)

Trên Mac Intel, lệnh cài chọn PyTorch 2.2.2 và NumPy 1.26. Trên Mac dùng Apple Silicon, bản PyTorch trong tệp khóa yêu cầu macOS 14 trở lên.

Chọn một thuật toán trong danh mục, chọn chế độ rồi bấm **Chạy mô hình**.

| Chế độ | Có thể thử gì? |
| --- | --- |
| Linear Regression | Chạy 40 bước mặc định trên 7 điểm thuộc đường `y = 2x + 1`. So đường dự đoán với đường tham chiếu, theo dõi độ dốc tiến về 2, hệ số chặn tiến về 1 và MSE tiến về 0. |
| Logistic Regression | Xem xác suất thuộc lớp 1 bên cạnh từng điểm. Kéo **Ngưỡng phân lớp** và quan sát đường biên cùng số điểm được phân lớp đúng. |
| Support Vector Machine (SVM) | So sánh kernel tuyến tính và RBF trên cùng bộ điểm hai vầng trăng. Vòng bao đánh dấu vectơ hỗ trợ. Thả slider **Gamma (γ)** ở chế độ RBF để tính lại biên và hai lề. Chọn **3D** để xoay mặt điểm quyết định bằng chuột. |
| Decision Tree (CART) | Theo các nhánh **Đúng** và **Sai** để đọc lớp dự đoán ở lá. Trên bộ 12 điểm, chọn **Nút 2** để xem điều kiện `x₂ ≤ 1` và 6 mẫu đi qua. Chọn **Lá 4** để xem dự đoán lớp 2 và 2 mẫu đi tới lá. |
| K-Means | Đổi **Số cụm (K)**, nhập **Seed khởi tạo** hoặc kéo trên hình để thêm điểm. Mở **Toán học** hay **Giả mã** để xem cách mô hình gán điểm và tính tâm mới. |
| PCA | Chọn điểm trong cảnh 3D và mở **Toán học** để theo dõi phép định tâm, phép chiếu và tỷ lệ phương sai. So sánh hai bộ 8 điểm để thấy khi nào mặt phẳng PC1–PC2 giữ lại 99,2% hoặc 80% phương sai. |

Trong **Decision Tree (CART)**, chọn **12 điểm · 3 lớp** rồi giảm **Độ sâu tối đa** từ 2 xuống 1. Vùng phía trên bên phải nhập vào vùng dự đoán lớp 1. Hai chấm lớp 2 vẫn giữ màu theo nhãn thật, nên số điểm đúng giảm từ 12/12 xuống 10/12. Bấm **3D** trong **Vùng quyết định** rồi kéo để xoay và xem phạm vi của từng mặt cắt.

Ở độ sâu 2, bấm điểm **(3, 2)** trong cảnh 2D hoặc 3D. Cây tô đường **Nút gốc 0 → Nút 2 → Lá 4**, dự đoán lớp 2. Bấm **Nút 2** trên đường đi để tô vùng `x₁ > 0`. Thẻ **Toán học** hiển thị 4 mẫu lớp 1 và 2 mẫu lớp 2, Gini xấp xỉ 0,444. Hai số Gini của các nút con trong phép tính có thể bấm để xem từng vùng. Thẻ **Giả mã** tô nhánh sang phải vì điểm có `x₂ = 2` lớn hơn ngưỡng 1.

Để so sánh hai dạng cây, đổi **Chế độ / bộ dữ liệu** rồi bấm **Chạy mô hình**.

- **16 điểm · Nhiều lần chia** tạo 4 vùng ở độ sâu 3. Bấm `(-3, -3)` và `(3, 3)` để thấy hai điểm đến lá 1 và lá 6. Hai vùng cùng màu vì cả hai lá dự đoán lớp 0.
- **6 điểm · Một lớp** tạo một vùng duy nhất. Bấm bất kỳ điểm nào để thấy đường đi chỉ gồm lá 0, dự đoán lớp 7 và Gini bằng 0 trong thẻ **Toán học**.

Trong **Bài học**, chọn **Toán học** sau khi chạy mô hình. Bấm vào `w` hoặc `b` để thấy độ dốc hoặc giao điểm trên đường hồi quy. Với SVM, chọn một trong hai lề `f = −1`, `f = +1` để tô đường tương ứng. Ở góc nhìn 3D, camera hướng về lề đã chọn. Bấm lại ký hiệu để bỏ chọn.

Trong thẻ **Giả mã**, dòng được tô và số bước đi theo cảnh đang xem, kể cả lúc tua lùi. Ở hồi quy, bước 0 ghi trạng thái khởi tạo và mỗi bước sau ghi kết quả một lần cập nhật gradient. SVM trả về một kết quả cho mỗi lần khớp mô hình.

### Phát lại từng bước học

Trong **Linear / Logistic Regression**, bấm **Tạm dừng** để giữ nguyên cảnh. Dùng **Lùi 1 bước**, **Tiến 1 bước** hoặc kéo thanh **Lịch sử bước học** để xem lại dự đoán và loss của bước đã chọn. Nút **Phát** tiếp tục từ đó với tốc độ từ 0,25× đến 4×. **Chạy lại từ bước 0** mở phiên mới với các tham số hiện tại và dừng ở bước đầu.

Để thử giới hạn bộ đệm, chọn **Linear Regression · 1.200 điểm**, đặt **Số bước học** thành 70 và bấm **Chạy mô hình** khi nút sẵn sàng. Sau bước 70, bạn có thể tua trong khoảng 7–70. Vùng 0–6 chuyển sang màu xám có sọc. Python giữ 64 bước nặng gần nhất và trả lại dữ liệu gốc khi tua. Với bộ dữ liệu nhỏ, trình duyệt giữ tối đa 500 bước nhẹ và tua trực tiếp.

## Phát triển và kiểm thử

Chạy các lệnh sau từ thư mục gốc của repo. Nếu dùng Corepack, thay `pnpm` bằng `corepack pnpm`.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -v
pnpm --filter studio-frontend test
pnpm --filter studio-frontend build
```

Để chạy lại bài nghiệm thu trên trình duyệt, khởi động Studio như hướng dẫn ở trên và mở terminal thứ hai trong thư mục dự án. Cài Chromium ở lần đầu, rồi chạy bài kiểm thử.

```shell
pnpm --filter studio-frontend exec playwright install chromium --only-shell
pnpm --filter studio-frontend test:e2e
```

Bài nghiệm thu chạy hai chế độ hồi quy và hai kernel SVM, chuyển từ RBF đang tính sang hồi quy, tua đến ranh giới bộ đệm rồi kiểm tra cảnh và giả mã khi chạy lại từ bước 0.
Bài nghiệm thu CART kiểm tra điều kiện chia, nhãn lá và số mẫu tại từng nút. Khi đổi độ sâu, bài thử đối chiếu vùng màu tại vị trí cả 12 điểm với dự đoán mong đợi và kiểm tra cả hai góc nhìn.

Bộ kiểm thử frontend gọi Python để tạo gói tensor và kiểm tra TypeScript giải mã đúng giá trị. Để thêm khung thuật toán mới, chạy `pnpm new-plugin ten-thuat-toan --engine=spatial-manifold`. CLI tạo metadata, bài học MDX, adapter vẽ, bộ dữ liệu mẫu và Python runner. Registry tự nhận plugin mới.

### Nghiệm thu 5 mục Engine 1

Khi Studio đang chạy và Chromium đã được cài, mở terminal ở thư mục gốc và chạy bộ nghiệm thu riêng cho Engine 1.

```shell
pnpm --filter studio-frontend test:engine1
```

Bài thử mở một tab Studio, lần lượt chọn năm mục trong danh mục và chạy cả hai chế độ của mục hồi quy. Bạn có thể làm lại các thao tác sau trên giao diện.

| Mục | Thao tác trên cảnh và bài học | Kết quả đối chiếu |
| --- | --- | --- |
| Linear / Logistic Regression | Với Linear, chọn **Toán học → Độ dốc w** để hiện tam giác độ dốc. Với Logistic, mở **Giả mã** rồi kéo lịch sử về bước 0. | Linear ở bước 40 có w = 2 và b = 1. Logistic từ 10/10 điểm đúng về 5/10 khi mọi xác suất bằng 0,5. Dòng khởi tạo sáng lên và log loss là 0,6931. |
| SVM | Chọn bộ **SVM RBF · hai vầng trăng**, chuyển sang **3D**, rồi bấm công thức **f = 0** trong **Toán học**. Mở **Giả mã** để xem bước vẽ biên và hai lề. | Phân lớp đúng 36/36 điểm. Cảnh 3D làm nổi đường biên đã chọn. |
| CART | Trên bộ 12 điểm mặc định, bấm điểm (3; 2) rồi mở **Giả mã**. | Đường đi là nút 0 → nút 2 → lá 4. Dòng trả về lớp 2 sáng lên. |
| K-Means | Giữ K = 2 và seed 35. Từ vòng cuối, lùi về vòng 1 rồi chọn **Giả mã → Cập nhật tâm**. | SSE ở vòng 2 là 22, ở vòng 1 là 37. Cảnh khoanh bốn điểm đã dùng để tính tâm C1. |
| PCA | Chọn bộ **Phân tán theo ba hướng**, chiếu điểm 1 đến 100%, rồi chọn **Giả mã → Tỷ lệ phương sai**. | Điểm (−28; −1; −7) đến (−18; −6; −17), cách mặt phẳng 0. PC1 và PC2 giữ 51,2% + 28,8% = 80% phương sai. |

Một ca riêng chạy lại PCA và kiểm tra cảnh, số liệu cùng dòng giả mã của phiên cũ đã được dọn trước khi kết quả mới xuất hiện.

### Đối chiếu một vòng K-Means

Studio bắt đầu với 6 điểm, K = 2 và seed 35. K nhận giá trị từ 1 đến số điểm hiện có. Seed là số nguyên từ 0 đến 4.294.967.295. Bấm trên hình để thêm một điểm, hoặc kéo rồi thả để thêm một nét gồm nhiều điểm. Có thể dùng Tab để chọn vùng vẽ, di chuyển bằng phím mũi tên và nhấn Enter để thêm điểm. Studio tự chạy lại với bộ dữ liệu mới và nhận tối đa 5.000 điểm. **Chạy lại từ bước 0** giữ nguyên dữ liệu, K và seed đang chọn.

Bấm **Chạy lại từ bước 0**, chọn tốc độ **0,5×** rồi bấm **Tiến 1 bước**. Khi hai tâm di chuyển, nền Voronoi cho biết tâm gần nhất tại mỗi vị trí. Điểm `(3, 0)` đổi từ màu của C1 sang màu của C0 khi ranh giới đi qua nó. Ở vòng 1, biên là đường thẳng đứng `x = 4,5`, nằm giữa hai tâm `(0, 0)` và `(9, 0)`. Bảng dưới hình ghi kết quả của vòng đã chọn.

Bấm **Lùi 1 bước** để xem chuyển động ngược. Sau khi chạy hết, có thể kéo **Lịch sử bước học** về 0 để khôi phục đồng thời vị trí hai tâm, màu của sáu điểm và vùng Voronoi ban đầu.

Với bộ mặc định, ở bước khởi tạo tâm cụm 0 là `(0, -1)` và tâm cụm 1 là `(3, 0)`. Hai điểm đầu thuộc cụm 0, bốn điểm còn lại thuộc cụm 1. Ở vòng 1, mở **Toán học** và xét điểm số 3. Chọn **Cập nhật tâm** để thấy bốn điểm từng thuộc C1 cho tâm mới `(36/4, 0/4) = (9, 0)`. Chọn **Gán cụm** để thấy điểm `(3, 0)` cách tâm C0 mới `(0, 0)` đúng 3 đơn vị, với bình phương khoảng cách bằng 9. Chuyển sang **Giả mã** để thấy dòng tương ứng. Tổng SSE của cả sáu điểm ở vòng này là `1 + 1 + 9 + 0 + 13 + 13 = 37`.

| Bước | Tâm cụm 0 | Tâm cụm 1 | Nhãn theo thứ tự điểm | SSE |
| --- | --- | --- | --- | ---: |
| Khởi tạo | (0, -1) | (3, 0) | 0, 0, 1, 1, 1, 1 | 210 |
| Vòng 1 | (0, 0) | (9, 0) | 0, 0, 0, 1, 1, 1 | 37 |
| Vòng 2 | (1, 0) | (11, 0) | 0, 0, 0, 1, 1, 1 | 22 |

Mỗi bước gửi tâm `f32[K,2]` trong tensor 1, nhãn cụm đánh số từ 0 theo thứ tự đầu vào `f32[N]` trong tensor 2 và SSE `f32[1]` trong tensor 3. Bài học gửi thêm `params.trace = "assignments"` để nhận tensor 4 từ vòng 1. Tensor này chứa nhãn của vòng trước, dùng để tính các tâm hiện tại. Runner dừng khi nhãn giữ nguyên sau một vòng hoặc đạt `max_iter`. [Lệnh START với bộ 6 điểm và seed cố định](./tests/fixtures/k-means-2d.json)

### Nghiệm thu K-Means

Trong **Chế độ / bộ dữ liệu**, chọn bộ điểm rồi làm theo bảng. Có thể đối chiếu màu các điểm và vị trí các vòng tròn trên hình với bảng **Tâm và nhãn cụm**.

| Trường hợp | Thao tác trong Studio | Kết quả ở bước cuối |
| --- | --- | --- |
| Lặp lại cùng seed | Chọn **Bộ điểm K-Means 2D**, giữ K = 2 và seed 35. Bấm **Chạy mô hình** hai lần, chờ mỗi lần hoàn thành. | Hai phiên cho cùng tâm, nhãn và SSE ở cả ba bước. Vòng 2 có tâm (1, 0) và (11, 0), SSE = 22. |
| Một cụm | Trên cùng bộ điểm, kéo **Số cụm (K)** xuống 1. | Cả sáu điểm thuộc C0. Vòng 1 có tâm (6, 0), SSE = 172 và một vùng Voronoi phủ toàn mặt phẳng đang vẽ. |
| Cụm mất hết điểm | Chọn **6 điểm · Cụm C2 rỗng**, bấm **Chạy mô hình** rồi tua qua các vòng. | Khi khởi tạo, C2 chứa (4, 0) và (4, 4). Ở vòng 1, C2 chuyển đến (4, 2) rồi cả hai điểm được gán sang cụm khác. Ở vòng 2, tâm C2 vẫn ở (4, 2), vùng của nó không chứa điểm dữ liệu và SSE toàn bộ mô hình bằng 26/3 ≈ 8,666667. |

### Đối chiếu PCA trên 8 điểm 3D

Hai bộ mẫu có cùng trung bình `(4; −2; 3)` và các trục chính cùng phương. PC1 song song với vectơ `(2; 2; 1)`. Nếu đảo chiều một trục, cột tọa độ chiếu tương ứng cũng đổi dấu. Trong **Chế độ / bộ dữ liệu**, chọn từng bộ rồi bấm **Chạy mô hình**. [Bộ một hướng biến thiên chính](./tests/fixtures/pca-3d.json) · [Bộ phân tán theo ba hướng](./tests/fixtures/pca-volume.json)

| Bộ 8 điểm | PC1 | PC2 | Giữ lại trên mặt phẳng | Bỏ theo PC3 |
| --- | ---: | ---: | ---: | ---: |
| Một hướng biến thiên chính | 96% | 3,2% | 99,2% | 0,8% |
| Phân tán theo ba hướng | 51,2% | 28,8% | 80% | 20% |

Trong **Toán học**, chọn **Định tâm** rồi bấm một điểm để xem vectơ từ μ đến điểm gốc. Chọn **Phép chiếu** để xem tọa độ 2D của điểm và vị trí hình chiếu trong không gian 3D. Chọn **Tỷ lệ phương sai** để xem các đoạn vuông góc từ cả tám điểm đến mặt phẳng. Tổng bình phương độ dài các đoạn này chia cho 7 là phương sai bị bỏ theo PC3. Thẻ **Giả mã** đánh dấu dòng tương ứng với phép tính đang chọn.

Trong cảnh **Mặt phẳng chiếu PC1–PC2**, ba mũi tên xuất phát từ trung bình mẫu. Bấm một chấm hoặc chọn **Điểm đang xét**. Chấm cam đánh dấu vị trí hiện tại của điểm, vòng tím đánh dấu hình chiếu của nó. Kéo trên cảnh để xoay, cuộn để thu phóng.

Kéo **Tiến độ chiếu** từ 0% đến 100% hoặc bấm **Phát phép chiếu** để xem cả đám mây di chuyển vuông góc tới mặt phẳng. Bạn có thể tạm dừng, kéo ngược hoặc dùng phím Home và End khi thanh kéo đang được chọn. Với **Điểm 1** của bộ **Một hướng biến thiên chính**, hãy đối chiếu ba vị trí trong hệ trục x, y, z.

| Tiến độ | Vị trí hiện tại | Khoảng cách còn lại |
| --- | --- | --- |
| 0% | `(0; −4,5; −2)` | 1,5 |
| 50% | `(−0,5; −4,25; −1,5)` | 0,75 |
| 100% | `(−1; −4; −1)` | 0 |

Runner gửi một frame ở bước 0, gồm năm tensor `f32` theo thứ tự sau.

| ID | Kích thước | Giá trị |
| --- | --- | --- |
| 1 | `[3]` | Trung bình theo x, y, z |
| 2 | `[3,3]` | Mỗi hàng là một vectơ đơn vị theo thứ tự PC1, PC2, PC3 |
| 3 | `[3]` | Phương sai mẫu trên mỗi trục, tính với mẫu số N − 1 |
| 4 | `[3]` | Tỷ lệ phương sai của mỗi trục, từ 0 đến 1. Cả ba bằng 0 khi mọi điểm trùng nhau. |
| 5 | `[N,3]` | Tọa độ theo PC1, PC2, PC3 sau khi định tâm, giữ thứ tự điểm đầu vào |

Để đối chiếu với scikit-learn trên cả hai bộ mẫu và một đám mây ngẫu nhiên có seed cố định, chạy từ thư mục dự án.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -p test_pca.py -v
```

### Kiểm tra cây phân loại CART

Runner Python `cart` dùng tiêu chí Gini của scikit-learn. Gửi [lệnh START mẫu](./tests/fixtures/cart-2d.json) qua WebSocket `mlviz.v2` để chạy 12 điểm thuộc ba lớp. Mỗi điểm có dạng `[x₁, x₂, nhãn]`. Tham số `max_depth` giới hạn độ sâu của cây. Có thể bỏ qua để cây phát triển đến khi hết phép chia hợp lệ.

Runner gửi một frame ở bước 0. Mỗi hàng ứng với một nút, gốc là hàng 0.

| Tensor | Dữ liệu |
| --- | --- |
| 1 · `f32[N,5]` | Năm cột lần lượt là chỉ số đặc trưng (0 hoặc 1 ở nút chia), nút trái, nút phải, nhãn dự đoán và số mẫu. Hai nút con bằng −1 đánh dấu lá. Nhãn nguyên từ −2²⁴ đến 2²⁴ được lưu chính xác. |
| 2 · `u8[N,8]` | Tám byte mỗi nút lưu ngưỡng float64 little-endian gốc của scikit-learn. Chỉ đọc ngưỡng tại nút chia. |

Để dò cây trong JavaScript, so sánh `Math.fround(x[feature]) <= threshold` và đi sang trái nếu đúng. Với bộ mẫu, điểm `(3, 2)` đi từ nút 0 qua nút 2 tới lá 4, dự đoán lớp 2. Lệnh sau đối chiếu đường đi, lá và nhãn với scikit-learn.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -p test_cart.py -v
```

| Thư mục | Nội dung |
| --- | --- |
| `frontend/src/plugins/` | Giao diện theo thuật toán, bộ dữ liệu mẫu và bài học |
| `frontend/src/core/` | Kết nối phiên tính và giải mã tensor |
| `backend/app/runners/` | Các thuật toán tính toán bằng Python và NumPy |
| `tests/fixtures/` | Dữ liệu kiểm thử dùng chung giữa Python và TypeScript |
