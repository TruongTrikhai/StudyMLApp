# 7. Cây quyết định và phân cụm

## Cây quyết định (CART)

### Bài toán

Phân loại bằng một chuỗi câu hỏi có hoặc không, giống trò chơi đoán đồ vật.
Ví dụ: "x₁ có nhỏ hơn hoặc bằng 0 không?"

### Ý tưởng: chọn câu hỏi làm nhóm bớt lộn xộn nhất

**Gini** đo độ lộn xộn của một nhóm.

- Nhóm chỉ có một lớp: Gini = 0.
- Càng trộn lẫn, Gini càng lớn.

Công thức là 1 trừ đi tổng bình phương tỉ lệ của từng lớp.

### Ví dụ số

Bộ mẫu 12 điểm có 6 điểm lớp 0, 4 điểm lớp 1 và 2 điểm lớp 2.

| Nút | Số điểm theo lớp | Tính Gini | Gini |
| --- | --- | --- | ---: |
| Gốc | 6, 4, 2 | 1 − (6/12)² − (4/12)² − (2/12)² | 0.611 |
| Lá 1, bên trái | 6, 0, 0 | 1 − 1² | 0 |
| Nút 2, bên phải | 0, 4, 2 | 1 − (4/6)² − (2/6)² | 0.444 |

Câu hỏi ở gốc là `x₁ ≤ 0`.
Độ lộn xộn sau khi chia là trung bình có trọng số: (6/12) × 0 + (6/12) × 0.444 = 0.222.
Vậy Gini giảm 0.611 − 0.222 = 0.389.
CART thử các cách chia và lấy cách giảm nhiều nhất.

Điểm `(3, 2)` đi như sau: `x₁ = 3 > 0` nên sang phải; `x₂ = 2 > 1` nên lại sang phải; tới lá 4, dự đoán lớp 2.

### Cây và bản đồ là một

![Cây CART và vùng quyết định](images/cart.png)

Mỗi câu hỏi là một nhát cắt thẳng đứng hoặc nằm ngang.
Mỗi lá là một hình chữ nhật.
Bấm vào nút trên cây thì vùng tương ứng sáng lên, và ngược lại.

Giảm **Maximum depth** từ 2 xuống 1 thì vùng góc trên bên phải nhập vào vùng lớp 1.
Số điểm đúng giảm từ 12/12 còn 10/12.

### Chi tiết code

Python chỉ gửi bảng các nút.
Trình duyệt tự suy ra các hình chữ nhật, đường đi, số điểm từng lớp và Gini.

scikit-learn đổi tọa độ về số 32 bit trước khi so với ngưỡng 64 bit.
Trình duyệt phải làm y hệt bằng `Math.fround`, nếu không một điểm nằm sát ngưỡng có thể rẽ nhầm nhánh.
[Bài 3](03-giao-thuc-nhi-phan.md) có ví dụ bằng số.

Xem [cart.py](../backend/app/runners/cart.py) và [regions.ts](../frontend/src/plugins/cart/regions.ts).

## XGBoost

### Bài toán

Một cây nông thì đoán kém.
Làm sao ghép nhiều cây kém thành một mô hình tốt?

### Ý tưởng: mỗi cây sửa lỗi của các cây trước

1. Bắt đầu bằng cách đoán giá trị trung bình cho mọi điểm.
2. Tính **phần dư**: giá trị thật trừ giá trị đoán.
3. Dựng một cây nhỏ để đoán phần dư.
4. Cộng một phần kết quả của cây vào dự đoán.
5. Lặp lại từ bước 2.

### Ví dụ số: theo dõi điểm P5

Bộ mẫu bậc thang có 8 điểm.
P5 có `x = 4`, giá trị thật là 7.
Learning rate `η = 0.5`.

- **Bước 0.** Trung bình của mọi giá trị là 5. P5 được đoán là 5.
- **Cây 1.** Cắt tại `x = 4`. Bên phải có P5 đến P8, với phần dư 2, 2, 4, 4, tổng là 12.
- Giá trị của lá: `0.5 × 12 / (4 + 1) = 1.2`. Dự đoán mới: 5 + 1.2 = **6.2**.
- **Cây 2.** Phần dư còn 0.8, 0.8, 2.8, 2.8, tổng là 7.2. Giá trị lá: `0.5 × 7.2 / 5 = 0.72`. Dự đoán mới: **6.92**.

Số 1 cộng vào mẫu là mức phạt L2, tham số `lambda = 1`.
Nó kéo giá trị lá về gần 0, nhất là khi lá có ít điểm.

![XGBoost sau 6 cây](images/xgboost.png)

RMSE trên tập train giảm dần: 3.162, 2.059, 1.472, 1.150, 0.813, 0.627, 0.451.

### Điều dễ bất ngờ: tổng thể tốt hơn, một điểm lại tệ hơn

Trong bộ mẫu "A peak between two valleys", hãy chọn điểm `x = 1`, giá trị thật là 1.

- Sau cây 1: đoán 3.0, sai 2.0.
- Sau cây 2: đoán 3.361, sai 2.361.

RMSE chung vẫn giảm, từ 2.734 xuống 2.398.
Cây 2 cắt tại `x = 8` để sửa hai điểm bên phải.
Mọi điểm còn lại, kể cả `x = 1`, phải nhận chung một lượng cộng thêm.

### Cách project làm

Runner dùng thư viện XGBoost thật, mỗi vòng thêm một cây có độ sâu 1.
Sau mỗi cây, nó đọc lại cây vừa tạo để lấy điểm cắt và giá trị lá.

Có một cái bẫy: giá trị lá trong bản xuất JSON **đã nhân sẵn** `η`.
Nhân thêm lần nữa sẽ sai.
Có test riêng cho chi tiết này.

Xem [xgboost.py](../backend/app/runners/xgboost.py).

## K-Means

### Bài toán

Chia các điểm thành K nhóm mà không có nhãn cho trước.

### Ý tưởng: hai việc lặp đi lặp lại

1. **Gán.** Mỗi điểm chọn tâm gần nhất.
2. **Cập nhật.** Mỗi tâm dời về trung bình các điểm của nó.

Dừng khi không điểm nào đổi nhóm.
Cả hai việc đều không làm tăng **SSE**, tổng bình phương khoảng cách tới tâm.
Vì vậy thuật toán chắc chắn dừng.

### Ví dụ số

Bộ mẫu 6 điểm, K = 2, seed 35.

| Vòng | Tâm 0 | Tâm 1 | SSE |
| ---: | --- | --- | ---: |
| 0 | (0, −1) | (3, 0) | 210 |
| 1 | (0, 0) | (9, 0) | 37 |
| 2 | (1, 0) | (11, 0) | 22 |

Ở vòng 0, điểm `(3, 0)` thuộc nhóm 1 vì nó chính là tâm 1.
Sang vòng 1, tâm 1 đã bị kéo về `(9, 0)`, nên `(3, 0)` chuyển sang nhóm 0.

![K-Means ở vòng cuối](images/k-means.png)

Đường chia hai màu là ranh giới **Voronoi**: mọi vị trí bên trái gần tâm C0 hơn.

### Hai điều cần nhớ

**Khởi tạo quan trọng.**
Trên bộ dữ liệu này, các seed 0, 1, 2, 3 và 35 đều đi tới SSE 22, chỉ khác số vòng.
Với dữ liệu phức tạp hơn, các seed khác nhau có thể dừng ở kết quả khác nhau.

**SSE không giúp chọn K.**
Với cùng dữ liệu, K từ 1 đến 6 cho SSE 172, 22, 19, 14, 6.5 và 0.
SSE nhỏ nhất khi mỗi điểm là một nhóm, và kết quả đó vô nghĩa.
Chỗ đáng chú ý là cú giảm mạnh từ 172 xuống 22, sau đó giảm chậm dần.

### Chi tiết code

- Hai tâm cách đều một điểm thì chọn nhóm có số nhỏ hơn. Quy tắc này giúp kết quả lặp lại được.
- Nhóm rỗng giữ nguyên tâm cũ. Có một bộ mẫu riêng cho trường hợp này.
- Khoảng cách được tính theo khối 128 điểm, để không tạo ma trận khổng lồ và để kịp nhìn cờ hủy.

Bạn có thể vẽ thêm điểm bằng chuột.
App tự chạy lại với bộ điểm mới.

Xem [k-means.py](../backend/app/runners/k-means.py).

## DBSCAN

### Bài toán

K-Means bắt bạn chọn K và ép mọi điểm phải vào một nhóm.
Nếu nhóm có hình cong, hoặc có điểm lạc lõng thì sao?

### Ý tưởng: cụm là vùng đông

Vẽ quanh mỗi điểm một vòng tròn bán kính `ε`, rồi đếm số điểm bên trong, **kể cả chính nó**.

| Vai trò | Điều kiện |
| --- | --- |
| Lõi (core) | Có ít nhất `min_samples` điểm trong vòng tròn |
| Biên (border) | Không phải lõi, nhưng nằm trong vòng tròn của một điểm lõi |
| Nhiễu (noise) | Không thuộc hai loại trên |

Cụm lan từ điểm lõi này sang điểm lõi khác.
Điểm biên được nhận vào cụm nhưng không lan tiếp.

### Ví dụ số

Bộ mẫu 12 điểm, `ε = 1`, `min_samples = 4`.

![DBSCAN tìm ra hai cụm và một điểm nhiễu](images/dbscan.png)

| Bước | Việc xảy ra | Thêm vào cụm |
| ---: | --- | --- |
| 0 | Bắt đầu cụm C0 tại P1, có 5 điểm lân cận | P1 đến P5 |
| 1 | Lan từ P2, cũng là điểm lõi | P6, P7 |
| 2 | Bắt đầu cụm C1 tại P8, có 4 điểm lân cận | P8 đến P11 |
| 3 | P12 chỉ có chính nó: đánh dấu nhiễu | |
| 4 | Kết thúc: 2 cụm, 1 điểm nhiễu | |

Tăng `ε` lên 2 thì hai cụm nhập làm một, và P12 trở thành điểm biên.

### Điều dễ hiểu sai: nhiễu chỉ là tạm thời

Trong bộ mẫu "A chain of neighbors", P1 được xét đầu tiên.
Nó chỉ có 2 điểm trong vòng tròn nên bị đánh dấu **nhiễu**.
Bước sau, P2 là điểm lõi và P1 nằm trong vòng tròn của P2.
P1 được đổi thành **biên**.

Vì vậy nhãn nhiễu chỉ chắc chắn khi thuật toán đã kết thúc.
Tua lại hai bước đầu, bạn sẽ thấy đúng khoảnh khắc này.

Trong bộ mẫu đó, giảm `min_samples` từ 4 xuống 3 thì cụm lan hết cả chuỗi 8 điểm.

### Chi tiết code

- Điểm nằm **đúng trên** vòng tròn vẫn được tính, vì điều kiện là `≤ ε`.
- Khi thêm điểm mới, code gán nhãn ngay lúc phát hiện. Nhờ vậy mỗi điểm lõi vào hàng đợi nhiều nhất một lần.
- Điểm biên nằm giữa hai cụm thuộc về cụm nào tới trước. Kết quả vì thế phụ thuộc thứ tự dữ liệu, giống scikit-learn.
- Code không lưu ma trận khoảng cách giữa mọi cặp điểm, chỉ tính từng hàng khi cần. Với 5,000 điểm, ma trận đầy đủ sẽ có 25 triệu số.

Xem [dbscan.py](../backend/app/runners/dbscan.py).

## So sánh K-Means và DBSCAN

| | K-Means | DBSCAN |
| --- | --- | --- |
| Phải chọn trước | Số cụm K | Bán kính `ε` và `min_samples` |
| Hình dạng cụm | Vùng lồi quanh tâm | Bất kỳ, miễn là đông liên tục |
| Điểm lạc lõng | Bị ép vào một cụm | Được đánh dấu nhiễu |
| Phụ thuộc ngẫu nhiên | Có, do tâm ban đầu | Không, nhưng điểm biên phụ thuộc thứ tự |
| Khó khăn chính | Chọn K | Các cụm có mật độ khác nhau |

Nguồn: tính chất chung của hai thuật toán, đối chiếu với code trong [runners](../backend/app/runners).

## Tự kiểm tra

1. Gini của một nút có 4 điểm lớp 1 và 2 điểm lớp 2 là bao nhiêu?

<details><summary>Xem đáp án</summary>

1 − (4/6)² − (2/6)² ≈ 0.444.

</details>

2. Trong XGBoost, cây thứ hai học cái gì?

<details><summary>Xem đáp án</summary>

Phần dư sau cây thứ nhất, tức là giá trị thật trừ dự đoán hiện tại. Nó không học lại giá trị thật từ đầu.

</details>

3. Vì sao không thể chọn K bằng cách lấy SSE nhỏ nhất?

<details><summary>Xem đáp án</summary>

SSE nhỏ nhất, bằng 0, khi mỗi điểm là một cụm. Tăng K cho phép SSE thấp hơn, nên số nhỏ nhất không nói lên cấu trúc dữ liệu.

</details>

4. Trong DBSCAN, một điểm đã bị đánh dấu nhiễu có thể đổi vai trò không?

<details><summary>Xem đáp án</summary>

Có. Nếu sau đó một điểm lõi với tới nó, nó trở thành điểm biên. Nhãn chỉ cố định khi thuật toán kết thúc.

</details>

5. RMSE giảm sau mỗi cây. Có phải mọi điểm đều được đoán tốt hơn?

<details><summary>Xem đáp án</summary>

Không. Các điểm trong cùng một lá nhận chung một lượng điều chỉnh, nên có điểm bị kéo ra xa giá trị thật dù trung bình tốt lên.

</details>

---

Bài trước: [6. Hồi quy và SVM](06-hoi-quy-va-svm.md) | Bài tiếp theo: [8. PCA và mạng nơ-ron](08-pca-va-mang-no-ron.md)
