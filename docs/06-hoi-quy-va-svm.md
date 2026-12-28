# 6. Hồi quy và SVM

Bài này gồm bốn mô hình có chung một ý: tìm trọng số cho các đặc trưng.
Mỗi phần đi theo thứ tự: bài toán, ý tưởng, ví dụ số, cách project làm, giới hạn.

## Hồi quy tuyến tính

### Bài toán

Cho vài điểm `(x, y)`, tìm đường thẳng `ŷ = w·x + b` gần chúng nhất.
"Gần" được đo bằng **MSE**: trung bình của bình phương sai số.

### Ý tưởng: đi xuống dốc

Hãy hình dung MSE là độ cao của một thung lũng, còn `w` và `b` là vị trí bạn đứng.
Gradient chỉ hướng dốc lên.
Đi ngược gradient một đoạn thì xuống thấp hơn.
Lặp lại nhiều lần sẽ tới đáy.

**Learning rate** là độ dài mỗi bước chân.

### Ví dụ số

Dữ liệu gồm 7 điểm nằm đúng trên `y = 2x + 1`, với learning rate 0.18.

| Bước | w | b | MSE |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 17 |
| 1 | 0.72 | 0.36 | 6.9632 |
| 2 | 1.1808 | 0.5904 | 2.8521 |
| 5 | 1.7853 | 0.8926 | 0.1960 |
| 40 | 2.0000 | 1.0000 | gần 0 |

Mỗi bước, phần sai còn lại nhân với `1 − 2 × 0.18 = 0.64`.
MSE nhân với `0.64² = 0.4096`, và đúng là 17 × 0.4096 = 6.9632.

Learning rate 0.5 cho hệ số `1 − 2 × 0.5 = 0`, nên tới đích chỉ sau **một** bước.
Learning rate 0.01 thì sau 40 bước `w` mới được 1.1086.
Bạn có thể kiểm tra cả hai bằng thanh trượt.

### Vì sao phải chuẩn hóa x

Code trừ trung bình và chia độ lệch chuẩn của `x` trước khi học.

Nếu `x` là thu nhập tính bằng đồng, gradient theo `w` sẽ lớn khủng khiếp so với gradient theo `b`.
Thung lũng trở thành khe hẹp, và gradient descent nhảy qua nhảy lại giữa hai vách.
Chuẩn hóa làm thung lũng tròn lại.

Học xong, code đổi `w` và `b` về đơn vị gốc để vẽ.
Mẹo "một bước tới đích" ở trên chỉ đúng nhờ `x` đã được chuẩn hóa.

Xem [linear-regression.py](../backend/app/runners/linear-regression.py).

## Hồi quy logistic

### Bài toán

Dự đoán một điểm thuộc lớp 0 hay lớp 1.

### Ý tưởng

Tính điểm số `s = w₁x₁ + w₂x₂ + b`, rồi ép nó về khoảng 0 đến 1 bằng hàm sigmoid.
Kết quả đọc như xác suất thuộc lớp 1.

Muốn ra quyết định thì chọn một **ngưỡng**.
Xác suất từ ngưỡng trở lên là lớp 1.

### Ví dụ số: ngưỡng thay đổi quyết định, không thay đổi mô hình

Bộ mẫu có 10 điểm, sau 40 bước học.

| Ngưỡng | Đúng |
| ---: | ---: |
| 0.05 | 5/10 |
| 0.20 | 7/10 |
| 0.30 | 9/10 |
| 0.50 | 10/10 |
| 0.70 | 9/10 |
| 0.95 | 6/10 |

Các xác suất giữ nguyên trong cả bảng.
Chỉ có đường cắt di chuyển.
Trong thực tế, chọn ngưỡng là một quyết định riêng, tách khỏi việc train.

### Chi tiết code: vì sao dùng `logaddexp`

Công thức sách vở là `log(1 + e^(−s))`.
Khi `s = −1000`, máy tính cho `e^1000` là vô cực.
`np.logaddexp(0, -s)` tính cùng giá trị đó nhưng không bị tràn số.

## Ridge và Lasso

### Bài toán

Khi có ít dữ liệu hoặc nhiều đặc trưng, trọng số dễ phình to để khớp cả nhiễu.
Ta thêm một khoản **phạt** cho trọng số lớn, độ mạnh là `α`.

- **Ridge** phạt tổng bình phương: `w₁² + w₂²`.
- **Lasso** phạt tổng trị tuyệt đối: `|w₁| + |w₂|`.

### Ví dụ số

Bộ mẫu đầu tiên có nghiệm không phạt là `(2, 0.25)`.

| α | Ridge | Lasso |
| ---: | --- | --- |
| 0 | (2, 0.25) | (2, 0.25) |
| 0.20 | (1.9048, 0.2381) | (1.8, 0.05) |
| 0.25 | (1.8824, 0.2353) | (1.75, **0**) |
| 1 | (1.6, 0.2) | (1, **0**) |
| 2 | (1.3333, 0.1667) | (**0**, **0**) |

Ở bộ mẫu này, Ridge **chia** cả hai trọng số cho cùng một số, nên không bao giờ chạm 0.
Lasso **trừ** đi một lượng, nên trọng số nhỏ về đúng 0 trước.

### Hình học: đĩa tròn và viên kim cương

![Lasso chạm góc viên kim cương](images/ridge-lasso.png)

Vùng cho phép của Ridge là hình tròn, của Lasso là hình thoi có góc nhọn nằm trên trục.
Đường cong nét đứt nối các cặp trọng số có cùng sai số.
Nghiệm nằm ở chỗ vùng cho phép vừa chạm đường cong đó.

Hình thoi rất dễ bị chạm ở **góc**.
Ở góc, một trọng số bằng 0.
Đó là lý do Lasso tự chọn đặc trưng.

Có một lưu ý: `α` không phải là bán kính của hình.
`α` là mức phạt, còn bán kính được suy ra từ nghiệm.

### Khi hai đặc trưng đi cùng nhau

Bộ mẫu thứ hai có hai đặc trưng tương quan, nghiệm gốc là `(0.75, −1.875)`.
Với Lasso, `w₁` về 0 tại `α = 0.5`, còn `w₂` là −1.
Khi các đặc trưng tương quan, bạn không thể nhìn riêng một trọng số rồi kết luận đặc trưng đó vô ích.

### Cách tính

- **Ridge** được đưa về bài toán bình phương tối thiểu thường, bằng cách thêm hai dòng `√α` vào dữ liệu.
- **Lasso** dùng coordinate descent: giữ `w₂`, chỉnh `w₁`; rồi giữ `w₁`, chỉnh `w₂`; lặp đến khi đứng yên.

Hai công thức chia sai số khác nhau, theo đúng quy ước của scikit-learn.
Vì vậy đừng so `α = 1` của Ridge với `α = 1` của Lasso như cùng một mức phạt.

Xem [ridge-lasso.py](../backend/app/runners/ridge-lasso.py).

## SVM

### Bài toán

Có nhiều đường thẳng tách được hai lớp.
Nên chọn đường nào?

### Ý tưởng: con đường rộng nhất

SVM chọn đường nằm giữa một "con đường" rộng nhất có thể.
Hai lề của con đường là `f = −1` và `f = +1`, vạch giữa là `f = 0`.

Chỉ những điểm nằm trên lề hoặc lấn vào đường mới quyết định vị trí của nó.
Chúng gọi là **support vector**, được khoanh tròn trên hình.
Bỏ các điểm còn lại đi, đường ranh giới không đổi.

![SVM tuyến tính trên hai vầng trăng](images/svm-linear.png)

### Tham số C

Dữ liệu thật hiếm khi tách được hoàn toàn.
`C` là giá phải trả khi một điểm lấn đường.
`C` nhỏ thì đường rộng và dễ tính.
`C` lớn thì đường hẹp và khắt khe.

Với kernel tuyến tính trên bộ hai vầng trăng:

| C | Support vector | Đúng |
| ---: | ---: | ---: |
| 0.1 | 26 | 28/36 |
| 2 | 15 | 32/36 |
| 20 | 13 | 32/36 |

Tăng `C` từ 2 lên 20 không giúp đúng thêm.
Vấn đề không nằm ở `C`, mà ở chỗ một đường thẳng không thể tách hai vầng trăng.

### Kernel RBF

RBF đo độ gần giữa hai điểm: gần thì gần 1, xa thì gần 0.
Mỗi support vector tạo một "ngọn đồi" ảnh hưởng quanh nó.
Cộng các ngọn đồi lại sẽ được bề mặt cong như ảnh ở [bài 1](01-tong-quan.md).

`gamma` quyết định đồi rộng hay hẹp.

| gamma, với C = 2 | Support vector | Đúng |
| ---: | ---: | ---: |
| 0.1 | 20 | 30/36 |
| 1 | 16 | 36/36 |
| 8 | 31 | 36/36 |

Với `gamma = 8`, kết quả vẫn 36/36 nhưng có tới 31 trên 36 điểm là support vector.
Mô hình gần như ghi nhớ từng điểm.
Đây là dấu hiệu thường gặp của overfitting, và điểm số trên tập train không cho bạn thấy nó.

### Cách project vẽ ranh giới

Python chấm điểm `f(x)` trên lưới 81 × 81.
Trình duyệt tìm chỗ điểm số đổi dấu giữa các ô lưới rồi nối lại thành đường.
Hình 2D và 3D dùng chung các tam giác của lưới, nên đường trên mặt cong trùng khít với đường phẳng.

Trình duyệt không tính lại SVM.
Các số support vector và số điểm đúng đến từ điểm số do scikit-learn tính cho từng điểm thật.

Xem [svm.py](../backend/app/runners/svm.py) và [field.ts](../frontend/src/plugins/svm/field.ts).

## Giới hạn chung

- Mọi "số đúng" ở đây đều tính trên **chính dữ liệu dùng để học**. Chúng minh họa thuật toán, không cho biết mô hình dự đoán dữ liệu mới tốt đến đâu.
- Dữ liệu chỉ có một hoặc hai đặc trưng, vì phải vẽ được.

## Tự kiểm tra

1. Learning rate 0.5 tới nghiệm chỉ sau một bước. Vì sao không nên mong điều này ở bài toán khác?

<details><summary>Xem đáp án</summary>

Nó chỉ xảy ra vì `x` đã chuẩn hóa và bài toán chỉ có một đặc trưng, nên thung lũng tròn đều. Bài toán khác có độ cong khác nhau theo từng hướng.

</details>

2. Đổi ngưỡng của logistic regression có làm mô hình học lại không?

<details><summary>Xem đáp án</summary>

Về ý nghĩa thì không: trọng số và xác suất giữ nguyên, chỉ quyết định thay đổi. Trong app, Python vẫn chạy lại phép tính để tạo frame mới, nhưng ra đúng trọng số cũ.

</details>

3. Vì sao Lasso đưa trọng số về đúng 0 còn Ridge thì không?

<details><summary>Xem đáp án</summary>

Với ví dụ trong bài, Lasso trừ đi một lượng cố định nên có thể chạm 0. Ridge chia cho một số nên chỉ nhỏ dần. Về hình học, vùng của Lasso có góc nằm trên trục.

</details>

4. Support vector là gì?

<details><summary>Xem đáp án</summary>

Các điểm nằm trên lề hoặc lấn vào trong. Chỉ chúng quyết định đường ranh giới.

</details>

5. SVM RBF với `gamma = 8` đạt 36/36. Vì sao vẫn đáng ngờ?

<details><summary>Xem đáp án</summary>

31 trên 36 điểm trở thành support vector, tức là mô hình gần như ghi nhớ dữ liệu. Điểm số đó lại đo trên tập train nên không phát hiện được overfitting.

</details>

---

Bài trước: [5. Giao diện và hệ thống plugin](05-giao-dien-va-plugin.md) | Bài tiếp theo: [7. Cây quyết định và phân cụm](07-cay-va-phan-cum.md)
