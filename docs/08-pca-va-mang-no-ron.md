# 8. PCA và mạng nơ-ron

## PCA

### Bài toán

Dữ liệu có nhiều chiều thì khó nhìn.
Làm sao bỏ bớt chiều mà mất ít thông tin nhất?

### Ý tưởng: tìm hướng mà dữ liệu trải rộng nhất

Tưởng tượng một đám mây điểm hình chiếc lá.
Nhìn thẳng vào mặt lá, bạn thấy gần như đủ hình.
Nhìn vào cạnh lá, bạn chỉ thấy một vạch.

PCA tìm mặt phẳng "nhìn thẳng vào mặt lá".

- **PC1** là hướng dữ liệu trải rộng nhất.
- **PC2** là hướng rộng nhất trong các hướng vuông góc với PC1.
- **PC3** là hướng còn lại.

Bỏ PC3 nghĩa là ép mọi điểm xuống mặt phẳng PC1–PC2.

![PCA với mặt phẳng PC1–PC2](images/pca.png)

### Ví dụ số

Hai bộ mẫu có cùng tâm `(4, −2, 3)`, cùng các hướng chính (PC2 bị lật dấu), nhưng độ trải khác nhau.

| Bộ mẫu | PC1 | PC2 | PC3 | Giữ lại bởi PC1–PC2 |
| --- | ---: | ---: | ---: | ---: |
| One dominant direction | 96% | 3.2% | 0.8% | 99.2% |
| Spread in three directions | 51.2% | 28.8% | 20% | 80% |

Theo dõi điểm 1 của bộ thứ hai:

1. tọa độ gốc `(−28, −1, −7)`;
2. trừ tâm được `(−32, 1, −10)`;
3. chiếu lên ba hướng được `(−24, −18, −15)`;
4. bỏ số cuối, tức là điểm này dời đi một đoạn dài 15 để về mặt phẳng.

Kéo thanh **Projection progress** để xem điểm đi xuống mặt phẳng.

### Cách tính

Code dùng **SVD**, một phép phân tích ma trận trả về luôn các hướng chính.
Cách này ổn định hơn về số học so với việc tính ma trận hiệp phương sai trước.

Hướng của trục có thể lật dấu mà vẫn đúng, vì "sang trái" và "sang phải" cùng nằm trên một đường thẳng.
Để hình không lật ngẫu nhiên giữa các máy, code quy ước: trong mỗi trục, thành phần có trị tuyệt đối lớn nhất phải dương.

Phương sai chia cho `n − 1`, không phải `n`.

Xem [pca.py](../backend/app/runners/pca.py).

### Giới hạn

PCA chỉ tìm hướng thẳng.
Nó cũng nhạy với đơn vị đo: cột có số lớn sẽ chiếm phần lớn phương sai.
App không chuẩn hóa từng cột vì ba trục trong bộ mẫu là cùng một loại tọa độ không gian.

## MLP và bài toán XOR

### Bài toán

Dữ liệu XOR có bốn góc.
Hai góc đối diện cùng một lớp.
Không có đường thẳng nào tách được chúng.

Muốn tách được thì phải làm không gian **cong** đi.

### Ý tưởng: gấp giấy

Hãy vẽ một lưới ô vuông lên giấy.

1. **Lớp ẩn** nhân ma trận và cộng bias. Lưới bị xoay, kéo và dời, nhưng các đường vẫn thẳng.
2. **tanh** ép các số lớn về gần 1 hoặc −1. Lưới bị bẻ cong.
3. **Lớp ra** cộng bốn giá trị lại thành một điểm số.

Bước 2 là mấu chốt.
Bỏ tanh đi thì hai lớp tuyến tính nhân với nhau vẫn chỉ là một lớp tuyến tính.
Mạng sẽ lại chỉ vẽ được đường thẳng.

![Lưới sau lớp ẩn của MLP](images/mlp.png)

Ảnh này là lưới ở lớp ẩn, trước tanh.
Trong app, đổi **Activation layer** sang **Tanh · activation** để thấy lưới bị bẻ cong.

### Kích thước mạng

`2 → 4 → 1`: 2 đầu vào, 4 nơ-ron ẩn, 1 đầu ra.
Tổng số tham số: lớp ẩn 2 × 4 + 4 = 12, lớp ra 4 + 1 = 5, cộng lại là 17.

### Ví dụ số

16 điểm, seed 28, optimizer Adam, learning rate 0.05.

| Epoch | Loss | Đúng |
| ---: | ---: | ---: |
| 0 | 0.70411 | 6/16 |
| 10 | 0.60764 | 8/16 |
| 20 | 0.43722 | 15/16 |
| 40 | 0.12983 | 16/16 |
| 80 | 0.01266 | 16/16 |

Loss lúc đầu gần 0.693, tức là `ln 2`.
Đó là loss của một mô hình luôn đoán 50/50.
Mạng chưa học thì cũng chỉ như tung đồng xu.

Từ epoch 40 đến 80, số điểm đúng không đổi nhưng loss vẫn giảm.
Mạng đang trở nên **tự tin hơn**, không phải đúng nhiều hơn.

### Cách tính một điểm

Điểm 1 là `(−1, −1)`, chuẩn hóa thành `(−1.21268, −1.21268)`.
Ở epoch 80, nơ-ron ẩn đầu tiên có trọng số `(−1.25887, 1.13619)` và bias 1.11783.

- `h₁ = (−1.25887)(−1.21268) + (1.13619)(−1.21268) + 1.11783 ≈ 1.26659`
- `a₁ = tanh(1.26659) ≈ 0.85287`
- cộng cả bốn nơ-ron ở lớp ra được điểm số ≈ −4.409

Điểm số âm nên dự đoán lớp 0, đúng với nhãn.
Tab **Math** hiện chính phép tính này cho điểm bạn chọn.

### Chi tiết code

- **Hook.** PyTorch cho phép gắn một hàm vào mỗi lớp, tự chạy khi lớp đó tính xong. Code dùng nó để chép lại giá trị trung gian mà không phải sửa mô hình.
- **Seed riêng.** Trọng số được sinh từ một bộ sinh số riêng, không đụng tới bộ sinh số chung của PyTorch. Hai phiên chạy cạnh nhau không ảnh hưởng nhau.
- **Lưới được tính ở trình duyệt.** Python gửi ma trận trọng số nhỏ, trình duyệt tự tính 21 × 21 điểm lưới. Gửi trọng số rẻ hơn nhiều so với gửi cả lưới.

Xem [mlp.py](../backend/app/runners/mlp.py), [torch_runtime.py](../backend/app/torch_runtime.py) và [folding.ts](../frontend/src/plugins/mlp/folding.ts).

## LeNet-5

### Bài toán

Ảnh 28 × 28 có 784 pixel.
Nối thẳng vào một lớp thường thì mạng quên mất pixel nào nằm cạnh pixel nào.
Nó cũng phải học lại cùng một nét ở từng vị trí khác nhau.

### Ý tưởng: một ô cửa sổ nhỏ trượt khắp ảnh

**Kernel** là một bảng 5 × 5 trọng số.
Đặt nó lên một góc ảnh, nhân từng cặp ô, cộng lại, cộng thêm bias.
Được một số.
Trượt sang phải một ô, làm lại.

Các số thu được tạo thành một ảnh mới gọi là **feature map**.
Cùng một kernel dùng cho mọi vị trí, nên nó phát hiện được một nét ở bất cứ đâu.

![LeNet: feature map và kernel trượt](images/lenet.png)

### Ví dụ số: một ô của conv1

Ảnh số 7, kênh 0, hàng 14, cột 14:

- tổng 25 tích: 0.0180840
- cộng bias: 0.1533156
- kết quả trình duyệt tự tính: 0.1713996
- kết quả của PyTorch: 0.1713996
- chênh lệch khoảng 0.00000002, do làm tròn số 32 bit

Đây là cách app chứng minh hình vẽ không bịa.

### Kích thước qua từng lớp

| Lớp | Hình dạng | Vì sao |
| --- | --- | --- |
| Ảnh vào | 1 × 32 × 32 | 28 cộng 2 pixel đệm mỗi bên |
| conv1 | 6 × 28 × 28 | 32 − 5 + 1 = 28; 6 kernel |
| pool1 | 6 × 14 × 14 | Lấy số lớn nhất trong mỗi ô 2 × 2 |
| conv2 | 16 × 10 × 10 | 14 − 5 + 1 = 10; 16 kernel |
| pool2 | 16 × 5 × 5 | Giảm một nửa |
| flatten | 400 | 16 × 5 × 5 |
| fc1, fc2, output | 120, 84, 10 | 10 chữ số |

Nguồn: hằng `architecture` trong [LeNetContext.tsx](../frontend/src/plugins/lenet-5/LeNetContext.tsx).
Trình duyệt so các hình dạng này với hình dạng thật PyTorch gửi về.
ReLU nằm sau mỗi lớp conv và fc, không đổi hình dạng.

### Vùng nhìn thấy

Một ô của conv1 nhìn thấy 5 × 5 pixel của ảnh.
Một ô của conv2 nhìn thấy 14 × 14 pixel, vì mỗi đầu vào của nó đã tóm tắt một vùng trước đó.
App vẽ khung vàng trên ảnh để bạn thấy vùng này.

### Hai điều phải nói rõ

- **Trọng số chưa được train.** Chúng sinh từ seed 31. Mười điểm số đầu ra không có ý nghĩa nhận dạng.
- **Đây là biến thể trong bài hướng dẫn của PyTorch**, dùng ReLU và max-pool. Bản LeNet-5 gốc năm 1998 dùng hàm kích hoạt và cách gộp khác.

Xem [lenet-5.py](../backend/app/runners/lenet-5.py) và [convolution.ts](../frontend/src/plugins/lenet-5/convolution.ts).

## Chạy trên GPU hay CPU

`select_device("auto")` thử lần lượt CUDA, MPS của Mac, rồi CPU.
MLP và LeNet dùng thiết bị được chọn.
Transformer luôn dùng CPU, vì nó được so với một kết quả CPU đã lưu.

Kết quả trên GPU và CPU có thể lệch nhau ở vài chữ số cuối.
Vì vậy các test so sánh với một mức sai số cho phép, không đòi bằng nhau tuyệt đối.

## Tự kiểm tra

1. Vì sao bộ mẫu thứ hai của PCA chỉ giữ được 80%?

<details><summary>Xem đáp án</summary>

Vì dữ liệu trải khá rộng theo cả ba hướng. Hướng PC3 bị bỏ chiếm 20% phương sai.

</details>

2. Nếu bỏ tanh khỏi MLP thì nó có giải được XOR không?

<details><summary>Xem đáp án</summary>

Không. Hai lớp tuyến tính nối nhau tương đương một lớp tuyến tính, và không đường thẳng nào tách được XOR.

</details>

3. Loss ban đầu 0.704 gần `ln 2` cho biết điều gì?

<details><summary>Xem đáp án</summary>

Mạng đang gần như đoán 50/50, đúng như mong đợi khi chưa học.

</details>

4. Vì sao đầu ra conv1 là 28 × 28 khi ảnh vào là 32 × 32?

<details><summary>Xem đáp án</summary>

Kernel 5 × 5 không đệm có 32 − 5 + 1 = 28 vị trí đặt được theo mỗi chiều.

</details>

5. LeNet trong app đoán số 7 là số mấy, và có nên quan tâm không?

<details><summary>Xem đáp án</summary>

Không nên quan tâm. Trọng số là ngẫu nhiên theo seed, chưa train, nên điểm số đầu ra không mang ý nghĩa.

</details>

---

Bài trước: [7. Cây quyết định và phân cụm](07-cay-va-phan-cum.md) | Bài tiếp theo: [9. Transformer](09-transformer.md)
