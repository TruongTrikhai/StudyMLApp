# 1. Tổng quan: StudyMLApp làm gì

## Vấn đề

Khi học machine learning, bạn thường gặp hai thứ tách rời nhau.
Sách cho bạn công thức.
Thư viện cho bạn hàm `fit()` và một con số cuối cùng.
Phần ở giữa, tức là mô hình thay đổi thế nào sau từng bước, thường bị giấu đi.

Ví dụ minh họa: bạn gọi `fit()` cho hồi quy tuyến tính và nhận được `w = 2`, `b = 1`.
Bạn không thấy đường thẳng đã nghiêng dần ra sao.
Bạn cũng không biết learning rate lớn hơn thì chuyện gì xảy ra.

## Ý tưởng

StudyMLApp chạy mô hình **thật** bằng Python ngay trên máy bạn.
Sau mỗi bước, Python gửi trạng thái mới sang trình duyệt.
Trình duyệt vẽ lại hình, tô sáng dòng mã giả tương ứng và cho bạn tua lại.

Mọi thứ nằm trên cùng một màn hình:

- bên trái là bài học, gồm ba tab **Intuition** (trực giác), **Math** (công thức) và **Pseudocode** (mã giả);
- bên phải là hình vẽ của mô hình tại bước đang xem;
- phía dưới là thanh tua thời gian và các thanh trượt tham số.

![Màn hình Studio với SVM kernel RBF ở chế độ 3D](images/studio.png)

Trong ảnh, độ cao của bề mặt là điểm số `f(x)` của SVM.
Bấm vào `f = 0` trong bài học thì đường ranh giới trên hình sáng lên.
Đây là ý tưởng xuyên suốt của app: **công thức và hình vẽ nối với nhau**.

## Ba "engine" là gì

Engine ở đây không phải một chương trình riêng.
Nó là tên gọi cho một **kiểu hình vẽ** mà nhiều thuật toán dùng chung.

| Engine | Vẽ cái gì | Thuật toán |
| --- | --- | --- |
| 1. Spatial | Điểm, đường, vùng và mặt phẳng trong không gian 2D hoặc 3D | Linear/Logistic Regression, Ridge/Lasso, SVM, CART, XGBoost, K-Means, DBSCAN, PCA |
| 2. Neural tensor | Lưới số bên trong mạng nơ-ron | MLP, LeNet-5 |
| 3. Sequence attention | Quan hệ giữa các token | Vanilla Transformer |

Nguồn: trường `engine` trong [các file index.ts của plugin](../frontend/src/plugins).

Danh sách engine trong code có thêm ba tên nữa: `generative-trajectory`, `graph-message` và `rl-sandbox`.
Ba tên này mới chỉ được đặt chỗ.
Chưa có thuật toán nào dùng chúng.

Xem [engines.ts](../frontend/src/registry/engines.ts).

## 11 thuật toán, 27 bộ dữ liệu mẫu

| Thuật toán | Số mẫu | Điều bạn sẽ thấy | Bài đọc |
| --- | ---: | --- | --- |
| Linear / Logistic Regression | 3 | Đường thẳng tiến dần về nghiệm; ranh giới đổi theo ngưỡng | [Bài 6](06-hoi-quy-va-svm.md) |
| Ridge / Lasso | 4 | Vì sao Lasso đưa trọng số về đúng 0 còn Ridge thì không | [Bài 6](06-hoi-quy-va-svm.md) |
| SVM | 2 | Ranh giới thẳng và cong, support vector, bề mặt 3D | [Bài 6](06-hoi-quy-va-svm.md) |
| Decision Tree (CART) | 3 | Cây và vùng quyết định luôn khớp nhau | [Bài 7](07-cay-va-phan-cum.md) |
| XGBoost | 2 | Mỗi cây sửa phần sai còn lại của các cây trước | [Bài 7](07-cay-va-phan-cum.md) |
| K-Means | 2 | Tâm cụm di chuyển qua từng vòng lặp | [Bài 7](07-cay-va-phan-cum.md) |
| DBSCAN | 2 | Cụm lan ra từ điểm lõi; một điểm nhiễu trở thành điểm biên | [Bài 7](07-cay-va-phan-cum.md) |
| PCA | 2 | Đám mây 3D được chiếu xuống mặt phẳng | [Bài 8](08-pca-va-mang-no-ron.md) |
| MLP | 2 | Mạng "bẻ cong" không gian để tách bài toán XOR | [Bài 8](08-pca-va-mang-no-ron.md) |
| LeNet-5 | 3 | Kernel trượt trên ảnh, đúng từng phép nhân | [Bài 8](08-pca-va-mang-no-ron.md) |
| Vanilla Transformer | 2 | Attention của từng head, từ tích vô hướng đến softmax | [Bài 9](09-transformer.md) |

Nguồn: các file `presets.ts` trong [frontend/src/plugins](../frontend/src/plugins).

## Một lần dùng trông như thế nào

1. Bạn chọn **Linear / Logistic Regression** rồi bấm **Run model**.
2. Python chuẩn hóa dữ liệu, đặt trọng số bằng 0 và gửi bước 0.
3. Trình duyệt vẽ một đường nằm ngang tại 0.
4. Vẽ xong, trình duyệt báo "đã xem xong, gửi bước tiếp".
5. Python cập nhật trọng số và gửi bước 1. Quá trình lặp lại đến bước 40.
6. Kết thúc, bảng số hiện `Slope w = 2.00000` và `Intercept b = 1.00000`.
7. Bạn kéo thanh thời gian về bước 3 để xem đường thẳng lúc mới học được một phần.

![Hồi quy tuyến tính ở bước 40](images/regression.png)

Bước 4 là chi tiết quan trọng.
Python không gửi ồ ạt mọi bước.
Nó luôn đợi trình duyệt xác nhận, nên hình không bị trễ so với tính toán.
[Bài 4](04-phien-huy-va-tua-lai.md) giải thích kỹ phần này.

## Vì sao tin được các con số

App dạy học mà hiện số sai thì còn tệ hơn không có app.
Vì vậy project kiểm tra kết quả theo hai cách.

- **So với một nguồn độc lập.** Ridge, Lasso, K-Means, DBSCAN và PCA được so với scikit-learn. Transformer được so với một lần chạy CPU đã lưu lại.
- **Tính lại ngay trên trình duyệt.** Ở LeNet, trình duyệt tự nhân ô ảnh với kernel rồi so với kết quả PyTorch. Ở Transformer, nó tự tính lại softmax từ Q và K.

Có 85 test Python, 34 test giao diện và 61 test chạy trên trình duyệt thật.
Xem [bài 10](10-kiem-thu-va-hieu-nang.md).

## App này không phải cái gì

Biết giới hạn giúp bạn trả lời phỏng vấn cho đúng.

- **Không phải công cụ train mô hình lớn.** Dữ liệu tối đa 5,000 điểm, với SVM kernel RBF là 3,000 và MLP là 1,024.
- **LeNet-5 và Transformer chưa được train.** Trọng số được sinh từ một seed cố định. Mục đích là xem phép tính bên trong, không phải nhận dạng chữ số hay dịch câu.
- **Chỉ chạy trên máy cá nhân.** Địa chỉ `127.0.0.1` được ghi cứng trong code. Không có đăng nhập, không có bản deploy.
- **Giao diện dùng tiếng Anh.** Bộ docs này là bản giải thích tiếng Việt.

## Tự kiểm tra

1. App khác gì so với việc gọi `fit()` trong notebook?

<details><summary>Xem đáp án</summary>

App giữ lại và vẽ **từng bước** của thuật toán, đồng thời nối mỗi bước với công thức và mã giả. `fit()` chỉ trả kết quả cuối.

</details>

2. "Engine" trong project này nghĩa là gì?

<details><summary>Xem đáp án</summary>

Một kiểu hình vẽ dùng chung cho nhiều thuật toán. Hiện có ba kiểu được dùng: không gian, tensor của mạng nơ-ron và attention.

</details>

3. Mô hình được tính ở đâu, trong Python hay trong trình duyệt?

<details><summary>Xem đáp án</summary>

Trong Python. Trình duyệt chỉ vẽ, và tính lại một vài phép nhỏ để đối chiếu.

</details>

4. LeNet-5 trong app có nhận ra số 7 không?

<details><summary>Xem đáp án</summary>

Không. Trọng số chưa được train, nên 10 điểm số đầu ra không mang ý nghĩa dự đoán. App dùng LeNet để cho thấy phép tích chập hoạt động ra sao.

</details>

5. Vì sao Python phải đợi trình duyệt xác nhận trước khi gửi bước tiếp?

<details><summary>Xem đáp án</summary>

Để tốc độ tính không vượt tốc độ vẽ. Nếu gửi ồ ạt, dữ liệu dồn lại trong bộ nhớ và nút **Pause** hay **Cancel** sẽ phản hồi chậm.

</details>

---

[Mục lục](README.md) | Bài tiếp theo: [2. Kiến trúc và luồng dữ liệu](02-kien-truc-va-luong-du-lieu.md)
