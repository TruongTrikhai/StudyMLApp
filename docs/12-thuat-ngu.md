# 12. Thuật ngữ

Tra nhanh các từ xuất hiện trong docs và trong code.
Cột cuối chỉ tới bài giải thích kỹ.

## Hệ thống

| Từ | Nghĩa ngắn gọn | Bài |
| --- | --- | --- |
| ACK | Tin nhắn "tôi đã xem xong bước này, gửi tiếp đi" | [4](04-phien-huy-va-tua-lai.md) |
| Adapter | Hàm nhận canvas và biết cách vẽ frame lên đó | [5](05-giao-dien-va-plugin.md) |
| Backpressure | Bên nhận giữ nhịp để bên gửi không gửi quá nhanh | [4](04-phien-huy-va-tua-lai.md) |
| Cache | Chỗ cất tạm kết quả để dùng lại | [4](04-phien-huy-va-tua-lai.md) |
| Debounce | Đợi người dùng ngừng thao tác một chút rồi mới xử lý | [4](04-phien-huy-va-tua-lai.md) |
| dtype | Kiểu số của mảng: `u8`, `u16`, `f32` | [3](03-giao-thuc-nhi-phan.md) |
| Engine | Kiểu hình vẽ dùng chung cho nhiều thuật toán | [1](01-tong-quan.md) |
| Fixture | Dữ liệu cố định dùng trong test | [11](11-ban-do-code.md) |
| Frame | Một gói nhị phân chứa trạng thái của một bước | [3](03-giao-thuc-nhi-phan.md) |
| Generator | Hàm Python dùng `yield`, chạy từng đoạn khi được gọi | [2](02-kien-truc-va-luong-du-lieu.md) |
| Hook | Hàm được tự động gọi khi một lớp mạng chạy xong | [8](08-pca-va-mang-no-ron.md) |
| Little-endian | Byte nhỏ đứng trước | [3](03-giao-thuc-nhi-phan.md) |
| MDX | Markdown có thể chèn component React | [5](05-giao-dien-va-plugin.md) |
| Origin | Địa chỉ trang web đang mở kết nối | [2](02-kien-truc-va-luong-du-lieu.md) |
| Plugin | Thư mục chứa trọn một thuật toán ở phía giao diện | [5](05-giao-dien-va-plugin.md) |
| Preset | Một bộ dữ liệu mẫu kèm tham số | [5](05-giao-dien-va-plugin.md) |
| Quantize | Nén số thực xuống ít bit hơn | [3](03-giao-thuc-nhi-phan.md) |
| Revision | Số lần đổi tham số trong cùng một phiên | [4](04-phien-huy-va-tua-lai.md) |
| Runner | File Python chạy một thuật toán và sinh ra từng bước | [2](02-kien-truc-va-luong-du-lieu.md) |
| Seed | Số khởi đầu giúp kết quả ngẫu nhiên lặp lại được | [8](08-pca-va-mang-no-ron.md) |
| Session | Một lần chạy mô hình, có số riêng | [4](04-phien-huy-va-tua-lai.md) |
| Tensor | Mảng số nhiều chiều | [3](03-giao-thuc-nhi-phan.md) |
| WebSocket | Đường dây hai chiều luôn mở giữa trình duyệt và server | [2](02-kien-truc-va-luong-du-lieu.md) |

## Machine learning

| Từ | Nghĩa ngắn gọn | Bài |
| --- | --- | --- |
| Activation | Giá trị một lớp mạng tính ra; cũng chỉ hàm phi tuyến như tanh, ReLU | [8](08-pca-va-mang-no-ron.md) |
| Attention | Cách một token quyết định chú ý token nào, bao nhiêu | [9](09-transformer.md) |
| Bias | Số cộng thêm sau phép nhân trọng số | [6](06-hoi-quy-va-svm.md) |
| Boosting | Ghép nhiều mô hình yếu, cái sau sửa lỗi cái trước | [7](07-cay-va-phan-cum.md) |
| Causal mask | Mặt nạ không cho token nhìn các token phía sau | [9](09-transformer.md) |
| Centroid | Tâm cụm, trung bình của các điểm trong cụm | [7](07-cay-va-phan-cum.md) |
| Core point | Điểm có đủ hàng xóm trong DBSCAN | [7](07-cay-va-phan-cum.md) |
| Embedding | Vector số đại diện cho một token | [9](09-transformer.md) |
| Epoch | Một lượt học qua toàn bộ dữ liệu | [8](08-pca-va-mang-no-ron.md) |
| Explained variance ratio | Tỉ lệ độ trải của dữ liệu mà một trục giữ lại | [8](08-pca-va-mang-no-ron.md) |
| Feature map | Ảnh kết quả sau khi trượt một kernel | [8](08-pca-va-mang-no-ron.md) |
| Gini | Độ lộn xộn của các lớp trong một nhóm | [7](07-cay-va-phan-cum.md) |
| Gradient descent | Đi từng bước ngược hướng dốc để giảm loss | [6](06-hoi-quy-va-svm.md) |
| Head | Một bộ Q, K, V độc lập trong attention | [9](09-transformer.md) |
| Kernel (SVM) | Hàm đo độ giống nhau giữa hai điểm | [6](06-hoi-quy-va-svm.md) |
| Kernel (CNN) | Bảng trọng số nhỏ trượt trên ảnh | [8](08-pca-va-mang-no-ron.md) |
| L1, L2 | Phạt theo trị tuyệt đối, phạt theo bình phương | [6](06-hoi-quy-va-svm.md) |
| Learning rate | Độ dài mỗi bước học | [6](06-hoi-quy-va-svm.md) |
| Logit | Điểm số thô, trước khi đổi thành xác suất | [8](08-pca-va-mang-no-ron.md) |
| Loss | Con số đo mức sai của mô hình | [6](06-hoi-quy-va-svm.md) |
| Margin | Khoảng trống giữa ranh giới và hai lề trong SVM | [6](06-hoi-quy-va-svm.md) |
| MSE, RMSE | Trung bình bình phương sai số; căn bậc hai của nó | [6](06-hoi-quy-va-svm.md) |
| Overfitting | Khớp quá sát dữ liệu học, dự đoán kém trên dữ liệu mới | [6](06-hoi-quy-va-svm.md) |
| Q, K, V | Query, key, value trong attention | [9](09-transformer.md) |
| Residual | Phần dư: giá trị thật trừ giá trị đoán | [7](07-cay-va-phan-cum.md) |
| Softmax | Đổi một dãy điểm thành tỉ lệ có tổng bằng 1 | [9](09-transformer.md) |
| SSE | Tổng bình phương khoảng cách tới tâm cụm | [7](07-cay-va-phan-cum.md) |
| Support vector | Điểm quyết định ranh giới của SVM | [6](06-hoi-quy-va-svm.md) |
| Threshold | Ngưỡng để đổi xác suất thành quyết định | [6](06-hoi-quy-va-svm.md) |
| Token | Đơn vị nhỏ nhất mà Transformer xử lý | [9](09-transformer.md) |

---

Bài trước: [11. Bản đồ code](11-ban-do-code.md) | [Mục lục](README.md)
