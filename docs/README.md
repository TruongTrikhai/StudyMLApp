# Hướng dẫn StudyMLApp bằng tiếng Việt

Bộ tài liệu này giúp bạn hiểu toàn bộ project: app làm gì, bên trong chạy ra sao, và mỗi thuật toán hoạt động thế nào.
Bạn chỉ cần biết Python cơ bản.
Những chỗ dùng TypeScript đều có giải thích.

## Tóm tắt trong một phút

- StudyMLApp chạy các mô hình machine learning **thật** trên máy bạn và vẽ lại **từng bước** của chúng.
- Python lo tính toán. Trình duyệt lo vẽ. Hai bên nói chuyện qua WebSocket.
- Có 11 thuật toán với 27 bộ dữ liệu mẫu, từ hồi quy tuyến tính đến Transformer.
- Bấm vào ký hiệu trong công thức thì phần tương ứng trên hình sáng lên.
- Bạn tua lại, dừng, đổi tham số hoặc hủy bất cứ lúc nào mà hình vẫn đúng.
- LeNet-5 và Transformer dùng trọng số **chưa train**, chỉ để xem cơ chế tính toán.

## Các bài

| Bài | Trả lời câu hỏi |
| --- | --- |
| [1. Tổng quan](01-tong-quan.md) | App làm gì, cho ai, và không phải là cái gì? |
| [2. Kiến trúc và luồng dữ liệu](02-kien-truc-va-luong-du-lieu.md) | Từ lúc bấm nút đến lúc có hình, chuyện gì xảy ra? |
| [3. Giao thức nhị phân](03-giao-thuc-nhi-phan.md) | Hàng nghìn con số được gửi đi thế nào cho gọn và đúng? |
| [4. Phiên chạy, hủy và tua lại](04-phien-huy-va-tua-lai.md) | Làm sao để người dùng bấm lung tung mà hình vẫn đúng? |
| [5. Giao diện và hệ thống plugin](05-giao-dien-va-plugin.md) | Thêm một thuật toán mới bằng cách nào? |
| [6. Hồi quy và SVM](06-hoi-quy-va-svm.md) | Linear, Logistic, Ridge, Lasso và SVM |
| [7. Cây quyết định và phân cụm](07-cay-va-phan-cum.md) | CART, XGBoost, K-Means và DBSCAN |
| [8. PCA và mạng nơ-ron](08-pca-va-mang-no-ron.md) | PCA, MLP và LeNet-5 |
| [9. Transformer](09-transformer.md) | Attention tính ra sao, từng con số? |
| [10. Kiểm thử và hiệu năng](10-kiem-thu-va-hieu-nang.md) | Vì sao tin được các con số trên màn hình? |
| [11. Bản đồ code](11-ban-do-code.md) | Muốn sửa cái này thì mở file nào? |
| [12. Thuật ngữ](12-thuat-ngu.md) | Từ này nghĩa là gì? |

## Nên đọc theo đường nào

**Chỉ có 30 phút.**
Đọc bài [1](01-tong-quan.md), rồi bài [2](02-kien-truc-va-luong-du-lieu.md), rồi phần "Cơ chế 1" đến "Cơ chế 4" của bài [4](04-phien-huy-va-tua-lai.md).

**Muốn học thuật toán.**
Bật app, mở một thuật toán, đọc phần tương ứng trong bài [6](06-hoi-quy-va-svm.md), [7](07-cay-va-phan-cum.md), [8](08-pca-va-mang-no-ron.md) hoặc [9](09-transformer.md), rồi tự kiểm tra các con số trong bài trên màn hình.

**Muốn hiểu và sửa code.**
Đọc bài [2](02-kien-truc-va-luong-du-lieu.md) đến [5](05-giao-dien-va-plugin.md) theo thứ tự, sau đó mở bài [11](11-ban-do-code.md) và đọc code theo danh sách ở đó.

**Chuẩn bị phỏng vấn.**
Đọc bài [4](04-phien-huy-va-tua-lai.md) và [10](10-kiem-thu-va-hieu-nang.md), rồi trả lời phần "Tự kiểm tra" ở cuối mỗi bài mà không nhìn đáp án.

## Năm ý quan trọng nhất

1. **Generator và `yield`** biến một thuật toán thành chuỗi bước có thể dừng lại giữa chừng.
2. **Số phiên và số revision** đảm bảo kết quả cũ không bao giờ hiện lên màn hình mới.
3. **ACK từng bước** giữ cho Python không chạy nhanh hơn mắt người xem.
4. **Bộ nhớ đệm hai tầng** cho phép tua lại mà không giữ mọi thứ trong trình duyệt.
5. **Đối chiếu với nguồn độc lập** là cách duy nhất để biết hình vẽ không nói dối.

## Tài liệu tham khảo bằng tiếng Anh

| Trang | Nội dung |
| --- | --- |
| [Model walkthroughs](reference/walkthroughs.md) | Các bước thử từng mô hình, kèm giá trị phải thấy |
| [Testing](reference/testing.md) | Mọi lệnh test và ý nghĩa của từng bài kiểm tra |
| [Performance](reference/performance.md) | Cách đo và kết quả hiệu năng |
| [Release notes 1.0.0](../RELEASE.md) | Nội dung bản phát hành và giới hạn đã biết |
