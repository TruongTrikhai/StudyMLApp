# 10. Kiểm thử và hiệu năng

## Vấn đề

App trực quan có một kiểu lỗi rất khó thấy: **hình vẫn đẹp nhưng sai**.
Chương trình không báo lỗi gì.
Người học thì tin vào hình.

Vì vậy test ở đây không chỉ hỏi "có chạy không".
Nó hỏi "con số trên màn hình có đúng không".

## Ba tầng test

| Tầng | Số test | Kiểm tra cái gì | Cần gì để chạy |
| --- | ---: | --- | --- |
| Python | 85 | Thuật toán, giao thức, phiên chạy, bộ nhớ | Chỉ cần Python |
| Giao diện, dạng unit | 34 | Giải mã frame, tua lại, hình học của từng scene | Chỉ cần Node |
| Trình duyệt | 61 | Bấm thật trên Chromium, đọc số trên màn hình | App đang chạy |

Nguồn: kết quả chạy ngày 2026-12-28 trên Windows 11, và trên Linux qua [GitHub Actions](https://github.com/TruongTrikhai/StudyMLApp/actions).

```shell
uv run --directory backend --locked python -m unittest discover -s tests
pnpm --filter studio-frontend test
pnpm --filter studio-frontend test:e2e
```

Lệnh thứ ba cần app đang chạy ở cửa sổ khác.
Lần đầu còn phải cài Chromium của Playwright, xem [trang kiểm thử](reference/testing.md#development-and-testing).

## Bốn ý hay trong cách test

### 1. So với nguồn độc lập

Tự viết Lasso rồi tự kiểm tra bằng chính code đó thì không chứng minh được gì.
Test so Ridge, Lasso, K-Means, DBSCAN và PCA với scikit-learn, vốn do người khác viết.
Riêng DBSCAN được so ở **mọi** vị trí của hai thanh trượt.

### 2. Dữ liệu đi qua cả hai ngôn ngữ

Python tạo gói tin, TypeScript giải mã.
Nếu một bên đổi định dạng mà quên bên kia, test sẽ đỏ.

### 3. Cố tình gây rắc rối

Test trình duyệt giữ lại một frame của phiên cũ, rồi thả nó vào ngay trước frame đầu tiên của phiên mới.
Màn hình phải bỏ qua nó.
Lỗi kiểu này rất hiếm khi tự xảy ra, nên phải tạo ra bằng tay.

### 4. Đo rò rỉ bộ nhớ

Test chuyển qua lại giữa SVM, LeNet và Transformer nhiều vòng.
Sau mỗi vòng nó gọi bộ dọn rác, rồi đếm texture, WebGL context và kết nối còn sót.
Số phải bằng 0.

## CI

Mỗi lần push, GitHub Actions chạy ba nhóm việc song song trên Linux:

- test Python với hai phiên bản 3.11 và 3.12;
- test giao diện, kiểm tra kiểu và build;
- bật app rồi chạy đủ 61 test trình duyệt.

Có một điểm khác với máy cá nhân.
File khóa thư viện chọn bản PyTorch CUDA nặng vài GB.
Máy của GitHub không có GPU, nên CI thay bằng bản CPU **cùng phiên bản**.
Các thư viện còn lại vẫn lấy đúng từ file khóa.

Xem [ci.yml](../.github/workflows/ci.yml).

## Sai số cho phép

Hai máy khác nhau có thể cho kết quả lệch ở chữ số cuối.
Mỗi phép so có một mức sai số riêng, và mức này được chọn theo từng phép tính.

| Phép so | Sai số cho phép |
| --- | ---: |
| Số dự đoán đúng, lớp dự đoán, nhãn cụm | 0, phải khớp hoàn toàn |
| Tỉ lệ phương sai của PCA | 0.0000001 |
| Loss của MLP | 0.000001 |
| Hệ số hồi quy, Ridge/Lasso, XGBoost, kernel LeNet | 0.000002 |
| Điểm số của Transformer | 0.00001 |

Nguồn: [bảng đối chiếu số](reference/testing.md#numerical-checks-for-the-eight-core-entries) và test [studio.e2e.mjs](../frontend/tests/studio.e2e.mjs).

## Hiệu năng

Số đo dưới đây lấy trên một máy Windows, CPU i5-12500H, GPU RTX 3050 Laptop.

| Trường hợp | FPS trong phiên | Thời gian đến kết quả đầu |
| --- | ---: | ---: |
| Hồi quy 1,200 điểm, 40 bước | 53.2 | 37.7 ms |
| SVM RBF 3D | 60.0 | 97.4 ms |
| MLP, 80 epoch | 60.0 | 42.5 ms |
| Transformer, phát lại token | 59.9 | 56.1 ms |

Nguồn: [trang hiệu năng](reference/performance.md#core-performance-baseline).

### Câu chuyện PCA: từ 35.5 lên 60 FPS

Bản đầu tiên hủy toàn bộ khung cảnh 3D mỗi khi bấm **Run model**, rồi tạo lại.
Mỗi lần chạy lại tốn 79 lệnh vẽ và phải biên dịch lại 8 chương trình shader.

Bản mới so kết quả mới với kết quả cũ.
Nếu giống nhau thì dùng lại khung cảnh.
Số lệnh vẽ còn 26.

FPS trong bài đo đầy đủ tăng từ 35.5 lên 60.0.
Nhưng khi đo riêng PCA, **cả hai bản đều đạt 60**.
Vì vậy không thể nói toàn bộ mức tăng là nhờ thay đổi này.
Điều chắc chắn chỉ là số lệnh vẽ đã giảm.

Đây là cách nói về hiệu năng đáng học theo: nêu cái đo được, và nói rõ cái chưa chứng minh được.

## Một bài học khi chạy test

Các test trình duyệt đợi tối đa 30 giây cho mỗi kết quả.
Nếu bạn chạy nhiều bộ test cùng lúc trên một máy đang bận, lần chạy 120 bước với 1,200 điểm có thể vượt hạn này.
Trình duyệt trong test vẽ bằng CPU, nên máy bận thì vẽ chậm.

Khi gặp lỗi `Timeout 30000ms exceeded`, hãy chạy riêng test đó trước khi đi tìm lỗi trong code.

## Giới hạn

- Hiệu năng chỉ được đo trên một máy.
- Chỉ test trên Chromium, chưa test Firefox và Safari.
- CI trên Linux không có GPU, nên đường chạy CUDA chỉ được kiểm tra trên máy cá nhân. Đường chạy MPS của Mac chưa được kiểm tra trên máy thật.

## Tự kiểm tra

1. Vì sao app trực quan cần kiểm tra số trên màn hình, không chỉ kiểm tra chương trình chạy được?

<details><summary>Xem đáp án</summary>

Vì hình có thể vẽ sai mà không báo lỗi, và người học không có cách nào biết.

</details>

2. Test "thả frame cũ vào phiên mới" chứng minh điều gì?

<details><summary>Xem đáp án</summary>

Trình duyệt bỏ qua frame có số phiên cũ, nên kết quả đến muộn không hiện nhầm lên mô hình mới.

</details>

3. CI dùng PyTorch khác máy cá nhân ở điểm nào?

<details><summary>Xem đáp án</summary>

Cùng phiên bản nhưng là bản CPU, vì máy của GitHub không có GPU và bản CUDA nặng vài GB.

</details>

4. Vì sao không khẳng định PCA nhanh hơn nhờ dùng lại khung cảnh?

<details><summary>Xem đáp án</summary>

Khi đo riêng, cả bản cũ và mới đều đạt 60 FPS. Chỉ số lệnh vẽ giảm là chắc chắn.

</details>

5. Test trình duyệt báo hết giờ khi máy đang bận. Nên làm gì trước?

<details><summary>Xem đáp án</summary>

Chạy riêng test đó. Nếu qua, nguyên nhân có thể chỉ là máy quá tải.

</details>

---

Bài trước: [9. Transformer](09-transformer.md) | Bài tiếp theo: [11. Bản đồ code](11-ban-do-code.md)
