# 4. Phiên chạy, hủy và tua lại

Đây là phần khó nhất của project, và cũng là phần đáng kể nhất khi đi phỏng vấn.
Thuật toán thì thư viện đã lo.
Việc giữ cho hình luôn đúng khi người dùng bấm lung tung là việc của bạn.

## Vấn đề

Hãy tưởng tượng chuỗi thao tác sau, tất cả trong một giây:

1. bấm **Run model** cho SVM;
2. chưa xong đã kéo thanh `C`;
3. rồi đổi sang LeNet-5.

Ba câu hỏi xuất hiện:

- Python còn đang tính SVM, làm sao dừng nó?
- Kết quả SVM cũ đến muộn, làm sao để nó không hiện lên màn hình LeNet?
- Người dùng muốn xem lại bước trước, dữ liệu lấy ở đâu?

Project trả lời bằng bốn cơ chế: số phiên, số phiên bản, hủy có hợp tác, và bộ nhớ đệm hai tầng.

## Cơ chế 1: số phiên

Mỗi lần chạy có một số phiên mới, luôn tăng.
Mọi frame đều mang số này trong phong bì.

Trình duyệt chỉ cần một dòng để loại frame lạ:

```ts
if (buffer.byteLength >= 16 && new DataView(buffer).getUint32(8, true) !== activeId) return null
```

Dòng này đọc 4 byte ở vị trí 8, tức là số phiên.
Nó làm việc đó **trước khi** giải mã phần còn lại.

Bộ đếm nằm ở mức toàn cục, không nằm trong từng plugin.
Nếu mỗi plugin tự đếm từ 1, phiên 1 của LeNet sẽ trùng với phiên 1 của SVM.

Xem [identity.ts](../frontend/src/core/session/identity.ts).

## Cơ chế 2: số phiên bản khi kéo thanh trượt

Kéo thanh trượt không cần mở kết nối mới.
Trình duyệt gửi `UPDATE_PARAMS`, và số `revision` tăng thêm 1.

Phía Python, `update()` làm ba việc: ghi tham số mới, tăng `revision`, bật cờ dừng.
Vòng lặp `run_revisions` thấy số đã đổi thì chạy lại với tham số **mới nhất**.

Ví dụ minh họa: bạn kéo `C` qua 2, 3, 4, 5 khi Python đang bận với giá trị 2.
Khi phép tính cũ dừng, Python chạy luôn với 5.
Các giá trị 3 và 4 bị bỏ qua, vì không ai cần xem chúng nữa.

Phía trình duyệt còn một lớp giảm tải.
Khi kéo liên tục, nó đợi 80 ms không có thay đổi mới rồi mới gửi.
Kỹ thuật này gọi là **debounce**.

Mỗi plugin chọn một trong hai cách phản ứng.

| Cách | Khi nào gửi | Plugin |
| --- | --- | --- |
| `live-debounced` | Trong lúc kéo, sau 80 ms ngừng tay | Regression, Ridge/Lasso, CART, K-Means, DBSCAN |
| `commit-on-release` | Khi thả chuột | SVM, XGBoost |

Nguồn: trường `sliderInteractionMode` trong [các file index.ts](../frontend/src/plugins).
PCA, MLP, LeNet-5 và Transformer không có thanh trượt tham số mô hình, nên không nằm trong bảng.

### Chạy lại chỉ lấy bước cuối

Khi `revision` lớn hơn 0, Python chỉ gửi **bước cuối cùng**.
Lúc kéo thanh trượt, bạn muốn thấy kết quả ngay, chưa cần xem lại quá trình.

Vì vậy app hiện dòng "Final step only. Select Run model to record the full history."
Bấm **Run model** thì đủ các bước sẽ được ghi lại.

## Cơ chế 3: hủy có hợp tác

Python không có cách an toàn để giết một thread đang chạy.
Vì vậy project dùng một lá cờ `threading.Event`.
Bên muốn dừng thì phất cờ.
Bên đang chạy tự nhìn cờ ở những điểm an toàn rồi dừng.

```python
for step in range(options.epochs + 1):
    if self.cancel_event.is_set():
        return
```

Giới hạn cần biết: cờ không ngắt được giữa một lệnh của thư viện.
Nếu `SVC.fit()` đang chạy, app phải đợi nó xong rồi mới dừng.
Đó là lý do có giới hạn 3,000 điểm cho kernel RBF.
Giới hạn này giữ cho thời gian đợi ngắn.

Riêng phần chấm điểm lưới của SVM được chia thành từng khối 512 điểm.
Giữa các khối, code nhìn cờ một lần.

## Cơ chế 4: xin từng bước một

Python gửi một frame rồi dừng ở dòng này:

```python
await self.credit.wait()
```

Nó chỉ đi tiếp khi trình duyệt gửi `ACK` với đúng số bước đang đợi.
Mỗi `ACK` giống như một tấm vé cho phép gửi thêm một bước.
Trong tài liệu kỹ thuật, cách này gọi là **flow control theo credit**, hoặc **backpressure**.

Lợi ích:

- bấm **Pause** thì trình duyệt ngừng phát vé, Python tự ngừng tính;
- bộ nhớ không phình ra vì không có hàng đợi frame;
- tốc độ phát 0.25× đến 4× chỉ là chuyện trình duyệt phát vé nhanh hay chậm.

## Tua lại: hai tầng bộ nhớ

Muốn tua lại thì phải giữ các bước cũ ở đâu đó.
Giữ hết trong trình duyệt thì tốn bộ nhớ nếu mỗi bước đều lớn.
Project chia frame thành hai loại theo kích thước.

| Loại | Kích thước | Giữ ở đâu | Giữ bao nhiêu |
| --- | --- | --- | --- |
| Nhẹ | Không quá 4,096 byte | Trình duyệt | 500 bước gần nhất |
| Nặng | Trên 4,096 byte | Python | 64 bước gần nhất |

Nguồn: `LIGHT_FRAME_BYTES` và `HEAVY_CACHE_STEPS` trong [session.py](../backend/app/session.py); số 500 trong [playback.ts](../frontend/src/core/playback/playback.ts).

Vài kích thước đo thật:

| Trường hợp | Byte mỗi bước | Loại |
| --- | ---: | --- |
| Hồi quy 7 điểm | 112 | Nhẹ |
| MLP, bước cuối | 1,032 | Nhẹ |
| Transformer, chạy đủ | 2,864 | Nhẹ |
| Hồi quy 1,200 điểm | 4,880 | Nặng |
| SVM 36 điểm, có lưới 81 × 81 | 26,592 | Nặng |
| LeNet-5, một ảnh | 61,072 | Nặng |

Nguồn: đo bằng `pack_frame` trên các bộ dữ liệu mẫu.

### Khi tua về một bước nặng

1. Trình duyệt chỉ nhớ *số* của bước nặng, không nhớ nội dung.
2. Nó gửi `GET_SNAPSHOT` với số bước.
3. Python tìm trong 64 frame gần nhất rồi gửi lại nguyên văn.
4. Nếu bước đó đã bị đẩy ra, Python trả `SNAPSHOT_MISS`.

### Ví dụ minh họa: hồi quy 1,200 điểm, 120 bước

Có 121 trạng thái, từ bước 0 đến bước 120.
Python giữ 64 trạng thái cuối, tức là bước 57 đến 120.
Bước 0 đến 56 đã mất.

Giao diện vẽ phần đó thành **vạch sọc** và ghi "Steps 0–56 are locked".
Nút **Step back** tự khóa khi bạn đứng ở bước 57.
Muốn xem lại từ đầu thì bấm **Restart from step 0** để tính lại.

Cách này thành thật với người dùng.
App nói rõ cái gì không còn, thay vì để họ kéo vào một khoảng trống.

### Vì sao tua lại không tính lại từ đầu

Tính lại đến bước 57 cũng ra kết quả giống hệt, vì mọi thứ dùng seed cố định.
Nhưng với mô hình chậm, mỗi lần kéo thanh thời gian sẽ phải đợi.
Giữ sẵn 64 frame tốn rất ít.
Với hồi quy 1,200 điểm, chúng chiếm 312,320 byte, chưa tới một phần ba MB.

## Đứng ở đâu trên thanh thời gian

`Playback` phân biệt ba con số:

- `latest`: bước mới nhất đã nhận;
- `target`: bước người dùng **muốn** xem;
- `cursor`: bước **đang hiện** trên màn hình.

Vì sao cần cả `target` và `cursor`?
Khi tua về một bước nặng, frame chưa về ngay.
Trong lúc đợi, `target` đã đổi còn `cursor` vẫn ở bước cũ.
Nếu người dùng kéo tiếp qua mười bước khác, code chỉ cần tải bước cuối cùng họ dừng lại.

## Trạng thái của một lần chạy

```mermaid
stateDiagram-v2
    [*] --> connecting: Run model
    connecting --> computing
    computing --> streaming: có frame đầu
    streaming --> done: hết bước
    streaming --> updating: kéo thanh trượt
    done --> updating: kéo thanh trượt
    updating --> computing
    computing --> cancelling: Cancel run
    streaming --> cancelling: Cancel run
    cancelling --> cancelled
    connecting --> error
    computing --> error
    streaming --> error
```

Sơ đồ lược bớt trạng thái `restarting`, xuất hiện khi bấm **Restart from step 0**.

Khi có lỗi, hình cũ bị xóa.
Để hình cũ ở lại cạnh một thông báo lỗi dễ khiến người học hiểu nhầm.

## Dọn dẹp khi rời đi

Đóng kết nối, đổi thuật toán hay tắt tab đều dẫn đến `SessionManager.close()`.
Nó phất cờ dừng, xóa bộ nhớ đệm và đợi thread kết thúc.

Trình duyệt giải phóng texture và WebGL context.
Chromium chỉ cho mở một số lượng giới hạn WebGL context cùng lúc, nên quên dọn sẽ làm hình mới không vẽ được.

Project từng gặp một lỗi thật ở đây.
`OrbitControls` của Three.js gỡ bộ lắng nghe bàn phím **sau khi** canvas đã rời khỏi trang, nên gỡ không trúng chỗ.
Mỗi lần đổi hình lại rò thêm một bộ lắng nghe.
Bản vá nằm ở [patches/three@0.180.0.patch](../patches/three@0.180.0.patch).

## Tự kiểm tra

1. Số phiên và số `revision` khác nhau thế nào?

<details><summary>Xem đáp án</summary>

Số phiên đổi khi bắt đầu một lần chạy mới. `revision` tăng khi chỉ đổi tham số trong cùng một phiên, không cần mở kết nối mới.

</details>

2. Vì sao Python không dừng được ngay khi `SVC.fit()` đang chạy?

<details><summary>Xem đáp án</summary>

Hủy là hợp tác: code phải tự kiểm tra cờ. Trong lúc thư viện đang chạy, không có dòng code nào của project để kiểm tra.

</details>

3. Hồi quy 1,200 điểm chạy 120 bước. Tua được về những bước nào, vì sao?

<details><summary>Xem đáp án</summary>

Bước 57 đến 120. Mỗi frame dài 4,880 byte nên thuộc loại nặng, và Python chỉ giữ 64 frame nặng gần nhất.

</details>

4. Bấm **Pause** thì Python có tiếp tục tính không?

<details><summary>Xem đáp án</summary>

Không. Trình duyệt ngừng gửi `ACK`, nên Python đứng đợi ở `credit.wait()`.

</details>

5. Vì sao kéo thanh trượt chỉ cho bước cuối?

<details><summary>Xem đáp án</summary>

Để phản hồi nhanh. Khi `revision > 0`, runner vẫn chạy đủ nhưng chỉ gửi bước cuối. Muốn có đủ các bước thì bấm **Run model**.

</details>

---

Bài trước: [3. Giao thức nhị phân](03-giao-thuc-nhi-phan.md) | Bài tiếp theo: [5. Giao diện và hệ thống plugin](05-giao-dien-va-plugin.md)
