# 3. Giao thức nhị phân

## Vấn đề

Mỗi bước, Python phải gửi khá nhiều số sang trình duyệt.
Cách dễ nhất là JSON, nhưng JSON viết số dưới dạng chữ.

Ví dụ đo thật: một bước của hồi quy với 1,200 điểm gồm 1,200 dự đoán và 3 chỉ số.

| Cách gửi | Kích thước một bước |
| --- | ---: |
| JSON | 24,238 byte |
| Frame nhị phân của project | 4,880 byte |

Cách đo: chạy runner rồi đóng gói cùng một bước theo hai cách.
Phần nhị phân dùng [pack_frame](../backend/app/protocol.py).

JSON lớn gấp khoảng 5 lần.
Trình duyệt còn phải đọc từng chữ số để đổi ngược thành số.

## Ý tưởng

Gửi thẳng các byte của mảng số, y như chúng nằm trong bộ nhớ.
Phía trước đặt một phần đầu ngắn để bên nhận biết: đây là phiên nào, bước nào, có mấy mảng, mỗi mảng hình dạng ra sao.

Trình duyệt chỉ cần tạo một `Float32Array` trỏ vào vùng byte đó.
Không có bước đổi chữ thành số, cũng không phải sao chép.

## Cấu trúc một frame

```text
┌───────────────────────────┐
│ Phong bì        16 byte   │  phiên nào, bước nào, bao nhiêu tensor
├───────────────────────────┤
│ Tensor 1: phần đầu        │  tên số, kiểu số, hình dạng
│ Tensor 1: dữ liệu         │  các số nằm liền nhau
├───────────────────────────┤
│ Tensor 2: phần đầu        │
│ Tensor 2: dữ liệu         │
└───────────────────────────┘
```

**Phong bì** luôn dài 16 byte.

| Vị trí | Độ dài | Ý nghĩa |
| ---: | ---: | --- |
| 0 | 2 | Số nhận dạng `0x4D56`, để biết đây đúng là frame của app |
| 2 | 1 | Phiên bản giao thức, hiện là 2 |
| 3 | 1 | Để trống, phải bằng 0 |
| 4 | 2 | Số tensor |
| 6 | 2 | Để trống, phải bằng 0 |
| 8 | 4 | Số phiên |
| 12 | 4 | Số bước |

**Phần đầu của mỗi tensor** dài ít nhất 16 byte, cộng thêm hình dạng.

| Độ dài | Ý nghĩa |
| ---: | --- |
| 4 | Tên số của tensor, ví dụ 1 là dự đoán, 2 là chỉ số |
| 1 | Kiểu số: 0 là `u8`, 1 là `u16`, 2 là `f32` |
| 1 | Số chiều, từ 1 đến 4 |
| 1 | Cờ: 1 nếu có kèm giá trị nhỏ nhất và lớn nhất |
| 1 | Để trống |
| 4 | Độ dài phần đầu |
| 4 | Độ dài dữ liệu |
| 4 mỗi chiều | Kích thước từng chiều |
| 8 nếu có cờ | Giá trị nhỏ nhất và lớn nhất |

Nguồn: [protocol.py](../backend/app/protocol.py), hai dòng `_ENVELOPE` và `_TENSOR_HEADER`.

## Ví dụ minh họa: đọc một frame thật

Mục **Sample session** trong app tính trung bình của 2, 4, 6, 8, 10.
Frame kết quả dài 96 byte.
Dưới đây là toàn bộ frame, viết theo nhóm 4 byte ở hệ 16.

```text
Phong bì
564d0200  02000000  01000000  00000000
  │          │         │         └ bước 0
  │          │         └ phiên 1
  │          └ có 2 tensor
  └ số nhận dạng 4D56, phiên bản 2

Tensor 1
01000000  02010000  18000000  14000000  05000000  00000000
  │         │         │         │         │         └ đệm
  │         │         │         │         └ hình dạng: 5 phần tử
  │         │         │         └ dữ liệu dài 0x14 = 20 byte
  │         │         └ phần đầu dài 0x18 = 24 byte
  │         └ kiểu f32, 1 chiều
  └ tensor số 1
00000040  00008040  0000c040  00000041  00002041  00000000
   2.0       4.0       6.0       8.0      10.0      đệm

Tensor 2
02000000  02010000  18000000  04000000  01000000  00000000
0000c040  00000000
   6.0      đệm
```

Hãy để ý số `2` trong "02000000".
Byte nhỏ đứng trước.
Kiểu sắp xếp này gọi là **little-endian**, và CPU của gần như mọi máy tính cá nhân hiện nay đều dùng nó.

Tổng độ dài: 16 + (24 + 24) + (24 + 8) = 96.

## Vì sao có các byte đệm

`Float32Array` chỉ được đặt ở vị trí chia hết cho 4.
Đặt sai vị trí, trình duyệt báo lỗi ngay.

Project đệm thêm số 0 để mọi phần đều bắt đầu ở vị trí chia hết cho 8.
Nhờ vậy có thể tạo mảng trỏ thẳng vào dữ liệu nhận được:

```ts
const values = new type.view(buffer, payloadOffset, elements)
```

Không có byte đệm thì phải sao chép dữ liệu ra chỗ khác trước khi dùng.

## Ba kiểu số

| Kiểu | Byte mỗi số | Dùng khi nào |
| --- | ---: | --- |
| `f32` | 4 | Mặc định: trọng số, dự đoán, tọa độ |
| `u8` | 1 | Nhãn nhỏ, mặt nạ, chuỗi JSON mô tả, feature map đã nén |
| `u16` | 2 | Chứa số thực 16 bit. Giao thức và shader đọc được, nhưng hiện chưa runner nào gửi kiểu này |

## Nén feature map xuống 8 bit

Feature map của LeNet chỉ dùng để tô màu.
Mắt người không phân biệt được chênh lệch rất nhỏ giữa hai màu.
Vì vậy mỗi giá trị được nén từ 4 byte xuống 1 byte.

Cách nén: lấy giá trị nhỏ nhất `low` và lớn nhất `high` của cả lớp, chia khoảng đó thành 255 nấc, rồi lưu số thứ tự của nấc gần nhất.

Ví dụ lấy từ lớp `conv1` với ảnh số 7:

- `low = -1.540246`, `high = 1.667454`;
- một nấc rộng khoảng 0.01258;
- ô ở giữa có giá trị thật 0.171400, sau khi nén rồi giải nén là 0.170527;
- sai số 0.000872, nhỏ hơn nửa nấc là 0.006290.

Giao diện hiện bảng **8-bit decoding check** với đúng các con số này.
Người học thấy được cái giá của việc nén.

Các phép tính minh họa kernel **không** dùng bản nén.
Chúng dùng một bản `f32` gửi kèm, nên tổng khớp với PyTorch đến khoảng 8 chữ số thập phân.

Xem [quantize_activation](../backend/app/torch_runtime.py) và [tensorScene.ts](../frontend/src/core/scene/tensorScene.ts).

## Một chi tiết tinh tế: ngưỡng của cây quyết định

CART chọn ngưỡng chia ở giữa hai giá trị dữ liệu.
Ngưỡng này được scikit-learn lưu bằng số 64 bit.
Giao thức lại chỉ có số 32 bit.

Ví dụ hai điểm nằm sát nhau:

- `a = 1.0000001192` và `c = 1.0000002384`;
- ngưỡng ở giữa là 1.0000001788, nên `c` lớn hơn ngưỡng và đi sang phải;
- làm tròn ngưỡng về 32 bit thì nó thành đúng 1.0000002384, bằng `c`;
- lúc này điều kiện `c ≤ ngưỡng` lại đúng, và `c` đi sang trái. Sai!

Cách giải quyết: gửi nguyên 8 byte của số 64 bit dưới dạng tensor `u8` có hình dạng `[số nút, 8]`.
Trình duyệt ghép lại bằng `getFloat64`.

Xem [cart.py](../backend/app/runners/cart.py) và [tree.ts](../frontend/src/plugins/cart/tree.ts).

## Kiểm tra ở cả hai đầu

`pack_frame` từ chối đóng gói nếu độ dài dữ liệu không khớp hình dạng.
`decodeFrame` kiểm tra lại từ đầu: số nhận dạng, phiên bản, độ dài, byte đệm phải bằng 0, và không được thừa byte nào ở cuối.

Nghe có vẻ thừa vì cả hai đầu đều do mình viết.
Nhưng nếu một đầu bị sửa sai, lỗi sẽ hiện ngay tại chỗ với thông báo rõ ràng.
Không có bước kiểm tra này, app sẽ âm thầm vẽ sai.

Để hai đầu luôn khớp nhau, test của TypeScript giải mã các gói tin **do Python tạo ra**.
File chung là [protocol-v2.json](../tests/fixtures/protocol-v2.json).

## Giới hạn

- Code giải mã giả định CPU là little-endian. Trên máy big-endian kết quả sẽ sai, nhưng các máy mà Chromium hỗ trợ đều là little-endian.
- Dữ liệu không được nén thêm bằng gzip. Khi chạy trong cùng một máy, băng thông không phải điểm nghẽn.

## Tự kiểm tra

1. Vì sao frame nhị phân nhỏ hơn JSON nhiều lần?

<details><summary>Xem đáp án</summary>

Mỗi số `f32` luôn tốn 4 byte. JSON viết số thành chữ, mỗi số tốn khoảng 20 ký tự.

</details>

2. Byte đệm giải quyết điều gì?

<details><summary>Xem đáp án</summary>

Nó đưa dữ liệu về vị trí chia hết cho 8, để `Float32Array` trỏ thẳng vào vùng nhớ nhận được mà không cần sao chép.

</details>

3. Vì sao feature map được nén còn trọng số kernel thì không?

<details><summary>Xem đáp án</summary>

Feature map chỉ dùng để tô màu nên sai lệch nhỏ không thấy được. Trọng số kernel dùng để tính lại kết quả và so với PyTorch nên cần đủ độ chính xác.

</details>

4. Ngưỡng của CART được gửi thế nào khi giao thức không có số 64 bit?

<details><summary>Xem đáp án</summary>

Gửi nguyên 8 byte dưới dạng tensor `u8`, rồi trình duyệt đọc lại bằng `getFloat64`.

</details>

5. Số phiên trong phong bì dùng để làm gì?

<details><summary>Xem đáp án</summary>

Để trình duyệt bỏ qua frame thuộc phiên cũ đến muộn. Bài 4 nói kỹ hơn.

</details>

---

Bài trước: [2. Kiến trúc và luồng dữ liệu](02-kien-truc-va-luong-du-lieu.md) | Bài tiếp theo: [4. Phiên chạy, hủy và tua lại](04-phien-huy-va-tua-lai.md)
