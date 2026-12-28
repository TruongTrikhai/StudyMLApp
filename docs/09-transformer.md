# 9. Transformer

Đây là kiến trúc đứng sau các mô hình ngôn ngữ hiện nay.
App dùng một bản thật nhưng rất nhỏ, đủ để bạn kiểm tra từng con số bằng tay.

## Bài toán

Câu là một dãy từ, và nghĩa của một từ phụ thuộc các từ khác.
Mạng nơ-ron thường nhận đầu vào có kích thước cố định, và không biết từ nào nên nhìn từ nào.

**Attention** giải quyết điều đó.
Mỗi từ tự hỏi: "Trong các từ kia, tôi nên chú ý từ nào, bao nhiêu phần?"

## Mô hình trong app

| Thành phần | Giá trị |
| --- | --- |
| Từ vựng | 6 token: `<pad>`, `<bos>`, `<eos>`, `red`, `fox`, `runs` |
| Kích thước vector | 8 |
| Số head | 2, mỗi head dùng 4 tọa độ |
| Số lớp | 1 encoder và 1 decoder |
| Lớp feedforward | 16 |
| Tổng tham số | 1,606 |

Nguồn: [vanilla-transformer.py](../backend/app/runners/vanilla-transformer.py) và `config` trong [transformer-reference.json](../tests/fixtures/transformer-reference.json).
Số tham số được đếm bằng `sum(p.numel() for p in model.parameters())`.

**Encoder** đọc câu nguồn `red fox runs <eos> <pad>`.
**Decoder** nhận phần đã viết `<bos> runs fox red`, tức là câu đảo ngược.

Mô hình **chưa được train**.
Trọng số sinh từ seed 36.
Vì vậy đừng tìm ý nghĩa ngôn ngữ trong kết quả.
Hãy xem *cơ chế* tính toán, vốn giống hệt ở mô hình lớn.

## Từ chữ thành vector

Mỗi token có một vector 8 số, gọi là **embedding**.
Vector được nhân với `√8`, rồi cộng thêm **mã vị trí**.

Vì sao cần mã vị trí?
Attention tự nó không biết thứ tự.
Không có mã vị trí, "red fox" và "fox red" sẽ cho cùng một tập kết quả.

## Q, K và V

Mỗi token tạo ra ba vector bằng ba phép nhân ma trận.

- **Query (Q)**: tôi đang tìm gì?
- **Key (K)**: tôi có gì để người khác tìm thấy?
- **Value (V)**: nếu được chú ý, tôi đưa ra nội dung gì?

Giống như tìm sách trong thư viện: query là câu hỏi, key là nhãn trên gáy sách, value là nội dung bên trong.

## Ví dụ minh họa: năm bước, từng con số

Chọn **Decoder self-attention**, **Head 0**, **Query token 1 · runs**.
App hiện đúng các số dưới đây.

![Attention của token runs trong head 0](images/transformer.png)

**Bước 1. Tích vô hướng.** Nhân query của `runs` với key của từng token.

| Key | Điểm thô |
| --- | ---: |
| `<bos>` | 0.0686 |
| `runs` | 0.4364 |
| `fox` | 0.0125 |
| `red` | 0.6316 |

**Bước 2. Chia tỉ lệ.** Chia cho `√4 = 2`, vì mỗi head có 4 tọa độ.
Vector càng dài thì tích vô hướng càng dễ lớn.
Softmax gặp số quá lớn sẽ dồn gần hết trọng số vào một chỗ và khó học.

**Bước 3. Che tương lai.** Hai token `fox` và `red` đứng **sau** `runs`.
Điểm của chúng bị đổi thành −∞.

**Bước 4. Softmax.** Biến điểm thành tỉ lệ có tổng bằng 1.

| Key | Trọng số |
| --- | ---: |
| `<bos>` | 0.4542 |
| `runs` | 0.5458 |
| `fox` | 0 |
| `red` | 0 |

**Bước 5. Cộng có trọng số.** Lấy 0.4542 phần value của `<bos>` cộng 0.5458 phần value của `runs`.
Kết quả là `[−0.549, −0.644, 0.895, −0.270]`, đầu ra của head này.

Hãy nhìn lại bước 1.
`red` có điểm **cao nhất**.
Không có mặt nạ, token `runs` sẽ chú ý nhiều nhất tới một từ ở tương lai.
Ví dụ này cho thấy rõ mặt nạ quan trọng thế nào.

## Vì sao phải che tương lai

Khi train, ta đưa cả câu đúng vào decoder cùng lúc cho nhanh.
Mỗi vị trí phải đoán từ kế tiếp.
Nếu nhìn được phía sau, nó chỉ cần chép đáp án.
Tới lúc dùng thật, phía sau chưa có gì, nên mô hình sẽ thất bại.

App kiểm tra điều này và hiện dòng "Maximum absolute weight on future keys **0**".

## Ba nơi dùng attention

| Loại | Q lấy từ | K và V lấy từ | Che cái gì |
| --- | --- | --- | --- |
| Encoder self-attention | Câu nguồn | Câu nguồn | Token đệm `<pad>` |
| Decoder self-attention | Phần đã viết | Phần đã viết | Các token phía sau và `<pad>` |
| Cross-attention | Phần đã viết | Đầu ra của encoder | `<pad>` của câu nguồn |

Cross-attention là chỗ decoder "nhìn lại" câu nguồn.

## Nhiều head để làm gì

Mỗi head có bộ Q, K, V riêng, nên nhìn câu theo một cách riêng.
Với cùng query `runs`:

- head 0 chú ý nhiều nhất tới chính `runs`, 0.5458;
- head 1 chú ý nhiều nhất tới `<bos>`, 0.5772.

Kết quả các head được nối lại rồi trộn bằng một phép nhân ma trận.

## Phát lại từng token

Bộ mẫu **Replay decoder prefixes** chạy decoder bốn lần, với phần đã viết dài dần từ 1 đến 4 token.
Encoder chỉ chạy **một lần**, vì câu nguồn không đổi.

Kéo thanh thời gian, bạn thấy bảng attention lớn dần thêm một hàng và một cột.
Các hàng cũ không đổi, vì token cũ không nhìn thấy token mới.

Ý này là nền tảng của **KV cache** trong các mô hình ngôn ngữ lớn: key và value của token cũ không đổi, nên có thể giữ lại thay vì tính lại.
App không cài KV cache.
Nó tính lại từ đầu ở mỗi bước cho đơn giản.

## Đầu ra

Decoder cho mỗi vị trí 6 điểm số, một điểm cho mỗi token trong từ vựng.
Ở vị trí cuối, điểm của `red` là 0.6431.
Điểm cao nhất lại thuộc về `<bos>`, 1.3297.
Mô hình chưa train nên điều này là bình thường.

## Kiểm chứng

App kiểm tra hai lần, theo hai cách độc lập.

1. **So với bản lưu.** Bộ nhớ encoder, trạng thái decoder và điểm số được so với một lần chạy CPU đã lưu trong file. Sai số cho phép là 0.00001.
2. **Tự tính lại.** Trình duyệt lấy Q và K, tự làm bốn bước đầu, rồi so với trọng số PyTorch gửi về. Sai số cho phép là 0.000001.

Ngoài ra, một test đổi token ở tương lai rồi kiểm tra đầu ra của các token phía trước không đổi.

Cách thứ hai có ích vì nó chứng minh các bước hiện trên màn hình **thật sự** dẫn tới kết quả của PyTorch.

Xem [forward.ts](../frontend/src/plugins/vanilla-transformer/forward.ts).

## Chi tiết code: lấy Q, K, V ở đâu

PyTorch không trả Q, K, V ra ngoài.
Code dùng hai hook:

- hook trước khi chạy: yêu cầu PyTorch trả trọng số của **từng head**, thay vì trung bình;
- hook sau khi chạy: lấy ma trận trọng số bên trong lớp attention, tự nhân ra Q, K, V.

Độ dày của mỗi tia sáng trên hình tỉ lệ với trọng số.
Tia dày gấp đôi nghĩa là trọng số gấp đôi.

## Giới hạn

- Tối đa 32 token mỗi bên.
- Không train, không sinh văn bản, không có tokenizer.
- Dùng post-norm như bài báo gốc năm 2017. Nhiều mô hình mới dùng pre-norm.
- Luôn chạy CPU, vì phải so với bản lưu từ CPU.

## Tự kiểm tra

1. Vì sao cần mã vị trí?

<details><summary>Xem đáp án</summary>

Attention không biết thứ tự các token. Mã vị trí đưa thông tin thứ tự vào vector.

</details>

2. Vì sao chia cho căn bậc hai của số tọa độ?

<details><summary>Xem đáp án</summary>

Để điểm không quá lớn khi vector dài. Điểm quá lớn làm softmax dồn hết vào một token và khó học.

</details>

3. Trong ví dụ, token nào có điểm thô cao nhất, và vì sao trọng số của nó lại bằng 0?

<details><summary>Xem đáp án</summary>

`red`, với 0.6316. Nó đứng sau `runs` nên bị mặt nạ nhân quả đổi thành −∞ trước softmax.

</details>

4. Cross-attention lấy Q, K, V từ đâu?

<details><summary>Xem đáp án</summary>

Q từ decoder, còn K và V từ đầu ra của encoder.

</details>

5. Vì sao khi thêm token mới, các hàng attention cũ của decoder không đổi?

<details><summary>Xem đáp án</summary>

Mặt nạ nhân quả không cho token cũ nhìn token đứng sau. Token mới vì thế không ảnh hưởng tới chúng.

</details>

---

Bài trước: [8. PCA và mạng nơ-ron](08-pca-va-mang-no-ron.md) | Bài tiếp theo: [10. Kiểm thử và hiệu năng](10-kiem-thu-va-hieu-nang.md)
