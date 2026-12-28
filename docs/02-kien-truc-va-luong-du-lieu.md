# 2. Kiến trúc và luồng dữ liệu

Bài này đi theo một cú bấm **Run model** từ đầu đến cuối.
Hiểu được đường đi này, bạn sẽ đọc được phần lớn code.

## Hai chương trình, một cuộc nói chuyện

```mermaid
flowchart LR
    subgraph B["Trình duyệt · cổng 5173"]
        UI["PluginStudio<br/>thanh trượt, bài học"]
        LS["LiveSession<br/>+ Playback"]
        SC["Scene<br/>Canvas, SVG, WebGL"]
        UI --> LS --> SC
    end
    subgraph P["Python · cổng 8000"]
        WS["FastAPI /ws"]
        SM["SessionManager"]
        R["Runner<br/>NumPy, scikit-learn,<br/>XGBoost, PyTorch"]
        WS --> SM --> R
    end
    LS -- "lệnh JSON" --> WS
    SM -- "trạng thái JSON<br/>+ frame nhị phân" --> LS
```

**Trình duyệt** viết bằng React và TypeScript, chạy trên cổng 5173.
Nó lo giao diện, hình vẽ và việc tua lại.

**Python** dùng FastAPI, chạy trên cổng 8000.
Nó lo tính toán.

## Vì sao tách làm hai

Có thể viết hết bằng JavaScript cho gọn.
Nhưng khi đó phải tự viết lại SVM, XGBoost và PyTorch.
Người học sẽ xem một bản mô phỏng, không phải thư viện họ dùng ngoài đời.

Cũng có thể viết hết bằng Python, ví dụ với Matplotlib.
Nhưng như vậy khó có hình 3D xoay được, thanh tua và liên kết giữa công thức với hình.

Tách đôi giữ được điểm mạnh của cả hai bên.
Cái giá phải trả là cần một giao thức để hai bên nói chuyện.
Phần khó nhất của project nằm ở đó.

## Vì sao dùng WebSocket

HTTP thông thường theo kiểu hỏi một câu, trả lời một câu.
App lại cần Python **chủ động gửi** nhiều bước, còn trình duyệt có thể ngắt giữa chừng.

WebSocket mở một đường dây hai chiều và giữ nó mở.
Cả hai bên gửi lúc nào cũng được.
Tin nhắn đến đúng thứ tự gửi.
Tính chất "đúng thứ tự" này được code dựa vào nhiều lần.

HTTP vẫn được dùng cho một việc: `/api/health` để kiểm tra Python đã sẵn sàng chưa.

## Theo dấu một cú bấm

### Bước 1. Trình duyệt mở kết nối và gửi START

`LiveSession.start()` tạo một số hiệu phiên mới, mở WebSocket rồi gửi:

```json
{"type": "START", "algo_id": "linear-regression", "session_id": 1,
 "dataset": [[-3, -5], [-2, -3]], "params": {"learning_rate": 0.18, "epochs": 40}, "seed": 0}
```

Trong ví dụ, `dataset` được rút ngắn còn hai điểm.

### Bước 2. Python kiểm tra trước khi tin

`main.py` làm ba việc kiểm tra theo thứ tự.

1. **Nguồn gốc.** Header `Origin` phải là `http://127.0.0.1:5173` hoặc `http://localhost:5173`. Sai thì đóng kết nối với mã 1008.
2. **Phiên bản.** Trình duyệt phải xin giao thức `mlviz.v2` thì mới nhận được frame nhị phân.
3. **Hình dạng lệnh.** Pydantic kiểm tra từng trường. Lệnh lạ hoặc thiếu trường sẽ bị đóng kết nối.

Vì sao cần kiểm tra `Origin` khi app chỉ chạy trên máy cá nhân?
Bởi vì mọi trang web bạn mở đều có thể thử kết nối tới `127.0.0.1:8000`.
Quy tắc CORS vốn chặn HTTP khác nguồn không áp dụng cho WebSocket.
Kiểm tra `Origin` khiến trang web lạ không dùng được Python của bạn.

### Bước 3. Tìm đúng runner

`load_runner("linear-regression")` nạp file `backend/app/runners/linear-regression.py` và lấy lớp `Runner` trong đó.
Tên plugin chính là tên file, nên không cần bảng đăng ký.

Tên được kiểm tra bằng biểu thức chính quy trước khi nạp.
Nhờ vậy, một chuỗi như `../../etc` không thể lọt vào lệnh import.

Dấu gạch ngang trong tên file là cố ý.
Python không cho viết `import linear-regression`, nhưng `import_module` thì nạp được.

### Bước 4. Runner sinh ra từng bước

Mỗi runner có một hàm `steps()` dùng `yield`.
Ý tưởng của hồi quy tuyến tính, đã lược bớt:

```python
for step in range(options.epochs + 1):
    predicted = z @ weights + bias
    yield [Tensor(1, ...), Tensor(2, ...)]   # gửi trạng thái, rồi TẠM DỪNG ở đây
    weights -= rate * (z.T @ residual) / y.size
```

`yield` biến hàm thành một generator.
Nó chạy đến `yield`, trả kết quả, rồi đứng yên cho đến khi có người gọi `next()`.
Nhờ vậy, "gửi một bước, đợi, rồi tính bước sau" trở nên rất tự nhiên.

### Bước 5. SessionManager điều phối

`SessionManager` gọi `next()` trong một thread riêng.
Nếu gọi ngay trên vòng lặp chính, một phép `fit()` nặng sẽ khóa cả server và lệnh **Cancel** không vào được.

Với mỗi bước, nó gửi frame rồi đợi tín hiệu xác nhận từ trình duyệt.

### Bước 6. Trình duyệt giải mã và vẽ

`LiveSession` nhận gói nhị phân, kiểm tra số phiên và giải mã thành các mảng số.
`Playback` quyết định có hiện bước đó ngay không.
Scene nhận frame và vẽ.
Sau 120 ms ở tốc độ 1×, trình duyệt gửi `ACK` để xin bước tiếp.

### Bước 7. Kết thúc

Generator hết bước.
Python gửi trạng thái `done`.
Giao diện hiện **Complete · Step 40**.

## Sơ đồ tuần tự

```mermaid
sequenceDiagram
    participant T as Trình duyệt
    participant S as SessionManager
    participant R as Runner (thread)
    T->>S: START (phiên 1)
    S->>T: STATUS computing
    S->>R: next()
    R-->>S: bước 0
    S->>T: STATUS streaming
    S->>T: frame bước 0
    Note over T: vẽ, đợi 120 ms
    T->>S: ACK bước 0
    S->>R: next()
    R-->>S: bước 1
    S->>T: frame bước 1
    Note over T,S: lặp lại đến bước cuối
    S->>T: STATUS done
```

## Ba loại tin nhắn

| Chiều | Định dạng | Ví dụ | Vì sao chọn định dạng này |
| --- | --- | --- | --- |
| Trình duyệt → Python | JSON | `START`, `UPDATE_PARAMS`, `ACK`, `GET_SNAPSHOT`, `CANCEL` | Ngắn, dễ đọc khi gỡ lỗi |
| Python → trình duyệt | JSON | `STATUS`, `SNAPSHOT_MISS` | Ngắn, dễ đọc khi gỡ lỗi |
| Python → trình duyệt | Nhị phân | Trọng số, dự đoán, feature map | Nhiều số, cần gọn và giữ nguyên độ chính xác |

Nguồn: [session.py](../backend/app/session.py) và [liveSession.ts](../frontend/src/core/session/liveSession.ts).

[Bài 3](03-giao-thuc-nhi-phan.md) mở hộp định dạng nhị phân.

## Thư viện và vai trò

| Thư viện | Dùng để làm gì |
| --- | --- |
| FastAPI, Uvicorn | Nhận kết nối WebSocket và HTTP |
| Pydantic | Kiểm tra lệnh, dữ liệu và tham số |
| NumPy | Hồi quy, Ridge/Lasso, K-Means, DBSCAN, PCA |
| scikit-learn | SVM và cây CART; cũng là chuẩn đối chiếu trong test |
| XGBoost | Boosting |
| PyTorch | MLP, LeNet-5, Transformer |
| React, TypeScript, Vite | Giao diện và công cụ build |
| Three.js | Hình 3D và heatmap bằng WebGL |
| React Flow, d3-delaunay | Vẽ cây quyết định; vẽ vùng Voronoi của K-Means |
| MDX, KaTeX | Bài học có công thức toán |

Nguồn: [pyproject.toml](../backend/pyproject.toml) và [package.json](../frontend/package.json).

## Nếu làm khác đi thì sao

- **Gửi hết mọi bước một lần.** Nút **Pause** và **Cancel** gần như vô nghĩa vì tính toán đã xong. Bộ nhớ cũng tăng theo số bước.
- **Tính ngay trên vòng lặp chính của server.** Trong lúc `fit()` chạy, server không đọc được lệnh hủy.
- **Không gắn số phiên vào frame.** Khi đổi nhanh giữa hai thuật toán, hình của thuật toán cũ có thể hiện lên màn hình mới.

## Giới hạn

- Địa chỉ `ws://127.0.0.1:8000/ws` được ghi cứng trong [liveSession.ts](../frontend/src/core/session/liveSession.ts). Muốn chạy qua mạng thì phải sửa code và thêm xác thực.
- Mỗi kết nối chỉ chạy một phép tính tại một thời điểm. Điều này là cố ý vì một người dùng chỉ xem một hình.

## Tự kiểm tra

1. Vì sao không tính mô hình ngay trong trình duyệt?

<details><summary>Xem đáp án</summary>

Để người học thấy kết quả của chính scikit-learn, XGBoost và PyTorch, thay vì một bản viết lại bằng JavaScript.

</details>

2. WebSocket giải quyết điều gì mà HTTP thường làm không tiện?

<details><summary>Xem đáp án</summary>

Python cần chủ động gửi nhiều bước, còn trình duyệt cần ngắt giữa chừng. WebSocket giữ một đường dây hai chiều và giữ đúng thứ tự tin nhắn.

</details>

3. `yield` trong `steps()` có vai trò gì?

<details><summary>Xem đáp án</summary>

Trả ra trạng thái của một bước rồi tạm dừng. Bước sau chỉ được tính khi `SessionManager` gọi `next()`.

</details>

4. App chỉ chạy trên máy cá nhân, vậy kiểm tra `Origin` để làm gì?

<details><summary>Xem đáp án</summary>

Để một trang web lạ đang mở trong trình duyệt của bạn không kết nối được vào server Python ở `127.0.0.1:8000`.

</details>

5. Làm sao Python biết phải chạy file nào khi nhận `algo_id`?

<details><summary>Xem đáp án</summary>

Tên plugin trùng với tên file trong `backend/app/runners`. `load_runner` kiểm tra tên bằng biểu thức chính quy rồi nạp file đó.

</details>

---

Bài trước: [1. Tổng quan](01-tong-quan.md) | Bài tiếp theo: [3. Giao thức nhị phân](03-giao-thuc-nhi-phan.md)
