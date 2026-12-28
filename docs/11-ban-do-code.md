# 11. Bản đồ code

Bài này để tra cứu.
Bạn muốn biết một việc nằm ở file nào, hãy tìm ở đây.

## Cây thư mục

```text
StudyMLApp/
├─ backend/                  Python: tính toán
│  ├─ app/main.py            cổng vào HTTP và WebSocket
│  ├─ app/session.py         phiên chạy, hủy, bộ nhớ đệm
│  ├─ app/protocol.py        đóng gói frame nhị phân
│  ├─ app/torch_runtime.py   chọn thiết bị, seed, hook, nén 8 bit
│  ├─ app/runners/           mỗi thuật toán một file
│  └─ tests/                 85 test
├─ frontend/                 TypeScript: giao diện và hình vẽ
│  ├─ src/main.tsx           trang chính
│  ├─ src/PluginStudio.tsx   khung chung cho mọi thuật toán
│  ├─ src/core/              giao thức, phiên, tua lại, bài học, vẽ
│  ├─ src/registry/          tự động nhận plugin
│  ├─ src/plugins/           mỗi thuật toán một thư mục
│  └─ tests/                 test unit, test trình duyệt, đo hiệu năng
├─ tests/fixtures/           dữ liệu mẫu dùng chung cho cả hai bên
├─ scripts/                  cài đặt và tạo plugin mới
├─ patches/                  bản vá Three.js
├─ docs/                     bộ tài liệu này
└─ dev-local.ps1, dev-local.sh   bật app
```

Vì sao `tests/fixtures` nằm ngoài cùng?
Python và TypeScript đọc chung một file.
Bộ dữ liệu bạn thấy trên màn hình cũng chính là bộ dữ liệu trong test.

## Muốn sửa X thì mở file nào

| Việc | File |
| --- | --- |
| Đổi giới hạn bộ nhớ đệm 64 frame hoặc mốc 4,096 byte | [session.py](../backend/app/session.py) |
| Đổi giới hạn 500 bước ở trình duyệt | [playback.ts](../frontend/src/core/playback/playback.ts) |
| Đổi thời gian chờ 80 ms khi kéo thanh trượt | [liveSession.ts](../frontend/src/core/session/liveSession.ts) |
| Đổi giới hạn số điểm | `index.ts` của plugin, **và** runner tương ứng |
| Thêm bộ dữ liệu mẫu | `presets.ts` của plugin |
| Sửa bài học | `theory.mdx` của plugin |
| Đổi màu nối công thức với hình | [targets.ts](../frontend/src/core/lesson/targets.ts) |
| Đổi cổng 5173 hoặc 8000 | [vite.config.ts](../frontend/vite.config.ts), [liveSession.ts](../frontend/src/core/session/liveSession.ts), [SampleSession.tsx](../frontend/src/SampleSession.tsx), [main.tsx](../frontend/src/main.tsx), [main.py](../backend/app/main.py), hai file `dev-local` và các test trình duyệt |

Dòng cuối là một điểm yếu thật.
Địa chỉ cổng nằm rải ở nhiều nơi, đổi một chỗ là hỏng.

## Từng thuật toán

| Thuật toán | Python | Hình vẽ chính |
| --- | --- | --- |
| Linear / Logistic | [linear-regression.py](../backend/app/runners/linear-regression.py) | [adapter.ts](../frontend/src/plugins/linear-regression/adapter.ts), [logistic-scene.ts](../frontend/src/plugins/linear-regression/logistic-scene.ts) |
| Ridge / Lasso | [ridge-lasso.py](../backend/app/runners/ridge-lasso.py) | [ConstraintPlot.tsx](../frontend/src/plugins/ridge-lasso/ConstraintPlot.tsx), [geometry.ts](../frontend/src/plugins/ridge-lasso/geometry.ts) |
| SVM | [svm.py](../backend/app/runners/svm.py) | [adapter.ts](../frontend/src/plugins/svm/adapter.ts), [surface.ts](../frontend/src/plugins/svm/surface.ts) |
| CART | [cart.py](../backend/app/runners/cart.py) | [TreeScene.tsx](../frontend/src/plugins/cart/TreeScene.tsx), [RegionSpace.tsx](../frontend/src/plugins/cart/RegionSpace.tsx) |
| XGBoost | [xgboost.py](../backend/app/runners/xgboost.py) | [BoostScene.tsx](../frontend/src/plugins/xgboost/BoostScene.tsx) |
| K-Means | [k-means.py](../backend/app/runners/k-means.py) | [ClusterPlot.tsx](../frontend/src/plugins/k-means/ClusterPlot.tsx), [PointBrush.tsx](../frontend/src/plugins/k-means/PointBrush.tsx) |
| DBSCAN | [dbscan.py](../backend/app/runners/dbscan.py) | [DensityScene.tsx](../frontend/src/plugins/dbscan/DensityScene.tsx) |
| PCA | [pca.py](../backend/app/runners/pca.py) | [ProjectionPlot.tsx](../frontend/src/plugins/pca/ProjectionPlot.tsx) |
| MLP | [mlp.py](../backend/app/runners/mlp.py) | [LayerSpace.tsx](../frontend/src/plugins/mlp/LayerSpace.tsx) |
| LeNet-5 | [lenet-5.py](../backend/app/runners/lenet-5.py) | [FeatureMaps.tsx](../frontend/src/plugins/lenet-5/FeatureMaps.tsx), [KernelInspector.tsx](../frontend/src/plugins/lenet-5/KernelInspector.tsx) |
| Transformer | [vanilla-transformer.py](../backend/app/runners/vanilla-transformer.py) | [AttentionInspector.tsx](../frontend/src/plugins/vanilla-transformer/AttentionInspector.tsx), [BeamCanvas.tsx](../frontend/src/plugins/vanilla-transformer/BeamCanvas.tsx) |

`backend/app/runners/torch-probe.py` không phải một thuật toán trong danh mục.
Nó phục vụ mục **PyTorch device and layers** ở cuối trang, để kiểm tra GPU và hook.

## Các lệnh hay dùng

Chạy từ thư mục gốc của project.

| Việc | Lệnh |
| --- | --- |
| Cài mọi thứ | `node --run setup` |
| Bật app trên Windows | `powershell -NoProfile -ExecutionPolicy Bypass -File .\dev-local.ps1` |
| Bật app trên Linux hoặc macOS | `bash ./dev-local.sh` |
| Test Python | `uv run --directory backend --locked python -m unittest discover -s tests` |
| Test giao diện | `pnpm --filter studio-frontend test` |
| Kiểm tra kiểu và build | `pnpm --filter studio-frontend build` |
| Test trình duyệt | `pnpm --filter studio-frontend test:e2e` |
| Tạo plugin mới | `pnpm new-plugin ten-plugin --engine=spatial-manifold` |

Nếu máy báo không tìm thấy `pnpm`, thay bằng `corepack pnpm`.

## Thứ tự đọc code đề nghị

Đọc theo thứ tự này, mỗi file mất 5 đến 15 phút.

1. [linear-regression.py](../backend/app/runners/linear-regression.py): thuật toán dễ nhất, thấy ngay `yield`.
2. [base.py](../backend/app/runners/base.py): `steps()` được biến thành frame thế nào.
3. [protocol.py](../backend/app/protocol.py): đóng gói.
4. [session.py](../backend/app/session.py): đọc `run_plugin` trước, rồi `run_revisions`, cuối cùng là `cancel`.
5. [protocol.ts](../frontend/src/core/protocol/protocol.ts): phần giải mã, đối chiếu với bước 3.
6. [liveSession.ts](../frontend/src/core/session/liveSession.ts): đầu dây bên kia của bước 4.
7. [playback.ts](../frontend/src/core/playback/playback.ts): phần khó nhất ở phía trình duyệt.
8. [adapter.ts](../frontend/src/plugins/linear-regression/adapter.ts): từ số thành hình.
9. [PluginStudio.tsx](../frontend/src/PluginStudio.tsx): chỗ ghép mọi thứ lại.

## Sự cố thường gặp

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
| --- | --- | --- |
| Compute server hiện **Disconnected** | Python đang khởi động hoặc chưa bật | Đợi vài giây rồi bấm **Check again** |
| Báo cổng 8000 hoặc 5173 đang bận | Lần chạy trước chưa tắt hẳn, hoặc app khác dùng cổng | Tắt ở cửa sổ cũ bằng `Ctrl+C` |
| Lần cài đầu rất lâu | Bản PyTorch CUDA nặng vài GB | Để máy chạy xong, lần sau dùng lại bản đã tải |
| Thanh thời gian có vạch sọc | Các bước đầu đã ra khỏi bộ nhớ đệm | Bấm **Restart from step 0** |
| Chỉ có một bước sau khi kéo thanh trượt | App chỉ gửi bước cuối khi đổi tham số | Bấm **Run model** |
| Mở app bằng địa chỉ IP trong mạng LAN thì không chạy | Python chỉ nhận kết nối từ `127.0.0.1` và `localhost` | Đây là chủ ý, hãy mở trên chính máy đó |

## Tự kiểm tra

1. Muốn tăng giới hạn điểm của K-Means thì sửa mấy nơi?

<details><summary>Xem đáp án</summary>

Hai nơi: `POINT_LIMIT` trong `index.ts` của plugin và `max_length` trong `k-means.py`. Sửa một nơi thì bên kia vẫn chặn.

</details>

2. Vì sao dữ liệu mẫu nằm ở thư mục gốc, không nằm trong `frontend`?

<details><summary>Xem đáp án</summary>

Vì test Python cũng dùng chung các file đó.

</details>

3. `torch-probe.py` dùng để làm gì?

<details><summary>Xem đáp án</summary>

Chạy một mạng nhỏ có trọng số cố định để kiểm tra PyTorch đang dùng thiết bị nào và hook có hoạt động không.

</details>

4. Nên đọc hàm nào đầu tiên trong `session.py`?

<details><summary>Xem đáp án</summary>

`run_plugin`. Nó chứa vòng lặp chính: lấy bước, gửi frame, đợi xác nhận.

</details>

5. Vì sao không mở app từ điện thoại trong cùng mạng được?

<details><summary>Xem đáp án</summary>

Hai dịch vụ chỉ lắng nghe trên `127.0.0.1`, và Python chỉ chấp nhận `Origin` của máy cục bộ.

</details>

---

Bài trước: [10. Kiểm thử và hiệu năng](10-kiem-thu-va-hieu-nang.md) | Bài tiếp theo: [12. Thuật ngữ](12-thuat-ngu.md)
