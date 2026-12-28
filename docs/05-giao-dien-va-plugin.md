# 5. Giao diện và hệ thống plugin

## Vấn đề

11 thuật toán cần 11 kiểu hình và 11 bài học khác nhau.
Nhưng phần lớn việc còn lại thì giống hệt: kết nối, thanh trượt, thanh thời gian, báo lỗi, hủy.

Nếu mỗi thuật toán tự viết hết, một lỗi trong phần hủy sẽ phải sửa 11 lần.
Nếu gộp hết vào một file lớn, thêm thuật toán thứ 12 sẽ phải đụng vào code của 11 cái cũ.

## Ý tưởng

Tách phần chung và phần riêng.

- **Phần chung** nằm ở [PluginStudio.tsx](../frontend/src/PluginStudio.tsx) và thư mục [core](../frontend/src/core).
- **Phần riêng** của mỗi thuật toán nằm gọn trong một thư mục, gọi là plugin.

Phần chung không biết tên của bất kỳ thuật toán nào.
Nó chỉ biết mỗi plugin phải khai báo những gì.

Ngoại lệ duy nhất: `linear-regression` được chọn sẵn khi mở app.

## Một plugin gồm những gì

| File | Vai trò |
| --- | --- |
| `index.ts` | Tờ khai: tên, engine, giới hạn điểm, thanh trượt, có tua lại được không |
| `presets.ts` | Các bộ dữ liệu mẫu |
| `theory.mdx` | Bài học ba tab |
| `adapter.ts` hoặc một component | Vẽ hình từ frame |
| `backend/app/runners/<tên>.py` | Tính toán bằng Python |

Tờ khai của K-Means, rút gọn:

```ts
export default {
  id: 'k-means', name: 'K-Means',
  engine: 'spatial-manifold',
  maxDatasetPoints: POINT_LIMIT, sliderInteractionMode: 'live-debounced',
  supportsEpochStreaming: true, supportsPlayback: true, playbackStepMs: 600,
  theoryLoader: () => import('./theory.mdx'),
  sceneComponent: () => import('./IterationLog'),
  presetsLoader: () => import('./presets'),
} satisfies AlgorithmPlugin
```

Có hai điểm đáng chú ý.

**`satisfies AlgorithmPlugin`** bắt TypeScript kiểm tra tờ khai ngay khi build.
Quên một trường hoặc gõ sai tên engine thì build báo lỗi.

**`() => import(...)`** là nạp chậm.
Danh mục chỉ cần tên và mô tả ngắn, nên bài học và code vẽ của LeNet chỉ được tải khi bạn chọn LeNet.

## Tự động nhận plugin mới

```ts
const metadata = import.meta.glob<AlgorithmPlugin>('../plugins/*/index.ts', { eager: true, import: 'default' })
export const plugins = Object.values(metadata).sort((a, b) => a.name.localeCompare(b.name))
```

Vite quét thư mục `plugins` lúc build và gom mọi file `index.ts`.
Thêm một thư mục là thuật toán tự hiện trong danh mục.
Không có danh sách nào phải sửa tay.

Phía Python cũng vậy: tên file trong `runners` chính là tên plugin.

Xem [registry/index.ts](../frontend/src/registry/index.ts).

## Hai nhãn minh bạch

Đầu mỗi plugin có hai nhãn.

**Compute backend** cho biết số liệu từ đâu ra.
Hiện app dùng hai giá trị: `python-live` là chạy thư viện thật; `python-tiny` là chạy một mô hình thật nhưng thu nhỏ, dùng cho Transformer.

**Architecture fidelity** cho biết kiến trúc đáng tin đến đâu.
Cả 11 plugin đều ghi `verified-open`, nghĩa là đối chiếu được với một bản cài đặt mở.
Một plugin mới tạo sẽ mang nhãn `conceptual-inferred`, cho tới khi bạn kiểm chứng nó.

Ý nghĩa của hai nhãn: người học biết mình đang xem kết quả thật hay hình minh họa.

## Hai cách vẽ

| Cách | Khai báo | Hợp với | Plugin dùng |
| --- | --- | --- | --- |
| Adapter | `sceneAdapter` | Hình vẽ trực tiếp lên một canvas | Linear/Logistic Regression, SVM |
| Component React | `sceneComponent` | Hình có bảng số, nút bấm, nhiều phần | 9 plugin còn lại |

Một adapter là hàm nhận canvas và trả về vài phương thức:

```ts
export type SceneAdapter = (canvas: HTMLCanvasElement, preset: Preset) => {
  apply(frame: Frame): Metric[]
  highlight?(target: SceneTarget | null): void
  readonly visibleTargets?: SceneTarget[]
  dispose(): void
}
```

- `apply` nhận frame mới, vẽ lại và trả các chỉ số để hiện dưới hình.
- `highlight` tô sáng một đối tượng, ví dụ đường ranh giới.
- `dispose` dọn dẹp khi rời đi.

## Nối công thức với hình

Trong bài học, ký hiệu `w` là một nút bấm:

```mdx
Select <MathLink target="slope" label="Slope w">$w$</MathLink> to see how much the prediction rises
```

Khi bấm:

1. `MathLink` báo cho `PluginStudio` rằng người dùng chọn `slope`;
2. `PluginStudio` gọi `scene.highlight('slope')`;
3. scene vẽ tam giác độ dốc bằng màu của `slope`.

Màu nằm trong một bảng dùng chung là [targets.ts](../frontend/src/core/lesson/targets.ts).
Nhờ vậy ký hiệu trong công thức và nét vẽ trên hình luôn cùng màu.

Nếu đối tượng không có trên hình ở bước hiện tại, nút bị khóa kèm lời giải thích.
Ví dụ ở bước 0 của hồi quy logistic, trọng số bằng 0 nên chưa có ranh giới nào để tô.

## Mã giả chạy theo bước

`CodeLine` nhận thuộc tính `active`:

```mdx
<CodeLine active={props.step === 0}>Set the weights and bias to zero. ...</CodeLine>
```

Khi tua về bước 0, dòng này sáng lên.
Bài học nhận `step` như một biến, vì MDX là Markdown có thể chèn component React.

## Một lựa chọn, nhiều nơi cùng thấy

Ở CART, bạn bấm một điểm trên bản đồ.
Cây phải tô đường đi.
Tab **Math** phải tính Gini của nút đó.
Tab **Pseudocode** phải sáng đúng dòng.

Mỗi plugin phức tạp có một `Provider` dùng React Context.
Provider giữ lựa chọn hiện tại và dữ liệu đã giải mã.
Hình vẽ và bài học đều đọc từ đó, nên không thể lệch nhau.

Lựa chọn còn được gắn với số phiên hoặc với chính frame.
Ví dụ sau khi đổi độ sâu, cây có số nút mới.
Nếu vẫn giữ "nút 4" của cây cũ, app sẽ tô sai chỗ.
Vì vậy CART giữ lại *điểm* đang chọn nhưng bỏ *số nút*.

Xem [CartContext.tsx](../frontend/src/plugins/cart/CartContext.tsx).

## Thêm một thuật toán: ví dụ đầy đủ

Ta thêm plugin `running-mean`, tính trung bình cộng dồn của một dãy số.

**1. Tạo khung.**

```shell
pnpm new-plugin running-mean --engine=spatial-manifold
```

Lệnh này tạo thư mục `frontend/src/plugins/running-mean` với bốn file, và file `backend/app/runners/running-mean.py`.
Plugin hiện ngay trong danh mục, nhưng chưa chạy được vì chưa có dữ liệu.

**2. Viết phần tính** trong `backend/app/runners/running-mean.py`.

```python
import numpy as np

from ..protocol import DType, Tensor
from .base import BaseRunner


class Runner(BaseRunner):
    def steps(self, dataset, params):
        total = 0.0
        for count, value in enumerate(dataset, start=1):
            if self.cancel_event.is_set():
                return
            total += value[0]
            result = np.array([total / count], dtype="<f4")
            yield [Tensor(1, DType.F32, result.shape, result.tobytes())]
```

**3. Thêm dữ liệu** trong `presets.ts`.

```ts
export default [{ name: 'Five numbers', dataset: [[2], [4], [6], [8], [10]], camera: 'fit' }] satisfies Preset[]
```

**4. Viết phần vẽ** trong `adapter.ts`.

```ts
const mount: SceneAdapter = canvas => {
  const context = canvas.getContext('2d')!
  return {
    apply(frame) {
      const mean = frame.tensors.find(t => t.tensorId === 1)!.values[0]
      canvas.width = canvas.clientWidth
      canvas.height = canvas.clientHeight
      context.fillStyle = '#08795a'
      context.fillRect(20, 40, mean * 40, 30)
      return [{ label: 'Mean', value: mean.toFixed(2) }]
    },
    dispose() {},
  }
}
```

**5. Bật tua lại** trong `index.ts`: đổi `supportsEpochStreaming` và `supportsPlayback` thành `true`.

Bấm **Run model**.
App hiện `Complete · Step 4` và `Mean 6.00`.
Bấm **Step back** thì về `Step 3 / 4` và `Mean 5.00`.
Hủy, tua lại, đổi tốc độ và báo lỗi đều có sẵn, bạn không viết dòng nào cho chúng.

Ví dụ này đã được chạy thử đúng như trên.
Plugin thật cần thêm: kiểm tra dữ liệu đầu vào bằng Pydantic, bài học trong `theory.mdx`, và test.

## Giới hạn

- Mỗi file runner phải tự kiểm tra dữ liệu. Khung tạo sẵn không làm thay bạn.
- Trình đọc frame trong mỗi plugin phải biết trước tensor số mấy là gì. Hai phía thống nhất với nhau bằng quy ước, không có file mô tả chung.

## Tự kiểm tra

1. Thêm một thuật toán mới có phải sửa danh sách plugin không?

<details><summary>Xem đáp án</summary>

Không. Vite tự gom mọi `plugins/*/index.ts`, còn Python tìm runner theo tên file.

</details>

2. Vì sao bài học và code vẽ được nạp bằng `() => import(...)`?

<details><summary>Xem đáp án</summary>

Để chỉ tải khi người dùng chọn thuật toán đó. Trang mở nhanh hơn vì không phải tải hết 11 plugin.

</details>

3. `satisfies AlgorithmPlugin` giúp gì?

<details><summary>Xem đáp án</summary>

TypeScript kiểm tra tờ khai ngay khi build: thiếu trường, sai kiểu hoặc sai tên engine đều bị báo.

</details>

4. Bấm vào ký hiệu `w` trong công thức thì điều gì xảy ra trong code?

<details><summary>Xem đáp án</summary>

`MathLink` báo mục tiêu `slope` cho `PluginStudio`, rồi `PluginStudio` gọi `highlight('slope')` của scene để vẽ tam giác độ dốc.

</details>

5. Vì sao lựa chọn của người dùng phải gắn với phiên hoặc frame?

<details><summary>Xem đáp án</summary>

Vì sau khi chạy lại, cùng một số nút có thể là một nút khác. Giữ số cũ sẽ tô sai đối tượng.

</details>

---

Bài trước: [4. Phiên chạy, hủy và tua lại](04-phien-huy-va-tua-lai.md) | Bài tiếp theo: [6. Hồi quy và SVM](06-hoi-quy-va-svm.md)
