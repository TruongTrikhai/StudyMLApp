# Testing and acceptance checks

How to run each test suite, and what each acceptance check covers. The [performance page](./performance.md) has the benchmark results.

## Development and testing

[CI](../../.github/workflows/ci.yml) runs the backend tests, the frontend unit tests and build, and all 61 browser tests on Linux for every push.

Run these commands from the repository root. If using Corepack, replace `pnpm` with `corepack pnpm`.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -v
pnpm --filter studio-frontend test
pnpm --filter studio-frontend build
```

To run the browser acceptance tests, start the Studio and open a second terminal in the project directory. Install Chromium on the first run, then run the tests.

```shell
pnpm --filter studio-frontend exec playwright install chromium --only-shell
pnpm --filter studio-frontend test:e2e
```

To check just the [three-engine demo](./walkthroughs.md#three-engine-demo) in one browser tab, run `pnpm --filter studio-frontend test:demo`. This checks the service connection, the fitted line, cache recovery, both image activations and the masked attention row.

For a shorter check of [version 1.0.0](../../RELEASE.md), run `pnpm --filter studio-frontend test:release` with Studio open. It checks the frontend and backend versions, the catalog, numerical results, session cleanup and the [XGBoost walkthrough](../../RELEASE.md#release-walkthrough).

To check the Core catalog on its own, run `pnpm --filter studio-frontend test:catalog`. It opens all 19 presets across eight entries, checks input limits and metadata, and inspects **Intuition**, **Math**, and **Pseudocode** for each preset. It also exercises model sliders to verify when changes trigger a run.

With Studio running, use `pnpm --filter studio-frontend test:feedback` to check input limits, rapid slider changes, and restarting during computation. The restart check delays real WebSocket replies and delivers the old result after the new step 0.

The browser tests exercise both regression modes and SVM kernels, switch from an active RBF computation to regression, seek to the cache boundary, and check the scene and pseudocode after a restart from step 0.
With the Studio running, use `pnpm --filter studio-frontend test:lenet` to run the LeNet browser checks. The replay test compares the cached frame byte for byte with the seven's original frame, checks all 25 cells of the displayed pool2 channel, and verifies that leaving the plugin releases its heatmap textures.
The CART tests check split conditions, leaf labels, and sample counts at every node. After a depth change, they compare region colors at all 12 points with the expected predictions in both views.

The frontend tests use Python-generated tensor packets to check that TypeScript decodes the values correctly. To scaffold an algorithm, run `pnpm new-plugin my-algorithm --engine=spatial-manifold`. The CLI creates metadata, an MDX lesson, a scene adapter, a sample dataset, and a Python runner. The registry discovers the plugin automatically.

### Clean install and restart on Windows

Tested on Windows 11 x64 (build 26300) with PowerShell 5.1, Node.js 24.14.1, pnpm 10.32.1, uv 0.13.12, and Python 3.12.10. The test used a fresh source directory with access to the machine's package caches. `node --run setup` created the JavaScript dependencies and `backend/.venv` from the two lockfiles. Both lockfile hashes stayed the same.

To repeat the check, start with ports 5173 and 8000 free. Launch Studio with the PowerShell command in the [README](../../README.md#quick-start) and run `pnpm --filter studio-frontend test:accuracy` in a second terminal with Chromium installed. Press `Ctrl+C` in the launcher terminal, wait for it to exit, then repeat the launch, test, and shutdown.

Both runs passed all 10 numerical checks across the eight Core entries and three engines. The health endpoint responded directly on port 8000 and through the frontend on port 5173. After each shutdown, the launcher and all its child processes had exited. The test then opened exclusive listening sockets on both loopback ports.

### Numerical checks for the eight Core entries

With the Studio running and Chromium installed, run the reference presets from the repository root.

```shell
pnpm --filter studio-frontend test:accuracy
```

The command prints the expected value, observed value, absolute error, and tolerance for each measurement. The table records one local Chromium run. Errors are calculated before rounding. A tolerance of zero requires an exact match.

| Preset and measurement | Expected | Observed | Absolute error | Tolerance |
| --- | ---: | ---: | ---: | ---: |
| Linear regression · slope on seven points from `y = 2x + 1`, step 40 | 2 | 2 | 0 | 2e-6 |
| Logistic regression · correct out of 10, step 40, threshold 0.5 | 10 | 10 | 0 | 0 |
| Linear SVM · correct out of 36 on two moons, C = 2 | 32 | 32 | 0 | 0 |
| RBF SVM · same points, C = 2 and γ = 1 | 36 | 36 | 0 | 0 |
| CART · class at (3, 2), 12 points, depth 2 | 2 | 2 | 0 | 0 |
| K-Means · sum of squared distances, K = 2, seed 35, iteration 2 | 22 | 22 | 0 | 0 |
| PCA · fraction of variance retained by PC1 and PC2, *Spread in three directions* | 0.8 | 0.800000011921 | 1.19e-8 | 1e-7 |
| MLP · mean binary cross-entropy on 16 XOR points, seed 28, epoch 80 | 0.012663420166 | 0.012663435191 | 1.50e-8 | 1e-6 |
| LeNet-5 · digit 7, seed 31, conv2 channel 3 at row 5, column 5 before ReLU | 0.369064187972 | 0.369064182043 | 5.93e-9 | 2e-6 |
| Vanilla Transformer · final decoder logit for `red`, seed 36 | 0.643113970757 | 0.643113970757 | 0 | 1e-5 |

The classification counts use the preset training labels. Separate scikit-learn fits reproduce both SVM counts and the CART prediction. The final K-Means centers are (1, 0) and (11, 0). The squared distances to them sum to 22. For PCA, the reference fractions are 0.512 and 0.288.

For MLP, the check recomputes the loss from the 16 output logits and their labels. For LeNet-5, it sums 150 input–weight products and the bias, then compares the result with PyTorch’s float32 convolution. The Transformer logit comes from the saved CPU reference. [XOR fixture](../../tests/fixtures/mlp-xor.json) · [Digit 7](../../tests/fixtures/lenet-seven.pgm) · [Transformer reference](../../tests/fixtures/transformer-reference.json)

### Verify the playback cache limits

Start Studio with the Playwright Chromium shell installed. Run these checks in a second terminal at the repository root. The dedicated browser test repeats the switch 12 times and can take several minutes. The general `test:e2e` suite runs two cycles.

```shell
pnpm --filter studio-frontend test:cache
pnpm --filter studio-frontend test
uv run --directory backend --locked python -m unittest discover -s tests -p test_session_resources.py -k full_cache
```

To check the same boundaries manually, follow these steps in one tab.

1. Choose **Linear Regression · 1,200 points**, set **Learning rate** to 0.01, **Training steps** to 120 and **Speed** to 4×. Wait until **Run model** is enabled and click it to apply both settings to a fresh run. The slower learning rate keeps the metrics at the two ends visibly different.
2. After step 120, the striped section and its tooltip identify steps 0–56 as locked. Select step 57. **Step back** is disabled and pressing the left arrow keeps the same result. Step forward to 58, jump to 120 with End, then step back to 119 and forward to 120.
3. Press **Play** at the end to replay steps 57–120. To recover an expired step, choose **Restart from step 0**. This starts a new session and pauses at the beginning.
4. Switch to **PCA**, run the projection, then return to regression. The timeline should say **No steps yet** with no lock notice or previous metrics.

**Windows measurements.** The browser check ran 12 cycles in one Chromium tab with SwiftShader. Each cycle compared all 66 requested snapshots byte for byte against the original packets, including three manual seeks and 63 replay requests. The latest step was already in the browser. After each switch back to regression and a garbage collection, the browser retained zero packet buffers or WebGL contexts from the closed sessions. No tracked textures, sockets or orbit-control keyboard listeners remained. Buffer backing storage stayed at 3.99 MiB. The JavaScript heap grew from 9.53 MiB in cycle 1 to 10.55 MiB in cycle 6 and 10.81 MiB in cycle 12. These measurements cover the observed cycles and do not establish a long-term heap limit.

The separate Python check verified the exact cache contents after every packet. With 1,200 points, the 64 retained packets occupied 312,320 bytes before cancellation and zero afterward in all 12 cycles. Python returned steps 57 and 120 and reported a cache miss for step 56. With this test running alone, the Python process working set measured 500.72, 499.81, 499.39 and 499.38 MiB after cycles 1, 4, 8 and 12. These readings include the interpreter and imported libraries.

The playback unit test supplies 503 lightweight steps and replays all 500 retained steps (3–502) without requesting a snapshot. It also checks gaps between local and server-backed steps.

### Check session cancellation and memory

Start the Studio, then run these checks from the repository root. The browser check needs the Chromium installation used by the other acceptance tests.

```shell
pnpm --filter studio-frontend test:resources
uv run --directory backend --locked python -m unittest discover -s tests -p test_session_resources.py
```

Each browser cycle leaves the 3D RBF SVM while it is refitting, leaves LeNet-5 after the first digit, and leaves the Transformer after the first decoder prefix. The test delivers a frame from the previous session before the new session's first frame. It checks the new result and verifies that the old sockets, keyboard listeners, textures, frame buffers, and WebGL contexts are released. It also covers switching views while holding Ctrl.

The backend check alternates an explicit cancellation and a disconnect while a worker is waiting for its first frame to be acknowledged. It checks the worker, cached frames, and PyTorch model hooks, and prints the process working set and available accelerator memory counters after each cycle.

| Windows measurement | Result |
| --- | --- |
| Production build, 24 cycles in Chromium with SwiftShader | All 72 sessions closed. The next session ignored all 71 delayed frames. After each cycle, the browser retained zero frame buffers, WebGL contexts, textures, or orbit-control keyboard listeners from the closed views. |
| Memory during the same 24 browser cycles | After garbage collection, the JavaScript heap measured 6.12 MiB at cycle 1 and 8.20 MiB at cycle 24. Buffer backing storage stayed at 0.99 MiB. At cycle 24, the backend working set measured 1,098 MiB before the worker change and 1,028 MiB on the repeat run. |
| Backend, 12 cycles on CUDA | Each cycle cached 87,504 bytes across the three sessions and released them all. After cleanup, PyTorch reported 9.125 MiB allocated and 22 MiB reserved in every cycle. |
| Backend process, 144 cycles over real WebSockets | The working set was 1,033 MiB at cycle 12, 1,042 MiB at cycle 96, and 1,041 MiB at cycle 144. The process had 72 threads at each sample from cycle 84 through 144. |

Orbit controls now detach their keyboard listeners even if the canvas has already left the document. Each 3D axis label owns and disposes its sprite geometry so a shared geometry cannot keep an old renderer alive. The backend reuses recently idle workers for model computations to limit per-thread allocations. The CUDA figures cover the PyTorch allocator. The browser check counts WebGL resources under software rendering.

<a id="release-candidate-checks"></a>

### Release checks

The [accepted catalog](../../RELEASE.md#accepted-plugins) has **11 entries and 27 presets**. Linear and logistic regression share an entry. Ridge and Lasso also share one. The checks open **Intuition**, **Math** and **Pseudocode** for each preset, start the Python runner and wait for a result in the scene.

| Scope | Catalog entries | Presets | Numerical checks |
| --- | --- | ---: | --- |
| Engine 1 · Core | Linear / Logistic Regression, SVM, CART, K-Means, PCA | 12 | 7 checks on regression, classification, clustering and projection |
| Engines 2 and 3 · Core | MLP, LeNet-5, Vanilla Transformer | 7 | 3 checks on loss, convolution and logits |
| Engine 1 · Regularization | Ridge / Lasso | 4 | Both coefficients for each fit at α = 1 |
| Engine 1 · Density clustering | DBSCAN | 2 | Every cluster label, including noise, at ε = 1 and Min samples = 4 |
| Engine 1 · Boosting | XGBoost | 2 | Every prediction after six trees at η = 0.5 |

The browser compares [ten Core results](#numerical-checks-for-the-eight-core-entries) and eight additional result vectors. In the Windows run, DBSCAN labels matched exactly. The largest absolute errors were 3.67e-8 for the Ridge / Lasso coefficients and 1.59e-7 for the XGBoost predictions. Both were below the 2e-6 tolerance. The checks use the unrounded values received over WebSocket.

**Clean install.** See the [version 1.0.0 verification results](../../RELEASE.md#verification) for the final test counts and build status. The earlier restart and resource checks below used the release candidate on the same Windows machine.

**Restart check.** The PowerShell launcher now waits for Python to respond directly before checking the Vite proxy. After this change, two consecutive launches each passed all 18 numerical checks with `pnpm --filter studio-frontend test:release`. Neither launch logged a proxy connection error. Each shutdown with `Ctrl+C` left no child processes, and both loopback ports could be bound exclusively again.

**Session cleanup.** One pass across all 27 presets closed 27 sockets and injected 26 delayed frames from previous sessions. After garbage collection, the test found no retained frame buffers, WebGL contexts, textures or orbit-control keyboard listeners. The backend tests also interrupt Ridge, Lasso, DBSCAN and XGBoost with 1,200 rows each, once by cancellation and once by disconnect. Both paths clear the worker and the cached frames.

**Resource measurements.** On the production build, 24 cycles of SVM → LeNet-5 → Transformer closed all 72 sessions and ignored 71 delayed frames. The JavaScript heap grew from 6.15 to 8.22 MiB. Buffer storage measured 1.00 MiB at both endpoints. A separate 144-cycle WebSocket run cancelled 432 sessions. The backend working set measured 1,087.02 MiB at cycle 12 and 1,087.20 MiB at cycle 144. These measurements describe this Windows machine with Chromium using SwiftShader.

### Core MVP acceptance

At the eight-entry Core checkpoint on Windows 11 x64, all 67 backend tests, 21 frontend unit tests, and 44 Chromium tests passed. The production build succeeded. Vite reported one size warning for the minified Three.js module (515.48 kB).

The run covered all 19 presets and 10 numerical comparisons across the eight Core entries. It also checked tensor alignment, Transformer attention beams, PCA scene reuse, K-Means input limits, rapid slider changes, and restarting while a result was in flight. All 12 rounds of switching between SVM, LeNet-5, and Transformer released the tracked textures and sockets. Two regression playback cycles restored all 132 requested snapshots byte for byte.

Launching Studio a second time reused the running instance. In two interactive PowerShell runs, pressing `Ctrl+C` stopped both services and freed ports 5173 and 8000, including after all ten numerical checks. Stopping a background launcher abruptly left a Python worker holding port 8000 in one run. Use `Ctrl+C` in the launcher terminal before closing it.

To repeat the full check, run the [development and testing commands](#development-and-testing), including `test:e2e` with Studio running. The walkthrough below pairs a scene interaction with a lesson or numerical result for each of the eight catalog entries.

#### Acceptance tests for the five Engine 1 entries

With the Studio running and Chromium installed, run the Engine 1 acceptance suite from the repository root.

```shell
pnpm --filter studio-frontend test:engine1
```

The test opens a single Studio tab, visits all five catalog entries, and runs both regression modes. You can repeat the checks in the interface.

| Model | Scene and lesson actions | Expected result |
| --- | --- | --- |
| Linear / Logistic Regression | For Linear, select **Math → Slope w** to show the slope triangle. For Logistic, open **Pseudocode** and rewind to step 0. | At step 40, Linear has w = 2 and b = 1. Logistic drops from 10/10 to 5/10 correct when all probabilities are 0.5. The initialization line is highlighted and log loss is 0.6931. |
| SVM | Select **RBF SVM · two moons**, switch to **3D**, and select **f = 0** in **Math**. Open **Pseudocode** to see the step that draws the boundary and margins. | All 36 points are classified correctly. The 3D scene highlights the selected boundary. |
| CART | On the default 12-point dataset, select (3, 2) and open **Pseudocode**. | The path is node 0 → node 2 → leaf 4. The highlighted line returns class 2. |
| K-Means | Keep K = 2 and seed 35. Rewind from the last iteration to iteration 1 and select **Pseudocode → Update centers**. | SSE is 22 at iteration 2 and 37 at iteration 1. The scene outlines the four points used to calculate center C1. |
| PCA | Choose the **Spread in three directions** dataset, project point 1 to 100%, and select **Pseudocode → Explained variance ratio**. | The point moves from (−28, −1, −7) to (−18, −6, −17), with zero remaining distance to the plane. PC1 and PC2 retain 51.2% + 28.8% = 80% of the variance. |

A separate PCA test starts a new run and checks that the previous scene, metrics, and highlighted pseudocode have cleared before the new result appears.

#### Engine 2 and Engine 3

| Model | Scene and lesson actions | Expected result |
| --- | --- | --- |
| MLP · Engine 2 | Rewind the XOR run to epoch 10. Choose point 7 and switch **Math** from **Hidden · affine** to **Tanh · activation**. | The grid bends and the selected unit changes from about −0.82117 to −0.67571. At epoch 80 the model classifies all 16 points correctly. |
| LeNet-5 · Engine 2 | Run digit 7. In **Math**, select **conv2**, channel 3, then **pool2**, channel 1. | The outlined center cell reads about 0.36906 before ReLU on the 10 × 10 map. The 5 × 5 pooled map shows about 0.82709 and the lesson identifies the maximum in its 2 × 2 window. |
| Vanilla Transformer · Engine 3 | With **Decoder self-attention** and query **1 · runs**, open **Math → Softmax** and switch from head 0 to head 1. | The widest beam moves from `runs` to `<bos>`. The highlighted matrix cell and softmax row agree. The two future tokens keep zero weight. |

### Check a K-Means iteration

The Studio starts with six points, K = 2, and seed 35. K ranges from 1 to the number of points. The seed is an integer from 0 to 4,294,967,295. Click to add one point, or drag and release to add a stroke of points. With the keyboard, tab to the plot, move with the arrow keys, and press Enter to add a point. The Studio reruns on the edited dataset and accepts up to 5,000 points. **Restart from step 0** keeps the current data, K, and seed.

Select **Restart from step 0**, choose speed **0.5×**, then select **Step forward**. As the centers move, the Voronoi background shows the nearest center at each location. The point `(3, 0)` changes from the color of C1 to the color of C0 as the boundary passes it. At iteration 1, the boundary is the vertical line `x = 4.5` midway between `(0, 0)` and `(9, 0)`. The table below the plot shows the selected iteration.

Select **Step back** to reverse the motion. After the run finishes, drag **Training history** to 0 to restore both centers, the colors of all six points, and the initial Voronoi regions.

In the default dataset, center 0 starts at `(0, -1)` and center 1 at `(3, 0)`. The first two points belong to cluster 0 and the remaining four to cluster 1. At iteration 1, open **Math** and inspect point 3. **Update centers** shows how four previous C1 points give the new center `(36/4, 0/4) = (9, 0)`. **Assign clusters** shows that `(3, 0)` is exactly 3 units from the new C0 center `(0, 0)`, giving squared distance 9. Open **Pseudocode** to see the corresponding line. SSE for all six points is `1 + 1 + 9 + 0 + 13 + 13 = 37`.

| Step | Center 0 | Center 1 | Labels in input order | SSE |
| --- | --- | --- | --- | ---: |
| Initialization | (0, -1) | (3, 0) | 0, 0, 1, 1, 1, 1 | 210 |
| Iteration 1 | (0, 0) | (9, 0) | 0, 0, 0, 1, 1, 1 | 37 |
| Iteration 2 | (1, 0) | (11, 0) | 0, 0, 0, 1, 1, 1 | 22 |

Each step sends centers `f32[K,2]` in tensor 1, zero-based cluster labels in input order `f32[N]` in tensor 2, and SSE `f32[1]` in tensor 3. The lesson also requests `params.trace = "assignments"` to receive tensor 4 from iteration 1 onward. It contains the previous iteration's assignments used to compute the current centers. The runner stops once labels stay the same after an iteration or it reaches `max_iter`. [START command for six points with a fixed seed](../../tests/fixtures/k-means-2d.json)

### K-Means acceptance checks

Choose a preset in **Mode / dataset** and follow the table. Compare point colors and center rings in the plot with **Cluster centers and labels**.

| Case | Actions in the Studio | Expected final state |
| --- | --- | --- |
| Repeat a seed | Select **2D K-Means dataset**, keep K = 2 and seed 35, and run the model twice, waiting for each run to finish. | Both sessions produce the same centers, labels, and SSE at all three steps. Iteration 2 has centers (1, 0) and (11, 0) and SSE = 22. |
| One cluster | On the same dataset, reduce **Number of clusters (K)** to 1. | All six points belong to C0. Iteration 1 has center (6, 0), SSE = 172, and one Voronoi region covering the plotted plane. |
| A cluster loses all its points | Select **6 points · Empty cluster C2**, run the model, and scrub through the iterations. | C2 initially contains (4, 0) and (4, 4). At iteration 1, C2 moves to (4, 2) and both points are reassigned. At iteration 2 its center stays at (4, 2), its region contains no data points, and the model's total SSE is 26/3 ≈ 8.666667. |

### Check PCA on eight 3D points

Both presets share the mean `(4, −2, 3)` and the same principal axis directions. PC1 is parallel to `(2, 2, 1)`. Reversing an axis also reverses its projected coordinates. Select each preset in **Mode / dataset** and click **Run model**. [One dominant direction](../../tests/fixtures/pca-3d.json) · [Spread in three directions](../../tests/fixtures/pca-volume.json)

| Eight-point dataset | PC1 | PC2 | Retained in the plane | Discarded along PC3 |
| --- | ---: | ---: | ---: | ---: |
| One dominant direction | 96% | 3.2% | 99.2% | 0.8% |
| Spread in three directions | 51.2% | 28.8% | 80% | 20% |

In **Math**, select **Centering**, then a point to see its vector from μ. Select **Projection** for the point's 2D coordinates and the location of its projection in 3D. Choose **Explained variance ratio** to see the perpendicular segments joining all eight points to the plane. The sum of their squared lengths divided by 7 gives the variance discarded along PC3. **Pseudocode** highlights the line for the selected calculation.

In the **PC1–PC2 projection plane** scene, three arrows start at the sample mean. Click a dot or use **Selected point**. The orange dot marks the point's current position and the purple ring its projection. Drag to rotate and scroll to zoom.

Move **Projection progress** from 0% to 100% or select **Play projection** to move the whole cloud perpendicularly onto the plane. You can pause, scrub backward, or press Home and End while the slider has focus. Compare these three positions in x, y, z coordinates for **Point 1** in **One dominant direction**.

| Progress | Current position | Remaining distance |
| --- | --- | --- |
| 0% | `(0, −4.5, −2)` | 1.5 |
| 50% | `(−0.5, −4.25, −1.5)` | 0.75 |
| 100% | `(−1, −4, −1)` | 0 |

The runner sends a single frame at step 0 containing five `f32` tensors in the following order.

| ID | Shape | Value |
| --- | --- | --- |
| 1 | `[3]` | Mean along x, y, and z |
| 2 | `[3,3]` | One unit vector per row in PC1, PC2, PC3 order |
| 3 | `[3]` | Sample variance along each axis with denominator N − 1 |
| 4 | `[3]` | Fraction of variance explained by each axis, from 0 to 1. All three are zero when all points coincide. |
| 5 | `[N,3]` | Centered coordinates in the PC1, PC2, PC3 basis, in the original input order |

Run this command from the project root to compare both presets and a seeded random cloud with scikit-learn.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -p test_pca.py -v
```

### Check the CART classification tree

The `cart` Python runner uses scikit-learn's Gini criterion. Send the sample START command over the `mlviz.v2` WebSocket to run 12 points from three classes. Each point has the form `[x₁, x₂, label]`. Set `max_depth` to limit tree depth, or omit it to keep growing until no valid split remains. [Sample START command](../../tests/fixtures/cart-2d.json)

The runner sends one frame at step 0. Each row corresponds to one node, with the root at row 0.

| Tensor | Contents |
| --- | --- |
| 1 · `f32[N,5]` | The five columns hold the feature index (0 or 1 at a split), left child, right child, predicted label, and sample count. Both children are −1 for a leaf. Integer labels from −2²⁴ to 2²⁴ are stored exactly. |
| 2 · `u8[N,8]` | Eight bytes per node hold scikit-learn's original little-endian float64 threshold. Read the threshold only at split nodes. |

To traverse the tree in JavaScript, compare `Math.fround(x[feature]) <= threshold` and go left when true. In the sample, `(3, 2)` goes from node 0 through node 2 to leaf 4 and predicts class 2. The command below checks paths, leaves, and labels against scikit-learn.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -p test_cart.py -v
```

| Directory | Contents |
| --- | --- |
| `frontend/src/plugins/` | Algorithm interfaces, presets, and lessons |
| `frontend/src/core/` | Compute session connections and tensor decoding |
| `backend/app/runners/` | Python computation runners |
| `tests/fixtures/` | Test data shared by Python and TypeScript |
