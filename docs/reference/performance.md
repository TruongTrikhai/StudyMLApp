# Performance measurements

Benchmark method and results for version 1.0.0 on one Windows machine. Compare runs only under the same conditions.

## Core performance baseline

The [benchmark](../../frontend/tests/benchmark.mjs) builds the production frontend and runs nine cases across the eight Core entries. Use the same case order, display settings, playback speed and GPU for comparisons.

**Repeat on Windows.** Run setup and install the Playwright Chromium shell, as described in [Development and testing](./testing.md#development-and-testing). Stop the development launcher to free ports 5173 and 8000. From the repository root, start a fresh Python process in one terminal.

```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --log-level warning
```

In a second terminal at the root, run the following command. It starts and closes its own preview server and prints one JSON record per case. After it finishes, press `Ctrl+C` in the Python terminal.

```powershell
corepack pnpm --filter studio-frontend bench:core
```

**Reference run.** Application revision `5dd6a2e`, Windows 11 x64 build 26300, Core i5-12500H (12 cores, 16 threads), 15.7 GiB usable RAM and GeForce RTX 3050 Laptop (4 GiB, driver 621.47). Headless Chromium 159.0.8154.6 used ANGLE D3D11 on the NVIDIA GPU at 1440 × 900, device scale 1. The first 60 idle intervals after connection averaged 38.3 FPS. Most warmed cases settled near 60 FPS. The backend used Python 3.12.10 and PyTorch 2.11.0+cu128.

**Runs.** Each case starts with one discarded warm-up. Playback runs at 4× where available. Steps count returned model states, including initialization where present. The runner checks each step ID in order. It measures five runs each for regression and MLP and 20 each for the other cases.

| Preset and input | Steps | Wait intervals | Waiting FPS | Session FPS | Gap P95 (ms) | Gaps >25 ms | First result (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear regression · 1,200 points, 40 updates | 41 | 274 | 55.7 | 53.2 | 16.8 | 3.5% | 37.7 |
| RBF SVM 2D · 36 points on two moons, C = 2, γ = 1 | 1 | 63 | 60.0 | 60.0 | 16.7 | 0.0% | 64.7 |
| RBF SVM 3D · same two moons, C = 2, γ = 1 | 1 | 23 | 60.0 | 60.0 | 16.8 | 0.0% | 97.4 |
| CART · 12 points, 3 classes, depth 2 | 1 | 20 | 60.0 | 60.0 | 16.8 | 0.0% | 32.2 |
| K-Means · 6 points in 2D, K = 2, seed 35 | 3 | 66 | 60.0 | 60.0 | 16.8 | 0.0% | 31.2 |
| PCA · 8 points in 3D, spread in three directions | 1 | 20 | 59.9 | 35.5 | 50.1 | 32.8% | 72.6 |
| MLP · 16 XOR points, 80 epochs, seed 28 | 81 | 642 | 60.0 | 60.0 | 16.7 | 0.0% | 42.5 |
| LeNet-5 · 7 → 0, two 28 × 28 images, seed 31 | 2 | 81 | 60.0 | 60.0 | 16.7 | 0.0% | 55.5 |
| Transformer · `red fox runs`, decoder prefixes, seed 36 | 4 | 122 | 60.0 | 59.9 | 16.8 | 0.1% | 56.1 |

- **Waiting FPS** uses the browser's `requestAnimationFrame` timestamps. Count each frame interval that overlaps a wait from Python's `computing` status to the first packet or from a playback acknowledgement to the next packet. Divide the number of intervals by their total duration in seconds. This measures browser responsiveness during requests, including transport. Short fits can overlap just one interval per run.
- **Session FPS** covers the full interval from `computing` through the final UI update, including playback delays between packets. Gap P95 and the share of gaps over 25 ms use this same set of intervals. Both FPS columns measure browser frame cadence. A single model step may span many browser frames.
- **First result** is the median time from sending `START` to the animation callback after the UI first shows a returned step. This allows a paint opportunity and estimates visual latency without measuring the physical display.

### Slider response

The runner clicks alternately at the two ends of each range and checks the value sent to Python. After two warm-ups, it measures 20 releases per control from `pointerup` to the first result using the same display estimate. For multi-step runs this may be step 0. Regression, CART and K-Means include the 80 ms debounce. SVM applies changes on release.

| Preset and range | P50 (ms) | P95 (ms) |
| --- | ---: | ---: |
| Linear regression · Learning rate 0.01 ↔ 0.5 | 125.9 | 128.6 |
| RBF SVM 2D · Gamma (γ) 0.1 ↔ 8 | 76.3 | 90.3 |
| RBF SVM 3D · Gamma (γ) 0.1 ↔ 8 | 77.4 | 79.0 |
| CART · Maximum depth 1 ↔ 2 | 127.8 | 130.8 |
| K-Means · Number of clusters (K) 1 ↔ 6 | 127.4 | 128.8 |

### Process memory

Windows samples each case after its measured runs, before the slider checks. RAM is the process working set, summed over Chromium's processes for the browser column. VRAM is dedicated memory reported by Windows GPU counters for the same process IDs. Zero indicates no dedicated allocation detected at MiB precision. The same server and browser stay open throughout, so these snapshots include retained caches and shared pages. Peak usage and per-model allocations may differ. The runner omits unavailable counters.

| After preset | Python RAM (MiB) | Chromium RAM (MiB) | Python VRAM (MiB) | Chromium VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Linear regression | 68 | 296 | 0 | 103 |
| RBF SVM 2D | 141 | 318 | 0 | 140 |
| RBF SVM 3D | 141 | 356 | 0 | 167 |
| CART | 144 | 372 | 0 | 169 |
| K-Means | 144 | 345 | 0 | 176 |
| PCA | 145 | 329 | 0 | 206 |
| MLP | 1080 | 320 | 113 | 208 |
| LeNet-5 | 1183 | 343 | 113 | 213 |
| Transformer | 1189 | 343 | 113 | 225 |

### PCA reruns

The 3D PCA plot used to discard its WebGL context every time **Run model** cleared the previous result. The preset now owns the renderer. If the axes, plane extents, points and projections match the new result, it reuses the scene. A new run still removes the plot while waiting for Python and resets the camera, point selection and projection progress. Changing datasets or leaving PCA releases the scene.

We traced WebGL calls over five reruns at a fixed size. Each rerun previously drew the scene three times (79 draw calls), created one context and eight shader programs, and uploaded four label textures. The revised build drew the scene once (26 draw calls) and reused those GPU resources on all five reruns.

The table compares the **Spread in three directions** case across two complete runs of `bench:core` on the reference machine. Each includes one warm-up and 20 measured PCA runs.

| Measurement | Baseline | With reuse |
| --- | ---: | ---: |
| Waiting FPS | 59.9 | 60.0 |
| Session FPS | 35.5 | 60.0 |
| Frame gap P95 | 50.1 ms | 16.7 ms |
| Gaps over 25 ms | 32.8% | 0.0% |
| Median time to the first result | 72.6 ms | 32.5 ms |

Idle cadence at startup differed between the two full benchmarks (38.3 and 60.0 FPS). We also tested PCA alone in two sets of 20 reruns per build, reversing the build order for the second set. Both builds reached 60.0 session FPS in isolation. The trace confirms fewer draw calls. The full benchmark cannot isolate how much of the FPS change came from this optimization.

The 60 FPS target applies to browser cadence during reruns. PCA returns one step per fit and still creates the scene on first use.
