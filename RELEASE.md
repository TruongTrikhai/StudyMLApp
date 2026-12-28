# StudyMLApp 1.0.0

**Local release · 11 plugins · 27 presets · 3 visualization engines**

Start with the [installation and launch instructions](./README.md#quick-start). If you received a source archive, extract it and run `node --run setup` in the folder containing `package.json`. The Studio header should show **v1.0.0**. The [compute server](http://127.0.0.1:8000/api/health) should report the same version.

## Release walkthrough

**How does one tree change a prediction?** Follow point P5, whose target is 7. Use one browser tab throughout the demonstration.

1. In **Algorithm catalog**, select **XGBoost**. Keep **Eight points on a staircase** and a learning rate of **0.5**. Set playback **Speed** to **4×**. Click **Run model** and wait for **Tree 6 of 6**.
2. Drag **Boosting rounds** from **6** to **2** and release. The preview shows **Final step only**. Click **Run model** again to record both trees and the starting mean.
3. Under **Inspect point**, choose **P5 (x = 4, y = 7)**. Its prediction is **6.92**. Click **Step back** once. At **Tree 1 of 2** the prediction is **6.2**.
4. Open **Math** and click the **Δₜ** formula. The right leaf, **x ≥ 4**, lights up. The plot rings P5 through P8. All four share the same correction of `0.5 × 12 / (4 + 1) = 1.2`, taking the starting mean from 5 to 6.2. The second tree adds another 0.72.
5. Switch to **LeNet-5** and run the default digit 7. The tree disappears and the network reports **All 13 shapes match**. Switch to **Vanilla Transformer** and run **Reverse three words · red fox runs**. The attention view replaces the image, and the token IDs, masks and outputs match the saved CPU reference.

For a longer tour, [restart a regression after cache eviction, compare two digits and inspect a masked attention row](./docs/reference/walkthroughs.md#three-engine-demo).

## Accepted plugins

The eight Core plugins have 19 presets. The three extensions add eight. Regression modes, SVM kernels and regularization choices share their respective catalog entries.

| Engine | Plugin | Presets | Acceptance example |
| --- | --- | ---: | --- |
| 1 · Spatial | Linear / Logistic Regression | 3 | Fit slope 2 and intercept 1, then classify all 10 binary examples correctly. |
| 1 · Spatial | Support Vector Machine (SVM) | 2 | On two moons, the linear kernel classifies 32/36 points correctly and RBF classifies 36/36. |
| 1 · Spatial | Decision Tree (CART) | 3 | Follow (3, 2) to the leaf predicting class 2 at depth 2. |
| 1 · Spatial | K-Means | 2 | With seed 35 and two clusters, the sum of squared distances is 22. |
| 1 · Spatial | PCA | 2 | The first two components retain 80% of the variance on the three-direction preset. |
| 2 · Neural | Multilayer Perceptron (MLP) | 2 | At epoch 80 the XOR loss is about 0.01266. |
| 2 · Neural | LeNet-5 | 3 | For digit 7, the center of conv2 channel 3 reads about 0.36906 before ReLU. |
| 3 · Attention | Vanilla Transformer | 2 | The final decoder logit for `red` is about 0.64311. Future tokens have zero attention weight. |
| 1 · Extension | Ridge / Lasso | 4 | At α = 1, the first dataset gives Ridge weights [1.6, 0.2] and Lasso weights [1, 0]. |
| 1 · Extension | DBSCAN | 2 | At ε = 1 and Min samples = 4, the first dataset yields two clusters and one noise point. |
| 1 · Extension | XGBoost | 2 | At η = 0.5, P5 moves from 5 to 6.2 to 6.92 over the first two trees. |

## Performance comparison

Each pair reads **baseline (`5dd6a2e`) → 1.0.0**. Both production runs used the [same nine Core cases](./docs/reference/performance.md#core-performance-baseline) on Windows 11, an i5-12500H, 15.7 GiB usable RAM and an RTX 3050 Laptop GPU. Chromium 159.0.8154.6 used D3D11 at 1440 × 900. Each run discarded one warm-up per case, then measured 150 runs, 870 model states and 100 slider releases at 4× playback where available.

| Case | Runs | Session FPS | First result, median ms | Frame gaps >25 ms, % | Slider release, median ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear regression · 1,200 points | 5 | 53.2 → 60.0 | 37.7 → 31.4 | 3.5 → 0.0 | 125.9 → 114.4 |
| RBF SVM · 2D | 20 | 60.0 → 60.0 | 64.7 → 32.4 | 0.0 → 0.0 | 76.3 → 47.9 |
| RBF SVM · 3D | 20 | 60.0 → 60.0 | 97.4 → 64.6 | 0.0 → 0.0 | 77.4 → 47.5 |
| CART | 20 | 60.0 → 60.0 | 32.2 → 32.7 | 0.0 → 0.0 | 127.8 → 114.8 |
| K-Means | 20 | 60.0 → 60.0 | 31.2 → 32.3 | 0.0 → 0.0 | 127.4 → 114.7 |
| PCA · 3D | 20 | 35.5 → 60.0 | 72.6 → 32.2 | 32.8 → 0.0 | — |
| MLP · XOR | 5 | 60.0 → 60.0 | 42.5 → 32.2 | 0.0 → 0.0 | — |
| LeNet-5 · 7 → 0 | 20 | 60.0 → 60.0 | 55.5 → 32.5 | 0.0 → 0.0 | — |
| Transformer · decoder prefixes | 20 | 59.9 → 60.0 | 56.1 → 32.3 | 0.1 → 0.0 | — |

Session FPS measures browser frame cadence. The slider column measures time from release to the first visible result. A dash means the preset has no model slider. CART and K-Means took 0.5 ms and 1.1 ms longer to show the first result in this run. The timing comparison covers the Core presets only.

**PCA showed the largest change.** Reusing the WebGL scene reduced draw calls from 79 to 26 per rerun. The 95th percentile frame gap fell from 50.1 to 16.8 ms. Startup idle cadence also varied between runs (38.3 and 42.4 FPS), and [isolated PCA comparisons](./docs/reference/performance.md#pca-reruns) reached 60 FPS on both builds. The full-run difference cannot be attributed solely to scene reuse.

**Memory after the last preset** includes caches accumulated across all nine cases. These are process snapshots in MiB. Peak usage may be higher.

| Process | RAM before → 1.0.0 | Dedicated GPU memory before → 1.0.0 |
| --- | ---: | ---: |
| Python | 1,189 → 1,204 | 113 → 113 |
| Chromium | 343 → 378 | 225 → 235 |

## Verification

A clean Windows source copy used the machine's package caches. Both lockfiles retained their SHA-256 hashes during setup. The production build and TypeScript checks passed.

| Check | Passed |
| --- | ---: |
| Python tests | 85/85 |
| Frontend unit tests | 34/34 |
| Chromium end-to-end tests | 61/61 |
| Release subset, also run separately | 10/10 |

The release subset closed all 27 sessions and ignored 26 delayed frames. No tracked textures remained. Both health endpoints returned version 1.0.0. The browser tests used SwiftShader, while the performance comparison used the NVIDIA GPU.

With Studio running and [Playwright Chromium installed](./docs/reference/testing.md#development-and-testing), run the release checks from a second terminal at the repository root.

```shell
pnpm --filter studio-frontend test:release
```

This covers the walkthrough, all 81 lesson views, [18 numerical comparisons](./docs/reference/testing.md#release-checks) and cleanup across all 27 presets. Use `corepack pnpm` in place of `pnpm` if needed. The [full test commands](./docs/reference/testing.md#development-and-testing) also exercise cancellation, cache eviction, invalid inputs and delayed responses.

## Known limits

- **Environment.** The verified configuration is [Windows 11 with Chromium](./README.md#tested-configuration). Linux and macOS have launch scripts but were not tested for this release. CI has since run the full test suite on Linux. Use a WebGL-capable browser for 3D scenes. Vite warns about the 515.48 kB minified Three.js chunk.
- **Local sessions.** The launcher uses ports 5173 and 8000. Stop it with `Ctrl+C` in the original terminal. An abrupt shutdown can leave a Python worker on port 8000. A new plugin starts with an empty timeline.
- **Playback.** History holds up to 500 lightweight steps in the browser or 64 heavy steps on the server. Use [Restart from step 0](./docs/reference/walkthroughs.md#restart-from-step-0) for expired steps. A slider preview may contain only the final step.
- **Inputs.** Most Engine 1 plugins accept up to 5,000 points. RBF SVM accepts 3,000 and MLP accepts 1,024. XGBoost uses a single input feature, up to 12 rounds and at most one split per tree. LeNet-5 uses 28 × 28 grayscale inputs. Transformer sequences are limited to 32 tokens per side.
- **Interpretation.** LeNet-5 and the tiny Transformer use fixed, untrained weights for inspecting computations. The decoder replay uses supplied prefixes. The examples do not establish recognition or language quality.
