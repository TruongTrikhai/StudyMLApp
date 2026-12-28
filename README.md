# StudyMLApp

[![CI](https://github.com/TruongTrikhai/StudyMLApp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/TruongTrikhai/StudyMLApp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-08776b)](LICENSE)

Most machine learning demos show a finished picture. StudyMLApp runs the real computation on your computer and shows **every step of it**: a line moving toward the data, a tree choosing its next split, an attention row ignoring future tokens. Python computes, the browser draws, and you can pause, step back, change a parameter or cancel at any moment.

**[Version 1.0.0](RELEASE.md)** has 11 plugins, 27 presets and three visualization engines. It is checked by 85 Python tests, 34 frontend unit tests and 61 browser tests, all of which run in CI.

> **Tiếng Việt.** Ứng dụng chạy thật các thuật toán machine learning trên máy bạn và vẽ lại từng bước, từ hồi quy tuyến tính đến Transformer. Bộ hướng dẫn 12 bài giải thích mọi phần của project từ đầu nằm ở [docs/](docs/README.md).

[Quick start](#quick-start) · [How it works](#how-it-works) · [Engineering notes](#engineering-notes) · [Documentation](#documentation) · [Limitations](#limitations)

![StudyMLApp showing an RBF support vector machine in 3D beside its lesson and parameter sliders](docs/images/studio.png)

## What is inside

| Engine | Plugins | What you can inspect |
| --- | --- | --- |
| Spatial | Linear / Logistic Regression, Ridge / Lasso, SVM, CART, XGBoost, K-Means, DBSCAN, PCA | Points, boundaries, regions and trees in 2D and 3D |
| Neural | MLP, LeNet-5 | Layers, weights, activations, kernels and feature maps |
| Attention | Vanilla Transformer | Queries, keys, values, masks and every attention row |

Each plugin has a lesson with **Intuition**, **Math** and **Pseudocode**. Select a symbol in a formula and the matching part of the picture lights up.

| | |
| --- | --- |
| ![CART decision tree with the path of one sample](docs/images/cart.png) | ![PCA plane fitted to points in 3D](docs/images/pca.png) |
| ![MLP hidden layer bending the input grid](docs/images/mlp.png) | ![Transformer attention matrix with a causal mask](docs/images/transformer.png) |

## Quick start

Install [Git](https://git-scm.com/downloads), [Node.js](https://nodejs.org/en/download) 22.12 or later, and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv finds Python 3.11 or 3.12, or downloads it if needed.

```shell
git clone https://github.com/TruongTrikhai/StudyMLApp.git
cd StudyMLApp
node --run setup
```

The first setup needs an internet connection. On x64 Windows and Linux it downloads the CUDA build of PyTorch, which is several GB. A GPU is optional. Run the same command again after pulling changes.

Then start both services from the same directory.

| System | Command |
| --- | --- |
| Windows PowerShell | `powershell -NoProfile -ExecutionPolicy Bypass -File .\dev-local.ps1` |
| Linux or macOS | `bash ./dev-local.sh` |

Keep the terminal open and visit [http://127.0.0.1:5173](http://127.0.0.1:5173/).

1. Choose **Linear / Logistic Regression** and click **Run model**. The line settles at a slope of 2 and an intercept of 1.
2. Click **Step back** a few times to see how it got there.
3. Open **Math** and select **w**. The slope triangle on the plot lights up.

Press `Ctrl+C` in the same terminal to stop. Closing the browser leaves the services running.

<details>
<summary>If something does not start</summary>

- Scroll down to **Local environment → Services**. You should see **Frontend → Running** and **Compute server → Connected**. If the server is still starting, select **Check again**.
- The [Python API](http://127.0.0.1:8000/api/health) and the [frontend proxy](http://127.0.0.1:5173/api/health) should both return `"status":"ok"` and the version shown in the Studio header. If the versions differ, stop the earlier instance and launch both services again from the same directory.
- The Windows launcher reuses healthy Studio services and starts any missing one. If it printed `Studio is already running` or reused a service, stop that service in its original terminal.
- If port 5173 or 8000 is occupied, find the application that owns it and close it from its own terminal. The Windows launcher writes service logs to `.local-run/`.

</details>

## How it works

```mermaid
flowchart LR
    U["You change a slider"] --> B["Browser<br/>React and Three.js"]
    B -- "JSON: parameters, revision" --> S["Session<br/>FastAPI WebSocket"]
    S --> R["Runner<br/>one generator per algorithm"]
    R -- "one step at a time" --> S
    S -- "binary frame: tensors" --> B
    B -- "ACK: send the next step" --> S
    S <--> C["Cache<br/>last 64 heavy steps"]
```

- **A runner is a Python generator.** It yields the state after each step, so the session can pause or stop between steps.
- **Tensors travel as binary frames** with a 16-byte header and 8-byte alignment. The browser reads them as typed arrays without parsing text.
- **A plugin is one folder.** The registry finds it at build time. `pnpm new-plugin my-algorithm --engine=spatial-manifold` creates the lesson, the scene, a dataset and the Python runner.

## Engineering notes

The algorithms are the visible part. Most of the work went into keeping the picture correct while someone clicks around quickly.

| Problem | Solution | Where |
| --- | --- | --- |
| A late result from an old run overwrites the new one | Every frame carries a session ID, and every update a revision number. Stale frames are dropped. | [session.py](backend/app/session.py), [liveSession.ts](frontend/src/core/session/liveSession.ts) |
| Python computes faster than the screen can show | The runner waits for an ACK before it computes the next step. | [session.py](backend/app/session.py) |
| Dragging a slider starts dozens of runs | Changes are debounced, and only the final step is computed for a preview. | [liveSession.ts](frontend/src/core/session/liveSession.ts) |
| A long history fills the browser's memory | The browser keeps up to 500 light steps. Heavy steps stay in a 64-step server cache. | [playback.ts](frontend/src/core/playback/playback.ts) |
| A picture can look right and be wrong | Results are compared with scikit-learn, hand-worked values or a second implementation. | [Testing](docs/reference/testing.md) |

**Measured effect.** On one Windows laptop, rerunning PCA in 3D went from 79 draw calls to 26 after the scene was reused. [Release notes](RELEASE.md#performance-comparison) list the frame rates of nine cases, before and after, with the conditions under which they were measured.

## Repository layout

```text
backend/app/            FastAPI server, sessions, binary protocol, PyTorch runtime
backend/app/runners/    one Python file per algorithm
backend/tests/          85 tests
frontend/src/core/      protocol, session, playback, lessons, scenes
frontend/src/plugins/   one folder per algorithm
frontend/tests/         unit tests, browser tests, benchmark
tests/fixtures/         datasets shared by both languages
scripts/                setup and the plugin generator
docs/                   Vietnamese guide, English reference pages, images
```

## Documentation

| Document | Contents |
| --- | --- |
| [Vietnamese guide](docs/README.md) | 12 chapters: architecture, protocol, sessions, plugins, every algorithm with worked numbers, code map, glossary |
| [Model walkthroughs](docs/reference/walkthroughs.md) | Hands-on tours of each plugin with the values you should see |
| [Testing](docs/reference/testing.md) | Every test suite, numerical tolerances and acceptance checks |
| [Performance](docs/reference/performance.md) | Benchmark method, slider latency and memory |
| [Release notes](RELEASE.md) | What 1.0.0 contains, before-and-after measurements, known limits |

## Development

Run these from the repository root. If `pnpm` is not on your PATH, use `corepack pnpm`.

```shell
uv run --directory backend --locked python -m unittest discover -s tests
pnpm --filter studio-frontend test
pnpm --filter studio-frontend build
```

With Studio running, the browser tests need Chromium once.

```shell
pnpm --filter studio-frontend exec playwright install chromium --only-shell
pnpm --filter studio-frontend test:e2e
```

[CI](.github/workflows/ci.yml) runs all of them on Linux for every push, with Python 3.11 and 3.12 and the CPU build of PyTorch.

### Tested configuration

| Component | Local machine |
| --- | --- |
| System | Windows 11 x64 build 26300, Windows PowerShell 5.1 |
| Hardware | Intel Core i5-12500H, 15.7 GiB usable RAM, GeForce RTX 3050 Laptop GPU |
| Runtime | Node.js 24.14.1, pnpm 10.32.1, uv 0.13.12, Python 3.12.10, PyTorch 2.11.0+cu128 |
| Browser | Headless Chromium 159.0.8154.6 with SwiftShader |

## Limitations

- **It is a learning tool, not a training platform.** Scores on screen describe the points in the preset. There is no held-out test set, so they say nothing about new data.
- **LeNet-5 and the Transformer use fixed, untrained weights.** They show how the numbers flow. They do not recognize digits or translate text.
- **Inputs are small.** Most spatial plugins accept up to 5,000 points, RBF SVM 3,000 and MLP 1,024. Transformer sequences stop at 32 tokens per side.
- **It runs on one machine.** Both services listen on `127.0.0.1` with fixed ports 5173 and 8000. There is no login and no hosted version.
- **Tested only with Chromium.** Firefox, Safari, macOS and Apple GPUs have not been checked.

## License

[MIT](LICENSE)
