# StudyMLApp

StudyMLApp is a machine learning studio that runs on your computer. Watch a regression line change at each training step, move a classification threshold to explore a decision boundary, or trace a sample through a CART tree. Python trains the models and streams results over WebSocket to the React frontend.

**[Version 1.0.0](./RELEASE.md)** includes 11 plugins, 27 presets and three visualization engines. See the [release walkthrough](./RELEASE.md#release-walkthrough), [performance comparison](./RELEASE.md#performance-comparison) and [known limits](./RELEASE.md#known-limits).

[Install](#install-all-dependencies-after-cloning) · [Start](#run-the-application) · [Three-engine demo](#three-engine-demo) · [Restart from step 0](#restart-from-step-0) · [Stop](#stop-the-application)

## Install all dependencies after cloning

Install Git, Node.js 22.12 or later (with npm), and uv. The first installation needs an internet connection. uv finds a compatible Python 3.11 or 3.12 interpreter and can download one if needed. [Download Node.js](https://nodejs.org/en/download) · [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```shell
git clone https://github.com/TruongTrikhai/StudyMLApp.git
cd StudyMLApp
```

From the `StudyMLApp` directory, run **one command** on Windows, macOS, or Linux to install both frontend and backend dependencies.

```shell
node --run setup
```

The setup command uses the project's pinned pnpm version to install JavaScript packages from `pnpm-lock.yaml`. uv creates the Python environment in `backend/.venv` and installs the packages from `backend/uv.lock`. Run the same command after pulling changes.

## Run the application

From the same directory, run the command for your operating system.

**Windows · PowerShell**

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\dev-local.ps1
```

**Linux or macOS · Bash**

```bash
bash ./dev-local.sh
```

Keep the terminal open. Open [Studio on port 5173](http://127.0.0.1:5173/) and scroll down to **Local environment → Services**. Look for **Frontend → Running** and **Compute server → Connected**. If the server is still starting, select **Check again**. Both the [Python API](http://127.0.0.1:8000/api/health) and the [frontend proxy](http://127.0.0.1:5173/api/health) should return `"service":"ml-viz-backend"` and `"status":"ok"`. Compare their `version` with the version in the Studio header. If they differ, [stop the earlier instance](#stop-the-application) and launch both services from the same directory.

On Windows, the launcher reuses healthy Studio services and starts any missing one. If it reports an occupied port, check which application owns port 5173 or 8000. Close that application from its own terminal if appropriate, then retry. The Windows launcher writes service logs to `.local-run/`.

### Tested configuration

This is the machine used for the walkthrough. Hardware requirements may vary.

| Component | Tested with |
| --- | --- |
| System | Windows 11 x64 build 26300, Windows PowerShell 5.1 |
| Hardware | Intel Core i5-12500H, 15.7 GiB usable RAM, GeForce RTX 3050 Laptop GPU |
| Runtime | Node.js 24.14.1, pnpm 10.32.1, uv 0.13.12, Python 3.12.10, PyTorch 2.11.0+cu128 |
| Browser check | Headless Chromium 159.0.8154.6 with SwiftShader |

## Three-engine demo

Return to **Algorithm Studio** and use one browser tab throughout. Choose each plugin in **Algorithm catalog** and its preset in **Mode / dataset**. All inputs are built in. Switching plugins clears the previous timeline.

### Engine 1 · Fit a line

1. Choose **Linear / Logistic Regression** and **Linear Regression · 7 points on y = 2x + 1**. Set **Speed** to **4×**, click **Run model** and wait for **Complete · Step 40**.
2. Check that **Slope w** is `2.00000` and **Intercept b** is `1.00000`. Open **Math** and select **w** in the lesson. The triangle on the line shows a rise of two for a run of one.

### Restart from step 0

1. Switch to **Linear Regression · 1,200 points**. Set **Speed** back to **4×**. Move **Learning rate** all the way left to **0.01** and **Training steps** all the way right to **120**. Let the automatic update finish, then click **Run model** to record the full run.
2. At step 120, the striped section of **Training history** marks steps 0–56 as locked. In this example the cache holds the latest 64 steps, so **Play** at the end can only replay steps 57–120. Click **Step back** to check that step 119 is available.
3. Click **Restart from step 0**. Studio starts a new computation with the same data and settings. At **Paused · Step 0**, the stripes disappear and **Slope w** returns to `0.00000`. Use **Step forward** to inspect step 1 or **Play** to continue.

If a slider update says **Final step only**, click **Run model** to generate the intermediate steps. [More playback checks](#verify-the-playback-cache-limits)

### Engine 2 · Compare two images

1. Choose **LeNet-5** and **Digit sequence · 7 → 0**. Click **Run model** and wait for step 1.
2. Select **pool2** in the lesson and set **Channel** to **1** in **Feature maps**. Leave the center cell selected. At row 2, column 2, the lesson shows a **PyTorch value** near `0.10582` for digit 0.
3. Click **Step back** in **Image history**. The same cell reads about `0.82709` for digit 7. This compares activations from fixed, untrained weights.

### Engine 3 · See which tokens are masked

1. Choose **Vanilla Transformer** and **Replay decoder prefixes · red fox runs**. Click **Run model** and wait for step 3.
2. Set **Mask** to **Decoder self-attention**, **Head** to **1** and **Query token** to **1 · runs**. Open **Math** and set **Formula step** to **4. Softmax**.
3. Click **Step back** in **Decoder prefix history**. At **Step 2 / 3**, the **Result row** is `[0.5772, 0.4228, 0.0000]` for `<bos>`, `runs` and `fox`. The causal mask gives `fox` zero weight because it comes after the query.

## Stop the application

Press `Ctrl+C` in the terminal that started Studio. Closing the browser leaves the services running. If Windows printed `Studio is already running` or reused one service, stop each service in its original terminal. To start again, repeat the [launch command](#run-the-application).

## Try the models

Under **Local environment → PyTorch device and layers**, select **Check PyTorch**. The Studio runs `(2, 1)` and `(−1, 3)` through a small network. The report shows the PyTorch version, the output tensor's device, and the layers in execution order. Each layer runs once. The output shapes are `2 × 3` for hidden, `2 × 3` for relu, and `2 × 1` for output.

In **Activation heatmap**, switch **Activation layer** between `hidden`, `relu`, and `output`. Rows follow the input points from top to bottom. Columns follow the layer outputs from left to right. For this input, `hidden` produces `[[2, 1, 3], [-1, 3, 2]]`. ReLU changes only the bottom-left cell to zero. The output layer shows `[[1], [4]]`. All three plots share the same scale from −1 (blue) to 4 (yellow).

The heatmap requests 8-bit activations with a minimum and maximum per tensor. The WebGL shader decodes each sample into activation units before applying the shared color scale. The reusable scene also accepts float32 values and raw float16 bits, and can display one channel of a row-major `[C, H, W]` tensor at a time.

The runner selects CUDA when PyTorch can use an NVIDIA GPU, then MPS on a compatible Mac, then CPU. The `node --run setup` command includes PyTorch. The first install on x64 Windows or x86-64 Linux downloads a CUDA 12.8 build of several GB. [Using PyTorch with uv](https://docs.astral.sh/uv/guides/integration/pytorch/)

On Intel Macs, setup selects PyTorch 2.2.2 and NumPy 1.26. On Apple Silicon, the locked PyTorch build requires macOS 14 or later.

Choose an algorithm from the catalog, select a mode, and click **Run model**.

Each algorithm's header lists its compute backend and architecture fidelity. **Controls** shows the current point count and limit, or the accepted image or sequence size. For example, the SVM limit changes from 5,000 points with the linear kernel to 3,000 with RBF. Regression, Ridge / Lasso, CART, K-Means, and DBSCAN update after you pause while dragging a model slider. SVM and XGBoost apply the change when you release the slider. PCA, MLP, LeNet-5, and Vanilla Transformer use preset model parameters.

| Mode | What to try |
| --- | --- |
| Linear Regression | Run the default 40 steps on seven points from `y = 2x + 1`. Compare the prediction with the reference line as the slope approaches 2, the intercept approaches 1, and MSE approaches zero. |
| Logistic Regression | Read the probability of class 1 next to each point. Move **Classification threshold** to see the decision boundary and the number of correct predictions change. |
| Ridge / Lasso | [Compare the two penalties](#compare-ridge-and-lasso) on two datasets. Use the shortcuts below **Penalty α** to see which weight Lasso sets to zero first. |
| Support Vector Machine (SVM) | Compare the linear and RBF kernels on the same two moons. Rings mark the support vectors. In RBF mode, release the **Gamma (γ)** slider to recompute the boundary and margins. Select **3D** to rotate the decision surface with the mouse. |
| Decision Tree (CART) | Follow the **True** and **False** branches to the predicted class at a leaf. On the 12-point dataset, select **Node 2** to see the `x₂ ≤ 1` split and the six samples that reach it. **Leaf 4** predicts class 2 and receives two samples. |
| XGBoost | [Follow one prediction across trees](#follow-one-prediction-across-trees). Compare the current fit with the previous one and inspect the error that remains. |
| K-Means | Change **Number of clusters (K)** or **Initialization seed**, or drag on the plot to add points. Open **Math** or **Pseudocode** to see cluster assignments and center updates. |
| DBSCAN | [Explore a neighborhood](#explore-dbscan-neighborhoods) and change **Epsilon (ε)** or **Min samples**. Rewind the search to see a point change from noise to border. |
| PCA | Select a point in the 3D scene and open **Math** to follow centering, projection, and explained variance. Compare the two eight-point datasets to see why PC1–PC2 retains 99.2% of the variance in one and 80% in the other. |
| Multilayer Perceptron (MLP) | Train on 16 XOR points. In **Layer space**, follow a point and the surrounding grid from the input through the hidden layer, tanh, and the output. Use **Training history** to compare epochs. |
| LeNet-5 | Run a seven or a zero through the same network. Select a convolution or pooling layer to see its formula, measured output shape, and feature map. |
| Vanilla Transformer | Select an attention head and a query token to compare recomputed weights with PyTorch. Inspect the three attention masks and compare the model outputs with a saved CPU reference. |

In **Decision Tree (CART)**, choose **12 points · 3 classes** and reduce **Maximum depth** from 2 to 1. The upper-right region merges with the region predicting class 1. The two class 2 dots retain their true label colors, and correct predictions fall from 12/12 to 10/12. In **Decision regions**, select **3D** and drag to rotate the cross sections.

At depth 2, click **(3, 2)** in either view. The tree highlights **Root node 0 → Node 2 → Leaf 4** and predicts class 2. Select **Node 2** on the path to highlight `x₁ > 0`. **Math** shows four class 1 samples and two class 2 samples, with Gini impurity about 0.444. Click either child Gini value to inspect its region. **Pseudocode** highlights the right branch because `x₂ = 2` exceeds the threshold of 1.

To compare tree shapes, change **Mode / dataset** and select **Run model**.

- **16 points · Multiple splits** produces four regions at depth 3. Click `(-3, -3)` and `(3, 3)` to trace the points to leaves 1 and 6. Both regions have the same color because both leaves predict class 0.
- **6 points · One class** produces one region. Click any point to see a path containing only leaf 0. It predicts class 7 and has zero Gini impurity in **Math**.

After running a model, open **Math** under **Lesson**. Select `w` or `b` to inspect the slope or intercept of the regression line. For SVM, select `f = −1` or `f = +1` to highlight a margin. In 3D the camera points toward the selected margin. Select the symbol again to clear it.

In **Pseudocode**, the highlighted line and step number follow the scene, even when you rewind. For linear and logistic regression, step 0 records the initial state and each subsequent step records a gradient update. SVM, Ridge, and Lasso return one result per fit.

### Compare Ridge and Lasso

Select **Ridge / Lasso** in the catalog. Choose **Ridge · L2 penalty** or **Lasso · L1 penalty** and click **Run model**. This first pair uses all four combinations of −1 and 1 for the two features, with `y = 2x₁ + 0.25x₂`. A second pair uses correlated features. [View both datasets](./tests/fixtures/ridge-lasso.json).

Move **Penalty α** from 0 to 4 in steps of 0.05. Pause while dragging to update the fit, use the arrow keys for a single step, or select a value below the slider to jump to a useful comparison. Switching presets clears the previous result and resets α to 1.

The horizontal axis shows the first weight and the vertical axis shows the second. The open circle marks the least-squares fit. The green point minimizes the mean squared error (MSE) within the shaded region. The dashed curve traces other weights with the same MSE, allowing the intercept to adjust.

Open **Math** and select the constraint formula. The plot highlights the blue **L2 disk** for Ridge or the purple **L1 diamond** for Lasso. Select the inequality above the plot to toggle the same highlight. The slider controls the penalty α. The plot derives the bound from the fitted weights using `r = √(w₁² + w₂²)` for Ridge and `r = |w₁| + |w₂|` for Lasso.

| Penalty α | Ridge (w₁, w₂) | Lasso (w₁, w₂) |
| --- | --- | --- |
| 0 | (2, 0.25) | (2, 0.25) |
| 0.25 | (1.88235, 0.23529) | (1.75, 0) |
| 1 | (1.6, 0.2) | (1, 0) |

#### Which weight reaches zero first?

Open **Pseudocode**. The highlighted line identifies the branch used for the displayed fit. Lasso compares each feature's score magnitude |ρ| with α. When |ρ| ≤ α, that weight becomes zero. The panel shows the scores at the fitted weights.

| Lasso preset | Just before the threshold | At the threshold | Prediction |
| --- | --- | --- | --- |
| **Lasso · L1 penalty** | α = 0.20 gives (1.8, 0.05) | α = 0.25 gives (1.75, **0**) | ŷ = 1.75x₁ |
| **Lasso · Correlated features** | α = 0.45 gives (0.075, −1.0875) | α = 0.50 gives (**0**, −1) | ŷ = 3 − x₂ |

In the first example, the fit reaches the right corner of the diamond. In the second, it reaches the bottom corner. At α = 1.5 in the correlated example, both weights are zero and every prediction equals the intercept, 3. Choose **Ridge · Correlated features** and select 0.5 to see both weights stay nonzero.

The NumPy runner centers the inputs and target, leaves the intercept unpenalized, and follows scikit-learn's scaling. Ridge minimizes the sum of squared errors plus `α(w₁² + w₂²)`. Lasso minimizes half the mean squared error plus `α(|w₁| + |w₂|)`. At zero penalty both modes use least squares.

The Python tests check all 81 slider positions for both methods on both Studio datasets and a separate shifted dataset. They compare coefficients, intercepts, predictions, and errors with scikit-learn, using ordinary least squares at α = 0. The Chromium tests also check keyboard input, rapid slider changes, formula highlighting, and late replies after switching sessions. Run the browser check with Studio open.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -p test_ridge_lasso.py
pnpm --filter studio-frontend test:ridge-lasso
```

### Explore DBSCAN neighborhoods

Select **DBSCAN → Two groups and an outlier**, keep **Epsilon (ε)** at 1 and **Min samples** at 4, then choose **Run model**. The search uses Euclidean distance and counts the center and the points exactly on the circle. A solid point can expand a cluster. A hollow point belongs to a cluster but cannot extend it. A cross marks noise.

1. Open **Math** and select the neighborhood formula. Select P1 on the map or in **Inspect point**. Its disk contains P1, P2, P3, P4 and P5. The four neighbors of P1 are all exactly one unit away.
2. Open **Pseudocode** and rewind **Cluster expansion** to step 1. P2 expands cluster C0 by adding P6 and P7. Gold halos mark changed labels.
3. Return to the last step and inspect P12. At ε = 1 it sees only itself. Select **2** below the slider. The groups merge, and P12 becomes a border point next to the core points P6 and P9.
4. Select **A chain of neighbors** and run again. Step 0 marks P1 as noise. Step 1 adds it to P2's cluster as a border point. Lower **Min samples** to 3 to extend the cluster to P8.

Slider updates in an existing session show the final result. Choose **Run model** for the complete expansion history. The backend accepts up to 5,000 two-dimensional points. It scans seeds in input order and leaves a border point shared by two clusters with the first cluster to reach it.

| Dataset | ε | Min samples | Clusters | Core | Border | Noise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Two groups and an outlier | 1 | 4 | 2 | 3 | 8 | P12 |
| Two groups and an outlier | 2 | 4 | 1 | 11 | 1 | None |
| A chain of neighbors | 1 | 4 | 1 | 1 | 4 | P6, P7, P8 |
| A chain of neighbors | 1 | 3 | 1 | 4 | 4 | None |

The Python tests compare the exact cluster labels, core and border assignments, and noise indices with scikit-learn for all 160 slider combinations across the [two datasets](./tests/fixtures/dbscan.json). They also check duplicates, shared borders, cancellation, and 5,000 coincident points. Run the Chromium check with Studio open.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -p test_dbscan.py
pnpm --filter studio-frontend test:dbscan
```

### Follow one prediction across trees

Select **XGBoost → Eight points on a staircase** and choose **Run model**. Keep **Boosting rounds** at 6 and **Learning rate (η)** at 0.5. The backend runs XGBoost on the CPU and sends the initial mean followed by one regression tree per step. Each tree makes at most one split.

1. Choose **P5 (x = 4, y = 7)** under **Inspect point**. Rewind **Tree iteration** to step 0. The starting prediction is 5, so the residual is 7 − 5 = 2.
2. Select **Step forward** and open **Math**. Select the leaf correction formula to highlight P5–P8. The first tree sends points exactly at the cut to the right leaf, `x ≥ 4`. Its four previous residuals are 2, 2, 4 and 4. With learning rate 0.5 and L2 penalty 1, the correction is `0.5 × 12 / (4 + 1) = 1.2`.
3. Advance one more step. The same four points now have a residual sum of 7.2, so their next correction is 0.72. The dashed line shows the previous prediction. Select either leaf under the plot to inspect its group, or select the residual formula to highlight the remaining gaps.

| Step | Previous prediction for P5 | Tree change | New prediction | Residual | Training RMSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | — | — | 5 | 2 | 3.162 |
| 1 | 5 | +1.2 | 6.2 | 0.8 | 2.059 |
| 2 | 6.2 | +0.72 | 6.92 | 0.08 | 1.472 |

To see how a single point can move farther from its target, switch to **A peak between two valleys**, run the model and inspect **P2 (x = 1, y = 1)**. Between steps 1 and 2, the absolute error at P2 rises from 2 to about 2.361. Training RMSE still falls from 2.734 to 2.398 across all ten points.

The runner accepts 2–5,000 rows of `[x, y]`, 1–12 rounds and learning rates from 0.1 to 1. Releasing a slider during an existing session previews the last round. Choose **Run model** again to record all rounds. [View both datasets](./tests/fixtures/xgboost.json)

The [Python checks](./backend/tests/test_xgboost.py) score every possible split on both example datasets and compute leaf changes from previous residuals. They also fit a separate 12-tree model and compare predictions at every round for all ten learning rates. The absolute tolerance is `0.000002`. Run these commands from the project root with Studio running for the Chromium check.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -p test_xgboost.py
pnpm --filter studio-frontend test:xgboost
```

### Run a local image through LeNet-5

Select **LeNet-5 → Run model** to start with the seven, or choose the zero under **Mode / dataset**. Both images are 28 × 28 grayscale digits on a black background. The runner adds a two-pixel black border on all sides and converts each byte `p` to float32 with `p / 127.5 − 1`. The resulting shape is `[1, 1, 32, 32]` in batch, channel, height, width order. [Digit 7](./tests/fixtures/lenet-seven.pgm) · [Digit 0](./tests/fixtures/lenet-zero.pgm)

Read **Expected** and **Observed** from top to bottom. Two valid 5 × 5 convolutions and two 2 × 2 max pools change the side length from **32 → 28 → 14 → 10 → 5**. ReLU preserves each layer’s shape. The 16 final maps flatten to 400 values, then dense layers produce 120, 84, and 10 outputs. Open **Output logits** to inspect the ten raw scores. The Studio uses the PyTorch tutorial variant and untrained weights initialized with seed 31 for reproducible shape inspection. [PyTorch architecture reference](https://docs.pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html#define-the-network)

In **Feature maps**, choose **conv2** and **Channel 3**. PyTorch forward hooks capture the two convolution, ReLU, and pooling blocks in one pass. All six spatial tensors travel in a single frame, so changing the layer or channel reuses the same result. The color scale covers every channel in the selected layer.

To compare the two images, select **pool2** in **Lesson** or **Layer shapes** and choose **Channel 1** in **Feature maps**. The lesson shows how 2 × 2 max pooling turns each 10 × 10 input map into a 5 × 5 output map. At row 2, column 2 the seven gives about **0.82709**. Switch **Mode / dataset** to **Digit 0**, click **Run model**, and select the same layer and channel. The zero gives about **0.10582** with the same weights. The lesson, outlined cell, and logits now describe the zero.

To rewind between the two images, choose **Digit sequence · 7 → 0** and click **Run model**. After the run finishes, select **pool2 → Channel 1**. In **Image history**, **Step back** restores the seven at step 0 from the Python session cache. **Step forward** returns to the zero at step 1. The selected layer, channel, and cell stay in place while the input image, feature map, lesson value, and logits follow the step. Switching algorithms closes the session and clears its history.

The **8-bit decoding check** compares the decoded bytes with PyTorch’s layer minimum, maximum, and value at the outlined cell. The center cell is selected initially. For the digit 7 preset, conv2 has a minimum of about −1.050166 and a maximum of 0.903412. At channel 3, row 5, column 5 (zero-based), byte 185 decodes to about 0.367136. The PyTorch value is about 0.369064. The absolute error of 0.001928 falls within the half-step bound of 0.003831. In general, a byte `q` decodes to `min + (q / 255) × (max − min)`, with maximum rounding error `(max − min) / 510`.

To inspect a convolution, choose **conv1** or **conv2** and an output **Channel**. Click a cell on the map or move **Output row** and **Output column**. Under **Sliding kernel**, the yellow outline shows the region of the padded digit that can affect that cell. For conv1, the 5 × 5 input patch and its 25 weights give one dot product. For conv2, choose an **Input channel** to inspect one of six 5 × 5 patches from pool1. The calculation uses all six channels and adds the output bias once.

On the digit 7 preset, conv2 channel 3 at row 5, column 5 covers rows and columns 10–23 of the padded digit. The 150 products sum to about 0.35437110. Adding the bias of 0.01469309 gives 0.36906419, matching **PyTorch before ReLU** to seven decimal places. This calculation uses the original float32 inputs and weights.

### Run the Vanilla Transformer reference

Select **Vanilla Transformer → Run model**. The encoder receives `red fox runs <eos> <pad>`. The decoder receives the known prefix `<bos> runs fox red` and scores the next token at each of its four positions. The example uses one encoder layer, one decoder layer, two heads, model width 8, feedforward width 16, and sinusoidal positions. The untrained model runs on CPU in float32 with seed 36 and dropout set to zero.

Under **Mask**, choose **Decoder self-attention**. In the `runs` row, `<bos>` and `runs` are open, while `fox` and `red` are blocked. Switch to **Decoder cross-attention** to see all four decoder positions block the source padding column. Under **Output matrix**, compare encoder memory (5 × 8), decoder hidden states (4 × 8), and decoder logits (4 × 6). The last logit row and the `red` vocabulary column intersect at about **0.643114**. The Studio checks token IDs and masks exactly and all 96 output values within an absolute tolerance of `1e-5`. [Saved tokens, masks, and CPU outputs](./tests/fixtures/transformer-reference.json)

Under **Mask**, select **Decoder self-attention**. In **Attention by head**, choose **Head** 0 and **Query token** `1 · runs`. PyTorch assigns about 0.454158 to `<bos>` and 0.545842 to `runs`. The two future tokens receive zero, and the row sums to 0.99999997. The **From Q and K** column independently computes the masked softmax from the selected head’s projections. Both row sums should be within `1e-6` of one. Open **Projected Q, K and V** to inspect the four coordinates for each token. In cross-attention, Q uses decoder positions and K and V use encoder memory.

Click **1 · runs** on the left of the beam diagram. On head 0, the widest beam ends at **1 · runs** (0.545842). Switch to head 1 and it moves to **0 · `<bos>`** (0.577157). The width scale stays the same, and the matrix highlights the largest weight in the selected query row. The masked future keys have zero weight and no beam.

Open **Math** and select **Head 0** with **1 · runs** in decoder self-attention. Use **Formula step** or the buttons under **Attention calculation** to follow the same row from dot products through scaling, masking, softmax and the weighted sum of V. At **Apply mask**, the score for the future key `red` changes from 0.315823 to −∞. At **Softmax** its weight is zero. **Combine values** shows each key’s contribution and the head output, approximately `[-0.5491, -0.6444, 0.8946, -0.2697]`. Switch **Mask** to **Decoder cross-attention** at the same step. Q now comes from the decoder after self-attention, while K and V come from encoder memory.

For decoder playback, choose **Mode / dataset → Replay decoder prefixes · red fox runs** and click **Run model**. The encoder reads the source once. Steps 0–3 append one supplied decoder token at a time. At step 3 select **Decoder self-attention**, head **1** and query **1 · runs**, then click **Step back**. At step 2 the decoder input is `<bos> runs fox`. The matrix is 3 × 3, and the selected row reads approximately `[0.577157, 0.422843, 0]`. The future key `fox` has no beam. **Decoder prefix history** lets you revisit each mask, matrix and set of logits from the same run.

### Replay training steps

For **Multilayer Perceptron (MLP)**, select **XOR · Record every 10 epochs** and click **Run model**. The network has two inputs, four hidden units with tanh activation, and one output logit. Each epoch applies one full-batch Adam update. The default run uses seed 28, a learning rate of 0.05, and 80 epochs. Loss falls from about 0.70411 to 0.01266, and correct predictions rise from 6/16 to 16/16. [XOR training preset](./tests/fixtures/mlp-xor.json)

Each playback step selects a saved checkpoint. In the default preset, step 1 shows epoch 10 and step 8 shows epoch 80. Choose **XOR · Record every epoch** for all 81 checkpoints, including initialization. The loss curve and the **Activation layer** view follow the selected epoch. Heatmap rows are training points in input order. **Cancel run** clears the current results. **Restart from step 0** creates a fresh network and optimizer with the same seed and pauses before the first update.

In **Layer space**, choose **Training point #7 (0.6, -0.6)** or click its marker. Set **Activation layer** to **Standardized input**, then **Hidden · affine**, **Tanh · activation**, and **Output · logit**. Watch the square grid become a parallelogram, bend through tanh, and collapse onto the logit axis. The dashed line marks the classification threshold at zero. The coordinate readout gives every component of the selected point, matching its row in the heatmap. For hidden and tanh, **Projection** shows the first two or three of the four units. Use **Rotation** to inspect the 3D view, or scrub **Training history** to keep the same point in view across epochs.

**Try the MLP lesson.** In the default XOR run, press **Pause** at epoch 10, or rewind to step 1. Select point **#7** and open **Lesson → Math**. **Hidden · affine** highlights `h = Wx + b`. The first hidden unit gives about −0.82117. Equal steps along each input grid line remain equal after the affine map. Select **Tanh · activation** in the lesson. The same unit now gives about −0.67571, with a local slope of 0.54342. Spacing changes along the line as units approach saturation, so the grid can bend. Open **Pseudocode** and change the layer on the plot to follow the corresponding line at the paused epoch.

In **Linear / Logistic Regression**, select **Pause** to hold the scene. Use **Step back**, **Step forward**, or the **Training history** slider to inspect a step's predictions and loss. **Play** resumes at a speed from 0.25× to 4×. **Restart from step 0** opens a new session with the current parameters and pauses at the first step.

To test the cache limit, choose **Linear Regression · 1,200 points**, set **Training steps** to 70, and click **Run model** when enabled. After step 70 you can revisit steps 7–70. The striped area and its tooltip mark steps 0–6 as locked. Python keeps the latest 64 heavy steps and returns the original data on rewind. The browser replays up to 500 lightweight steps locally. [Check both cache limits](#verify-the-playback-cache-limits)

### Run feedback and input limits

The status in **Controls** follows the active run. When a new result is pending, the previous plot stays dimmed and the status identifies the step still on screen.

| What you see | What you can do |
| --- | --- |
| **Dataset limit** | Choose another preset if the dataset exceeds its limit. The Studio checks before opening a session. At exactly 5,000 K-Means points, drawing stops and the existing points remain usable. You can still change K and the seed. |
| **Check input** | Enter a whole K-Means seed from 0 to 4,294,967,295. Leaving the field restores the last valid seed. Run and restart are disabled while the seed is invalid. |
| **Updating** or **Awaiting release** | Pause briefly on a live slider to apply the latest value. For SVM and XGBoost, release the slider or arrow key to submit the change. |
| **Final step only** | A parameter update can return just the last step. Select **Run model** to record the full history. |
| **Computing** or **Restarting** | Cancel a pending run, or use **Restart from step 0** on a model with playback. Restart clears the previous plot and timeline and ignores late replies. You can cancel while the new session opens. |
| **Paused · Step 0** | Use **Play** to resume or **Step forward** to advance once. |

## Development and testing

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

To check just the [three-engine demo](#three-engine-demo) in one browser tab, run `pnpm --filter studio-frontend test:demo`. This checks the service connection, the fitted line, cache recovery, both image activations and the masked attention row.

For a shorter check of [version 1.0.0](./RELEASE.md), run `pnpm --filter studio-frontend test:release` with Studio open. It checks the frontend and backend versions, the catalog, numerical results, session cleanup and the [XGBoost walkthrough](./RELEASE.md#release-walkthrough).

To check the Core catalog on its own, run `pnpm --filter studio-frontend test:catalog`. It opens all 19 presets across eight entries, checks input limits and metadata, and inspects **Intuition**, **Math**, and **Pseudocode** for each preset. It also exercises model sliders to verify when changes trigger a run.

With Studio running, use `pnpm --filter studio-frontend test:feedback` to check input limits, rapid slider changes, and restarting during computation. The restart check delays real WebSocket replies and delivers the old result after the new step 0.

The browser tests exercise both regression modes and SVM kernels, switch from an active RBF computation to regression, seek to the cache boundary, and check the scene and pseudocode after a restart from step 0.
With the Studio running, use `pnpm --filter studio-frontend test:lenet` to run the LeNet browser checks. The replay test compares the cached frame byte for byte with the seven’s original frame, checks all 25 cells of the displayed pool2 channel, and verifies that leaving the plugin releases its heatmap textures.
The CART tests check split conditions, leaf labels, and sample counts at every node. After a depth change, they compare region colors at all 12 points with the expected predictions in both views.

The frontend tests use Python-generated tensor packets to check that TypeScript decodes the values correctly. To scaffold an algorithm, run `pnpm new-plugin my-algorithm --engine=spatial-manifold`. The CLI creates metadata, an MDX lesson, a scene adapter, a sample dataset, and a Python runner. The registry discovers the plugin automatically.

### Clean install and restart on Windows

Tested on Windows 11 x64 (build 26300) with PowerShell 5.1, Node.js 24.14.1, pnpm 10.32.1, uv 0.13.12, and Python 3.12.10. The test used a fresh source directory with access to the machine's package caches. `node --run setup` created the JavaScript dependencies and `backend/.venv` from the two lockfiles. Both lockfile hashes stayed the same.

To repeat the check, start with ports 5173 and 8000 free. Launch Studio with the PowerShell command above and run `pnpm --filter studio-frontend test:accuracy` in a second terminal with Chromium installed. Press `Ctrl+C` in the launcher terminal, wait for it to exit, then repeat the launch, test, and shutdown.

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

For MLP, the check recomputes the loss from the 16 output logits and their labels. For LeNet-5, it sums 150 input–weight products and the bias, then compares the result with PyTorch’s float32 convolution. The Transformer logit comes from the saved CPU reference. [XOR fixture](./tests/fixtures/mlp-xor.json) · [Digit 7](./tests/fixtures/lenet-seven.pgm) · [Transformer reference](./tests/fixtures/transformer-reference.json)

### Core performance baseline

The [benchmark](./frontend/tests/benchmark.mjs) builds the production frontend and runs nine cases across the eight Core entries. Use the same case order, display settings, playback speed and GPU for comparisons.

**Repeat on Windows.** Run setup and install the Playwright Chromium shell as described above. Stop the development launcher to free ports 5173 and 8000. From the repository root, start a fresh Python process in one terminal.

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

#### Slider response

The runner clicks alternately at the two ends of each range and checks the value sent to Python. After two warm-ups, it measures 20 releases per control from `pointerup` to the first result using the same display estimate. For multi-step runs this may be step 0. Regression, CART and K-Means include the 80 ms debounce. SVM applies changes on release.

| Preset and range | P50 (ms) | P95 (ms) |
| --- | ---: | ---: |
| Linear regression · Learning rate 0.01 ↔ 0.5 | 125.9 | 128.6 |
| RBF SVM 2D · Gamma (γ) 0.1 ↔ 8 | 76.3 | 90.3 |
| RBF SVM 3D · Gamma (γ) 0.1 ↔ 8 | 77.4 | 79.0 |
| CART · Maximum depth 1 ↔ 2 | 127.8 | 130.8 |
| K-Means · Number of clusters (K) 1 ↔ 6 | 127.4 | 128.8 |

#### Process memory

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

#### PCA reruns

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

The [accepted catalog](./RELEASE.md#accepted-plugins) has **11 entries and 27 presets**. Linear and logistic regression share an entry. Ridge and Lasso also share one. The checks open **Intuition**, **Math** and **Pseudocode** for each preset, start the Python runner and wait for a result in the scene.

| Scope | Catalog entries | Presets | Numerical checks |
| --- | --- | ---: | --- |
| Engine 1 · Core | Linear / Logistic Regression, SVM, CART, K-Means, PCA | 12 | 7 checks on regression, classification, clustering and projection |
| Engines 2 and 3 · Core | MLP, LeNet-5, Vanilla Transformer | 7 | 3 checks on loss, convolution and logits |
| Engine 1 · Regularization | Ridge / Lasso | 4 | Both coefficients for each fit at α = 1 |
| Engine 1 · Density clustering | DBSCAN | 2 | Every cluster label, including noise, at ε = 1 and Min samples = 4 |
| Engine 1 · Boosting | XGBoost | 2 | Every prediction after six trees at η = 0.5 |

The browser compares [ten Core results](#numerical-checks-for-the-eight-core-entries) and eight additional result vectors. In the Windows run, DBSCAN labels matched exactly. The largest absolute errors were 3.67e-8 for the Ridge / Lasso coefficients and 1.59e-7 for the XGBoost predictions. Both were below the 2e-6 tolerance. The checks use the unrounded values received over WebSocket.

**Clean install.** See the [version 1.0.0 verification results](./RELEASE.md#verification) for the final test counts and build status. The earlier restart and resource checks below used the release candidate on the same Windows machine.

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

Each step sends centers `f32[K,2]` in tensor 1, zero-based cluster labels in input order `f32[N]` in tensor 2, and SSE `f32[1]` in tensor 3. The lesson also requests `params.trace = "assignments"` to receive tensor 4 from iteration 1 onward. It contains the previous iteration's assignments used to compute the current centers. The runner stops once labels stay the same after an iteration or it reaches `max_iter`. [START command for six points with a fixed seed](./tests/fixtures/k-means-2d.json)

### K-Means acceptance checks

Choose a preset in **Mode / dataset** and follow the table. Compare point colors and center rings in the plot with **Cluster centers and labels**.

| Case | Actions in the Studio | Expected final state |
| --- | --- | --- |
| Repeat a seed | Select **2D K-Means dataset**, keep K = 2 and seed 35, and run the model twice, waiting for each run to finish. | Both sessions produce the same centers, labels, and SSE at all three steps. Iteration 2 has centers (1, 0) and (11, 0) and SSE = 22. |
| One cluster | On the same dataset, reduce **Number of clusters (K)** to 1. | All six points belong to C0. Iteration 1 has center (6, 0), SSE = 172, and one Voronoi region covering the plotted plane. |
| A cluster loses all its points | Select **6 points · Empty cluster C2**, run the model, and scrub through the iterations. | C2 initially contains (4, 0) and (4, 4). At iteration 1, C2 moves to (4, 2) and both points are reassigned. At iteration 2 its center stays at (4, 2), its region contains no data points, and the model's total SSE is 26/3 ≈ 8.666667. |

### Check PCA on eight 3D points

Both presets share the mean `(4, −2, 3)` and the same principal axis directions. PC1 is parallel to `(2, 2, 1)`. Reversing an axis also reverses its projected coordinates. Select each preset in **Mode / dataset** and click **Run model**. [One dominant direction](./tests/fixtures/pca-3d.json) · [Spread in three directions](./tests/fixtures/pca-volume.json)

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

The `cart` Python runner uses scikit-learn's Gini criterion. Send the sample START command over the `mlviz.v2` WebSocket to run 12 points from three classes. Each point has the form `[x₁, x₂, label]`. Set `max_depth` to limit tree depth, or omit it to keep growing until no valid split remains. [Sample START command](./tests/fixtures/cart-2d.json)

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
