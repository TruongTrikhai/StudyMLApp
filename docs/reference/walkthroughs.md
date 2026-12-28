# Model walkthroughs

Hands-on tours of every plugin, with the values you should see. Start Studio first, following the [README](../../README.md#quick-start).

## Three-engine demo

Return to **Algorithm Studio** and use one browser tab throughout. Choose each plugin in **Algorithm catalog** and its preset in **Mode / dataset**. All inputs are built in. Switching plugins clears the previous timeline.

### Engine 1 · Fit a line

1. Choose **Linear / Logistic Regression** and **Linear Regression · 7 points on y = 2x + 1**. Set **Speed** to **4×**, click **Run model** and wait for **Complete · Step 40**.
2. Check that **Slope w** is `2.00000` and **Intercept b** is `1.00000`. Open **Math** and select **w** in the lesson. The triangle on the line shows a rise of two for a run of one.

### Restart from step 0

1. Switch to **Linear Regression · 1,200 points**. Set **Speed** back to **4×**. Move **Learning rate** all the way left to **0.01** and **Training steps** all the way right to **120**. Let the automatic update finish, then click **Run model** to record the full run.
2. At step 120, the striped section of **Training history** marks steps 0–56 as locked. In this example the cache holds the latest 64 steps, so **Play** at the end can only replay steps 57–120. Click **Step back** to check that step 119 is available.
3. Click **Restart from step 0**. Studio starts a new computation with the same data and settings. At **Paused · Step 0**, the stripes disappear and **Slope w** returns to `0.00000`. Use **Step forward** to inspect step 1 or **Play** to continue.

If a slider update says **Final step only**, click **Run model** to generate the intermediate steps. [More playback checks](./testing.md#verify-the-playback-cache-limits)

### Engine 2 · Compare two images

1. Choose **LeNet-5** and **Digit sequence · 7 → 0**. Click **Run model** and wait for step 1.
2. Select **pool2** in the lesson and set **Channel** to **1** in **Feature maps**. Leave the center cell selected. At row 2, column 2, the lesson shows a **PyTorch value** near `0.10582` for digit 0.
3. Click **Step back** in **Image history**. The same cell reads about `0.82709` for digit 7. This compares activations from fixed, untrained weights.

### Engine 3 · See which tokens are masked

1. Choose **Vanilla Transformer** and **Replay decoder prefixes · red fox runs**. Click **Run model** and wait for step 3.
2. Set **Mask** to **Decoder self-attention**, **Head** to **1** and **Query token** to **1 · runs**. Open **Math** and set **Formula step** to **4. Softmax**.
3. Click **Step back** in **Decoder prefix history**. At **Step 2 / 3**, the **Result row** is `[0.5772, 0.4228, 0.0000]` for `<bos>`, `runs` and `fox`. The causal mask gives `fox` zero weight because it comes after the query.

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

Select **Ridge / Lasso** in the catalog. Choose **Ridge · L2 penalty** or **Lasso · L1 penalty** and click **Run model**. This first pair uses all four combinations of −1 and 1 for the two features, with `y = 2x₁ + 0.25x₂`. A second pair uses correlated features. [View both datasets](../../tests/fixtures/ridge-lasso.json).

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

The Python tests compare the exact cluster labels, core and border assignments, and noise indices with scikit-learn for all 160 slider combinations across the [two datasets](../../tests/fixtures/dbscan.json). They also check duplicates, shared borders, cancellation, and 5,000 coincident points. Run the Chromium check with Studio open.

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

The runner accepts 2–5,000 rows of `[x, y]`, 1–12 rounds and learning rates from 0.1 to 1. Releasing a slider during an existing session previews the last round. Choose **Run model** again to record all rounds. [View both datasets](../../tests/fixtures/xgboost.json)

The [Python checks](../../backend/tests/test_xgboost.py) score every possible split on both example datasets and compute leaf changes from previous residuals. They also fit a separate 12-tree model and compare predictions at every round for all ten learning rates. The absolute tolerance is `0.000002`. Run these commands from the project root with Studio running for the Chromium check.

```shell
uv run --directory backend --locked python -m unittest discover -s tests -p test_xgboost.py
pnpm --filter studio-frontend test:xgboost
```

### Run a local image through LeNet-5

Select **LeNet-5 → Run model** to start with the seven, or choose the zero under **Mode / dataset**. Both images are 28 × 28 grayscale digits on a black background. The runner adds a two-pixel black border on all sides and converts each byte `p` to float32 with `p / 127.5 − 1`. The resulting shape is `[1, 1, 32, 32]` in batch, channel, height, width order. [Digit 7](../../tests/fixtures/lenet-seven.pgm) · [Digit 0](../../tests/fixtures/lenet-zero.pgm)

Read **Expected** and **Observed** from top to bottom. Two valid 5 × 5 convolutions and two 2 × 2 max pools change the side length from **32 → 28 → 14 → 10 → 5**. ReLU preserves each layer’s shape. The 16 final maps flatten to 400 values, then dense layers produce 120, 84, and 10 outputs. Open **Output logits** to inspect the ten raw scores. The Studio uses the PyTorch tutorial variant and untrained weights initialized with seed 31 for reproducible shape inspection. [PyTorch architecture reference](https://docs.pytorch.org/tutorials/beginner/blitz/neural_networks_tutorial.html#define-the-network)

In **Feature maps**, choose **conv2** and **Channel 3**. PyTorch forward hooks capture the two convolution, ReLU, and pooling blocks in one pass. All six spatial tensors travel in a single frame, so changing the layer or channel reuses the same result. The color scale covers every channel in the selected layer.

To compare the two images, select **pool2** in **Lesson** or **Layer shapes** and choose **Channel 1** in **Feature maps**. The lesson shows how 2 × 2 max pooling turns each 10 × 10 input map into a 5 × 5 output map. At row 2, column 2 the seven gives about **0.82709**. Switch **Mode / dataset** to **Digit 0**, click **Run model**, and select the same layer and channel. The zero gives about **0.10582** with the same weights. The lesson, outlined cell, and logits now describe the zero.

To rewind between the two images, choose **Digit sequence · 7 → 0** and click **Run model**. After the run finishes, select **pool2 → Channel 1**. In **Image history**, **Step back** restores the seven at step 0 from the Python session cache. **Step forward** returns to the zero at step 1. The selected layer, channel, and cell stay in place while the input image, feature map, lesson value, and logits follow the step. Switching algorithms closes the session and clears its history.

The **8-bit decoding check** compares the decoded bytes with PyTorch’s layer minimum, maximum, and value at the outlined cell. The center cell is selected initially. For the digit 7 preset, conv2 has a minimum of about −1.050166 and a maximum of 0.903412. At channel 3, row 5, column 5 (zero-based), byte 185 decodes to about 0.367136. The PyTorch value is about 0.369064. The absolute error of 0.001928 falls within the half-step bound of 0.003831. In general, a byte `q` decodes to `min + (q / 255) × (max − min)`, with maximum rounding error `(max − min) / 510`.

To inspect a convolution, choose **conv1** or **conv2** and an output **Channel**. Click a cell on the map or move **Output row** and **Output column**. Under **Sliding kernel**, the yellow outline shows the region of the padded digit that can affect that cell. For conv1, the 5 × 5 input patch and its 25 weights give one dot product. For conv2, choose an **Input channel** to inspect one of six 5 × 5 patches from pool1. The calculation uses all six channels and adds the output bias once.

On the digit 7 preset, conv2 channel 3 at row 5, column 5 covers rows and columns 10–23 of the padded digit. The 150 products sum to about 0.35437110. Adding the bias of 0.01469309 gives 0.36906419, matching **PyTorch before ReLU** to seven decimal places. This calculation uses the original float32 inputs and weights.

### Run the Vanilla Transformer reference

Select **Vanilla Transformer → Run model**. The encoder receives `red fox runs <eos> <pad>`. The decoder receives the known prefix `<bos> runs fox red` and scores the next token at each of its four positions. The example uses one encoder layer, one decoder layer, two heads, model width 8, feedforward width 16, and sinusoidal positions. The untrained model runs on CPU in float32 with seed 36 and dropout set to zero.

Under **Mask**, choose **Decoder self-attention**. In the `runs` row, `<bos>` and `runs` are open, while `fox` and `red` are blocked. Switch to **Decoder cross-attention** to see all four decoder positions block the source padding column. Under **Output matrix**, compare encoder memory (5 × 8), decoder hidden states (4 × 8), and decoder logits (4 × 6). The last logit row and the `red` vocabulary column intersect at about **0.643114**. The Studio checks token IDs and masks exactly and all 96 output values within an absolute tolerance of `1e-5`. [Saved tokens, masks, and CPU outputs](../../tests/fixtures/transformer-reference.json)

Under **Mask**, select **Decoder self-attention**. In **Attention by head**, choose **Head** 0 and **Query token** `1 · runs`. PyTorch assigns about 0.454158 to `<bos>` and 0.545842 to `runs`. The two future tokens receive zero, and the row sums to 0.99999997. The **From Q and K** column independently computes the masked softmax from the selected head’s projections. Both row sums should be within `1e-6` of one. Open **Projected Q, K and V** to inspect the four coordinates for each token. In cross-attention, Q uses decoder positions and K and V use encoder memory.

Click **1 · runs** on the left of the beam diagram. On head 0, the widest beam ends at **1 · runs** (0.545842). Switch to head 1 and it moves to **0 · `<bos>`** (0.577157). The width scale stays the same, and the matrix highlights the largest weight in the selected query row. The masked future keys have zero weight and no beam.

Open **Math** and select **Head 0** with **1 · runs** in decoder self-attention. Use **Formula step** or the buttons under **Attention calculation** to follow the same row from dot products through scaling, masking, softmax and the weighted sum of V. At **Apply mask**, the score for the future key `red` changes from 0.315823 to −∞. At **Softmax** its weight is zero. **Combine values** shows each key’s contribution and the head output, approximately `[-0.5491, -0.6444, 0.8946, -0.2697]`. Switch **Mask** to **Decoder cross-attention** at the same step. Q now comes from the decoder after self-attention, while K and V come from encoder memory.

For decoder playback, choose **Mode / dataset → Replay decoder prefixes · red fox runs** and click **Run model**. The encoder reads the source once. Steps 0–3 append one supplied decoder token at a time. At step 3 select **Decoder self-attention**, head **1** and query **1 · runs**, then click **Step back**. At step 2 the decoder input is `<bos> runs fox`. The matrix is 3 × 3, and the selected row reads approximately `[0.577157, 0.422843, 0]`. The future key `fox` has no beam. **Decoder prefix history** lets you revisit each mask, matrix and set of logits from the same run.

### Replay training steps

For **Multilayer Perceptron (MLP)**, select **XOR · Record every 10 epochs** and click **Run model**. The network has two inputs, four hidden units with tanh activation, and one output logit. Each epoch applies one full-batch Adam update. The default run uses seed 28, a learning rate of 0.05, and 80 epochs. Loss falls from about 0.70411 to 0.01266, and correct predictions rise from 6/16 to 16/16. [XOR training preset](../../tests/fixtures/mlp-xor.json)

Each playback step selects a saved checkpoint. In the default preset, step 1 shows epoch 10 and step 8 shows epoch 80. Choose **XOR · Record every epoch** for all 81 checkpoints, including initialization. The loss curve and the **Activation layer** view follow the selected epoch. Heatmap rows are training points in input order. **Cancel run** clears the current results. **Restart from step 0** creates a fresh network and optimizer with the same seed and pauses before the first update.

In **Layer space**, choose **Training point #7 (0.6, -0.6)** or click its marker. Set **Activation layer** to **Standardized input**, then **Hidden · affine**, **Tanh · activation**, and **Output · logit**. Watch the square grid become a parallelogram, bend through tanh, and collapse onto the logit axis. The dashed line marks the classification threshold at zero. The coordinate readout gives every component of the selected point, matching its row in the heatmap. For hidden and tanh, **Projection** shows the first two or three of the four units. Use **Rotation** to inspect the 3D view, or scrub **Training history** to keep the same point in view across epochs.

**Try the MLP lesson.** In the default XOR run, press **Pause** at epoch 10, or rewind to step 1. Select point **#7** and open **Lesson → Math**. **Hidden · affine** highlights `h = Wx + b`. The first hidden unit gives about −0.82117. Equal steps along each input grid line remain equal after the affine map. Select **Tanh · activation** in the lesson. The same unit now gives about −0.67571, with a local slope of 0.54342. Spacing changes along the line as units approach saturation, so the grid can bend. Open **Pseudocode** and change the layer on the plot to follow the corresponding line at the paused epoch.

In **Linear / Logistic Regression**, select **Pause** to hold the scene. Use **Step back**, **Step forward**, or the **Training history** slider to inspect a step's predictions and loss. **Play** resumes at a speed from 0.25× to 4×. **Restart from step 0** opens a new session with the current parameters and pauses at the first step.

To test the cache limit, choose **Linear Regression · 1,200 points**, set **Training steps** to 70, and click **Run model** when enabled. After step 70 you can revisit steps 7–70. The striped area and its tooltip mark steps 0–6 as locked. Python keeps the latest 64 heavy steps and returns the original data on rewind. The browser replays up to 500 lightweight steps locally. [Check both cache limits](./testing.md#verify-the-playback-cache-limits)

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
