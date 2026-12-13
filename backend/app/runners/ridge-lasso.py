"""Two-feature regression using the Ridge and Lasso alpha conventions of scikit-learn."""

from math import copysign
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from ..protocol import DType, Tensor
from .base import BaseRunner


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    mode: Literal["ridge", "lasso"] = "ridge"
    alpha: float = Field(default=1.0, ge=0, le=4)


Number = Annotated[float, Field(strict=True, allow_inf_nan=False)]
rows = TypeAdapter(Annotated[list[tuple[Number, Number, Number]], Field(min_length=2, max_length=5000)])
MAX_F32 = float(np.finfo(np.float32).max)


class Runner(BaseRunner):
    def _lasso(self, x, y, alpha):
        # Cyclic coordinate descent on centered data. The two columns never change.
        gram = x.T @ x / len(y)
        correlations = x.T @ y / len(y)
        w = np.zeros(2)
        for _ in range(10_000):
            if self.cancel_event.is_set():
                return None
            change = 0.0
            for j in range(2):
                if gram[j, j] == 0:
                    continue
                other = 1 - j
                residual_dot = correlations[j] - gram[j, other] * w[other]
                shrunk = max(0.0, abs(residual_dot) - alpha)
                value = copysign(shrunk, residual_dot) / gram[j, j] if shrunk else 0.0
                change = max(change, abs(w[j] - value))
                w[j] = value
            if change <= 1e-12 * max(abs(w[0]), abs(w[1])):
                return w
        raise ValueError("Lasso did not converge. Increase the penalty or check for nearly identical features.")

    def steps(self, dataset, params):
        if self.cancel_event.is_set():
            return
        try:
            options = Parameters.model_validate(params)
            data = np.asarray(rows.validate_python(dataset), dtype=np.float64)
        except ValidationError as exc:
            raise ValueError("Use 2–5,000 rows of [x1, x2, y], mode ridge or lasso, and alpha from 0 to 4.") from exc
        if np.abs(data).max() > MAX_F32:
            raise ValueError("Input values exceed the float32 range.")

        # Subtract a nearby origin first so even constant decimal columns center to exact zero.
        shifted = data - data[0]
        offset = shifted.mean(axis=0)
        means = data[0] + offset
        centered = shifted - offset
        x, y = centered[:, :2], centered[:, 2]
        baseline = np.linalg.lstsq(x, y, rcond=None)[0]
        if options.alpha == 0:
            weights = baseline
        elif options.mode == "ridge":
            # Augment the least-squares system with sqrt(alpha) * I for the L2 penalty.
            augmented = np.vstack((x, np.sqrt(options.alpha) * np.eye(2)))
            weights = np.linalg.lstsq(augmented, np.append(y, [0, 0]), rcond=None)[0]
        else:
            weights = self._lasso(x, y, options.alpha)
        if weights is None or self.cancel_event.is_set():
            return

        intercept = means[2] - means[:2] @ weights
        predictions = data[:, :2] @ weights + intercept
        mse = np.mean((predictions - data[:, 2]) ** 2)
        metrics = np.array([intercept, mse, options.alpha])
        outputs = (weights, baseline, metrics, predictions)
        if any(not np.isfinite(a).all() or np.abs(a).max() > MAX_F32 for a in outputs):
            raise ValueError("The fit exceeds the float32 range.")
        yield [Tensor(i, DType.F32, a.shape, a.astype("<f4").tobytes())
               for i, a in enumerate(outputs, start=1)]
