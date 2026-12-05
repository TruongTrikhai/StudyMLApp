from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, TypeAdapter, ValidationError
from sklearn.svm import SVC

from ..protocol import DType, Tensor
from .base import BaseRunner


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    kernel: Literal["linear", "rbf"] = "rbf"
    C: float = Field(default=2, gt=0, le=20)
    gamma: float = Field(default=1, gt=0, le=8)


points = TypeAdapter(list[tuple[FiniteFloat, FiniteFloat, Literal[0, 1]]])
GRID_SIZE = 81


def f32(tensor_id, values):
    values = np.asarray(values, dtype="<f4")
    if not np.isfinite(values).all():
        raise ValueError("The SVM result exceeds the float32 range.")
    return Tensor(tensor_id, DType.F32, values.shape, values.tobytes())


class Runner(BaseRunner):
    def steps(self, dataset, params):
        try:
            options = Parameters.model_validate(params)
            limit = 3000 if options.kernel == "rbf" else 5000
            if not 2 <= len(dataset) <= limit:
                raise ValueError(f"The {options.kernel} SVM requires 2 to {limit} points.")
            data = np.asarray(points.validate_python(dataset), dtype=np.float64)
        except ValidationError as exc:
            raise ValueError("Check the SVM parameters and points (x₁, x₂, class 0 or 1).") from exc
        x, labels = data[:, :2], data[:, 2]
        if np.unique(labels).size != 2:
            raise ValueError("SVM requires both class 0 and class 1.")
        if np.abs(x).max() > np.finfo(np.float32).max.item():
            raise ValueError("Coordinates exceed the float32 range.")
        if self.cancel_event.is_set():
            return
        model = SVC(kernel=options.kernel, C=options.C, gamma=options.gamma)
        model.fit(x, labels)

        low, high = x.min(axis=0), x.max(axis=0)
        pad = np.maximum((high - low) * 0.2, 0.5)
        bounds = f32(2, [low[0] - pad[0], high[0] + pad[0], low[1] - pad[1], high[1] + pad[1]])
        xmin, xmax, ymin, ymax = np.frombuffer(bounds.payload, dtype="<f4").astype(np.float64)
        if xmin >= xmax or ymin >= ymax:
            raise ValueError("The coordinate range is too small to plot using float32.")
        xx, yy = np.meshgrid(np.linspace(xmin, xmax, GRID_SIZE), np.linspace(ymin, ymax, GRID_SIZE))
        samples = np.vstack([np.column_stack([xx.ravel(), yy.ravel()]), x])
        scores = np.empty(len(samples))
        for start in range(0, len(samples), 512):
            if self.cancel_event.is_set():
                return
            batch = samples[start:start + 512]
            scores[start:start + len(batch)] = model.decision_function(batch)
        support = np.zeros(len(x), dtype=np.uint8)
        support[model.support_] = 1
        yield [
            f32(1, scores[:xx.size].reshape(xx.shape)), bounds,
            Tensor(3, DType.U8, support.shape, support.tobytes()),
            f32(4, scores[xx.size:]), f32(5, [options.C, options.gamma if options.kernel == "rbf" else 0]),
        ]
