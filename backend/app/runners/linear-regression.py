from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, TypeAdapter, ValidationError

from ..protocol import DType, Tensor
from .base import BaseRunner


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    learning_rate: float = Field(default=0.18, ge=0.01, le=0.5)
    epochs: int = Field(default=40, strict=True, ge=1, le=120)
    mode: Literal["linear", "logistic"] = "linear"
    threshold: float = Field(default=0.5, ge=0.05, le=0.95)


points = TypeAdapter(Annotated[list[tuple[FiniteFloat, FiniteFloat]], Field(min_length=2, max_length=5000)])
class_points = TypeAdapter(Annotated[list[tuple[FiniteFloat, FiniteFloat, Literal[0, 1]]],
                                     Field(min_length=2, max_length=5000)])


class Runner(BaseRunner):
    def steps(self, dataset, params):
        try:
            options = Parameters.model_validate(params)
            logistic = options.mode == "logistic"
            schema = class_points if logistic else points
            data = np.asarray(schema.validate_python(dataset), dtype=np.float64)
        except ValidationError as exc:
            raise ValueError("Check the dataset shape, class labels, and model parameters.") from exc
        limit = np.finfo(np.float32).max.item()
        if np.abs(data).max() > limit:
            raise ValueError("Coordinates exceed the float32 range.")
        x, y = data[:, :-1], data[:, -1]
        if logistic and np.unique(y).size != 2:
            raise ValueError("Classification requires both class 0 and class 1.")
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale == 0] = 1.0
        z = (x - center) / scale
        weights = np.zeros(x.shape[1])
        bias = 0.0
        for step in range(options.epochs + 1):
            if self.cancel_event.is_set():
                return
            scores = z @ weights + bias
            if logistic:
                predicted = np.exp(-np.logaddexp(0, -scores))
                loss = np.logaddexp(0, np.where(y == 1, -scores, scores)).mean()
            else:
                predicted = scores
                loss = np.mean((predicted - y) ** 2)
            residual = predicted - y
            slopes = weights / scale
            metrics = [*slopes, bias - slopes @ center, loss]
            if logistic:
                metrics.append(options.threshold)
            if np.max(np.abs(metrics)) > limit or np.max(np.abs(predicted)) > limit:
                raise ValueError("The result exceeds the float32 range.")
            yield [
                Tensor(1, DType.F32, predicted.shape, predicted.astype("<f4").tobytes()),
                Tensor(2, DType.F32, (len(metrics),), np.asarray(metrics, dtype="<f4").tobytes()),
            ]
            if step < options.epochs:
                rate = options.learning_rate if logistic else 2 * options.learning_rate
                weights -= rate * (z.T @ residual) / y.size
                bias -= rate * residual.mean()
