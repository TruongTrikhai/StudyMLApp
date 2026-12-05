"""Lloyd's algorithm. Frame 0 assigns points to the seeded initial centers."""

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field, FiniteFloat, TypeAdapter

from ..protocol import DType, Tensor
from .base import BaseRunner


class Parameters(BaseModel):
    k: int = Field(2, strict=True, ge=1)
    max_iter: int = Field(100, strict=True, ge=1, le=0xFFFFFFFF)
    trace: Literal["assignments"] | None = None


points_2d = TypeAdapter(Annotated[list[tuple[FiniteFloat, FiniteFloat]], Field(min_length=1, max_length=5000)])
MAX_F32 = float(np.finfo(np.float32).max)


class Runner(BaseRunner):
    def steps(self, dataset: list, params: dict):
        config = Parameters.model_validate(params)
        points = np.asarray(points_2d.validate_python(dataset), dtype=np.float64)
        if config.k > len(points):
            raise ValueError("K cannot exceed the number of points.")
        if np.max(np.abs(points)) > MAX_F32:
            raise ValueError("Coordinates exceed the float32 range.")
        initial = np.random.default_rng(self.seed).choice(len(points), size=config.k, replace=False)
        centers = points[initial]
        previous_labels = None

        for step in range(config.max_iter + 1):
            labels = np.empty(len(points), dtype=np.intp)
            sse = 0.0
            # Bound the distance matrix even when K approaches the number of points.
            for start in range(0, len(points), 128):
                if self.cancel_event.is_set():
                    return
                block = points[start:start + 128]
                squared = (block[:, 0, None] - centers[:, 0]) ** 2 + (block[:, 1, None] - centers[:, 1]) ** 2
                nearest = squared.argmin(axis=1)  # Ties go to the lowest cluster index.
                labels[start:start + len(block)] = nearest
                sse += squared[np.arange(len(block)), nearest].sum()
            if sse > MAX_F32:
                raise ValueError("The sum of squared distances exceeds the float32 range.")
            tensors = [
                Tensor(1, DType.F32, centers.shape, centers.astype('<f4').tobytes()),
                Tensor(2, DType.F32, labels.shape, labels.astype('<f4').tobytes()),
                Tensor(3, DType.F32, (1,), np.asarray([sse], dtype='<f4').tobytes()),
            ]
            if config.trace and previous_labels is not None:
                tensors.append(Tensor(4, DType.F32, previous_labels.shape, previous_labels.astype('<f4').tobytes()))
            yield tensors
            if self.cancel_event.is_set() or step == config.max_iter or np.array_equal(labels, previous_labels):
                return
            previous_labels = labels
            counts = np.bincount(labels, minlength=config.k)
            sums = np.zeros_like(centers)
            np.add.at(sums, labels, points)
            # Empty clusters keep their previous center and cluster ID.
            np.divide(sums, counts[:, None], out=centers, where=counts[:, None] > 0)
