"""PCA of 3D points, with one row per principal axis and one score row per point."""

from typing import Annotated

import numpy as np
from pydantic import Field, FiniteFloat, TypeAdapter

from ..protocol import DType, Tensor
from .base import BaseRunner


points_3d = TypeAdapter(Annotated[list[tuple[FiniteFloat, FiniteFloat, FiniteFloat]],
                                  Field(min_length=2, max_length=5000)])
MAX_F32 = float(np.finfo(np.float32).max)


class Runner(BaseRunner):
    def steps(self, dataset: list, params: dict):
        if self.cancel_event.is_set():
            return
        points = np.asarray(points_3d.validate_python(dataset), dtype=np.float64)
        if np.abs(points).max() > MAX_F32:
            raise ValueError("Coordinates exceed the float32 range.")

        # Shift near the cloud before averaging, including for constant coordinates.
        origin = (points.min(axis=0) + points.max(axis=0)) / 2
        shifted = points - origin
        offset = shifted.mean(axis=0)
        mean = origin + offset
        centered = shifted - offset
        # Two samples still need three axes. For larger clouds use the thin SVD.
        _, singular, axes = np.linalg.svd(centered, full_matrices=len(points) < 3)
        pivots = np.abs(axes).argmax(axis=1)
        axes *= np.sign(axes[np.arange(3), pivots])[:, None]
        scores = centered @ axes.T
        scales = np.zeros(3)
        scales[:len(singular)] = singular
        variance = scales ** 2 / (len(points) - 1)
        if variance.max() > MAX_F32:
            raise ValueError("The variance exceeds the float32 range.")
        # Ratios are scale-free even when the absolute variances underflow.
        ratios = np.zeros(3)
        if scales[0] > 0:
            weights = (scales / scales[0]) ** 2
            ratios = weights / weights.sum()
        if not self.cancel_event.is_set():
            yield [Tensor(i, DType.F32, values.shape, values.astype('<f4').tobytes())
                   for i, values in enumerate((mean, axes, variance, ratios, scores), start=1)]
