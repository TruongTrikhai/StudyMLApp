"""Euclidean DBSCAN. Scan seeds in input order and expand through core points only."""

from collections import deque
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from ..protocol import DType, Tensor
from .base import BaseRunner

MAX_F32 = float(np.finfo(np.float32).max)
Coordinate = Annotated[float, Field(strict=True, ge=-MAX_F32, le=MAX_F32)]
rows = TypeAdapter(Annotated[list[tuple[Coordinate, Coordinate]], Field(min_length=1, max_length=5000)])

UNVISITED, NOISE = -2, -1
PENDING, CORE, BORDER, OUTLIER = range(4)
MARK_NOISE, START, EXPAND, FINISH = range(4)


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    eps: float = Field(default=1, ge=float(np.finfo(np.float32).smallest_subnormal), le=MAX_F32)
    min_samples: int = Field(default=4, ge=1, le=5000)
    trace: Literal["expansion"] | None = None


class Runner(BaseRunner):
    def steps(self, dataset: list, params: dict):
        if self.cancel_event.is_set():
            return
        try:
            options = Parameters.model_validate(params)
            points = np.asarray(rows.validate_python(dataset), dtype=np.float64)
        except ValidationError as exc:
            raise ValueError("Use 1–5,000 finite 2D points, positive eps and an integer min_samples from 1 to 5,000.") from exc

        def nearby(i):
            # Keep only one distance row, including the point itself and the closed boundary.
            return np.hypot(points[:, 0] - points[i, 0], points[:, 1] - points[i, 1]) <= options.eps

        n = len(points)
        counts = np.empty(n, dtype="<f4")
        for i in range(n):
            if self.cancel_event.is_set():
                return
            counts[i] = np.count_nonzero(nearby(i))
        is_core = counts >= options.min_samples
        labels = np.full(n, UNVISITED, dtype="<f4")
        roles = np.full(n, PENDING, dtype=np.uint8)
        changes = np.zeros(n, dtype=np.uint8)
        count_tensor = Tensor(3, DType.F32, counts.shape, counts.tobytes())

        def frame(action, focus, mask):
            state = np.array([options.eps, options.min_samples, action, focus], dtype="<f4")
            neighbors = np.flatnonzero(mask).astype("<f4")
            return [
                Tensor(1, DType.F32, labels.shape, labels.tobytes()),
                Tensor(2, DType.U8, roles.shape, roles.tobytes()),
                count_tensor,
                Tensor(4, DType.F32, state.shape, state.tobytes()),
                Tensor(5, DType.F32, neighbors.shape, neighbors.tobytes()),
                Tensor(6, DType.U8, changes.shape, changes.tobytes()),
            ]

        cluster = 0
        for seed in range(n):
            if self.cancel_event.is_set():
                return
            if labels[seed] != UNVISITED:
                continue
            if not is_core[seed]:
                labels[seed], roles[seed] = NOISE, OUTLIER
                if options.trace:
                    changes.fill(0)
                    changes[seed] = 1
                    yield frame(MARK_NOISE, seed, nearby(seed))
                continue

            queue = deque([seed])
            while queue:
                if self.cancel_event.is_set():
                    return
                point = queue.popleft()
                mask = nearby(point)
                # A previous noise label can become a border point. An assigned border
                # shared by two components stays with the first cluster that reached it.
                fresh = mask & (labels < 0)
                if options.trace:
                    changes.fill(0)
                    changes[fresh] = 1
                    changes[fresh & (labels == NOISE)] = 2
                labels[fresh] = cluster
                roles[fresh] = np.where(is_core[fresh], CORE, BORDER)
                # Label at discovery so a core point enters the queue at most once.
                fresh[point] = False
                queue.extend(np.flatnonzero(fresh & is_core))
                if options.trace:
                    yield frame(START if point == seed else EXPAND, point, mask)
            cluster += 1

        if not self.cancel_event.is_set():
            changes.fill(0)
            focus = int(np.argmax(is_core))
            yield frame(FINISH, focus, nearby(focus))
