"""A fitted classification tree. Row indices are node IDs, starting at root 0."""

from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, TypeAdapter, ValidationError
from sklearn.tree import DecisionTreeClassifier

from ..protocol import DType, Tensor
from .base import BaseRunner


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_depth: int | None = Field(default=None, strict=True, ge=1, le=2**31 - 1)


# Node metadata uses float32. Every integer in this range round-trips exactly.
Label = Annotated[int, Field(strict=True, ge=-(2**24), le=2**24)]
points = TypeAdapter(Annotated[list[tuple[FiniteFloat, FiniteFloat, Label]], Field(min_length=1, max_length=5000)])


class Runner(BaseRunner):
    def steps(self, dataset, params):
        if self.cancel_event.is_set():
            return
        try:
            options = Parameters.model_validate(params)
            data = np.asarray(points.validate_python(dataset), dtype=np.float64)
        except ValidationError as exc:
            raise ValueError("CART requires 1–5,000 points (x₁, x₂, integer label) and a valid max_depth.") from exc
        features = data[:, :2]
        if np.abs(features).max() > np.finfo(np.float32).max.item():
            raise ValueError("CART coordinates exceed the float32 range.")

        model = DecisionTreeClassifier(criterion="gini", max_depth=options.max_depth, random_state=0)
        model.fit(features.astype(np.float32), data[:, 2].astype(np.int32))
        if self.cancel_event.is_set():
            return
        tree = model.tree_
        predicted_labels = model.classes_[tree.value[:, 0, :].argmax(axis=1)]
        nodes = np.column_stack((
            tree.feature, tree.children_left, tree.children_right, predicted_labels, tree.n_node_samples,
        )).astype("<f4")

        # v2 has no float64 dtype. Preserve the original cut so rounding a midpoint
        # between adjacent float32 inputs cannot send the larger input to the left.
        thresholds = tree.threshold.astype("<f8", copy=False)
        yield [
            Tensor(1, DType.F32, nodes.shape, nodes.tobytes()),
            Tensor(2, DType.U8, (tree.node_count, 8), thresholds.tobytes()),
        ]
