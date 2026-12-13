"""Stream the mean and each successive one-split regression tree."""

import json
from typing import Annotated

import numpy as np
import xgboost as xgb
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from ..protocol import DType, Tensor
from .base import BaseRunner

MAX_F32 = float(np.finfo(np.float32).max)
Number = Annotated[float, Field(strict=True, ge=-MAX_F32, le=MAX_F32)]
rows = TypeAdapter(Annotated[list[tuple[Number, Number]], Field(min_length=2, max_length=5000)])


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    rounds: int = Field(default=6, ge=1, le=12)
    learning_rate: float = Field(default=0.5, ge=0.1, le=1)


def last_tree(model):
    # The JSON dump includes shrinkage. Do not multiply the leaf values by eta again.
    root = json.loads(model.get_dump(dump_format="json")[-1])
    if "leaf" in root:
        return [root["leaf"]]
    leaves = {node["nodeid"]: node["leaf"] for node in root["children"]}
    return [root["split_condition"], leaves[root["yes"]], leaves[root["no"]]]


def snapshot(y, previous, prediction, tree, options):
    residual = y.astype(np.float64) - prediction
    rmse = np.sqrt(np.mean(residual ** 2))
    stats = [options.rounds, options.learning_rate, rmse]
    tensors = []
    for key, vector in enumerate((prediction, previous, residual, stats, tree), 1):
        values = np.asarray(vector)
        if not np.isfinite(values).all() or np.any(np.abs(values) > MAX_F32):
            raise ValueError("The XGBoost result exceeds the float32 range.")
        tensors.append(Tensor(key, DType.F32, values.shape, values.astype("<f4", copy=False).tobytes()))
    return tensors


class Runner(BaseRunner):
    def steps(self, dataset, params):
        if self.cancel_event.is_set():
            return
        try:
            options = Parameters.model_validate(params)
            data = np.asarray(rows.validate_python(dataset), dtype=np.float32)
        except ValidationError as exc:
            raise ValueError("Use 2–5,000 finite [x, y] rows, 1–12 rounds and a learning rate from 0.1 to 1.") from exc

        y = data[:, 1]
        baseline = float(np.float32(y.mean(dtype=np.float64)))
        prediction = np.full_like(y, baseline)
        yield snapshot(y, prediction, prediction, [], options)
        if self.cancel_event.is_set():
            return

        train = xgb.DMatrix(data[:, :1], label=y, nthread=1)
        model = xgb.Booster({
            "objective": "reg:squarederror", "base_score": baseline,
            "max_depth": 1, "eta": options.learning_rate, "lambda": 1,
            "tree_method": "hist", "device": "cpu", "seed": self.seed, "nthread": 1,
        }, cache=[train])
        for t in range(options.rounds):
            if self.cancel_event.is_set():
                return
            model.update(train, t)
            if self.cancel_event.is_set():
                return
            previous, prediction = prediction, model.predict(train)
            yield snapshot(y, previous, prediction, last_tree(model), options)
