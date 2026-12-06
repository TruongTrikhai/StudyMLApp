"""Full-batch binary classification with a 2 → 4 → 1 multilayer perceptron."""

from collections import OrderedDict
from typing import Annotated, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, TypeAdapter
from torch import nn

from ..protocol import DType, Tensor
from ..torch_runtime import capture_activations, select_device
from .base import BaseRunner


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    epochs: int = Field(default=80, strict=True, ge=1, le=200)
    record_every: int = Field(default=10, strict=True, ge=1, le=200)
    learning_rate: float = Field(default=0.05, gt=0, le=0.5)
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"


points = TypeAdapter(Annotated[list[tuple[FiniteFloat, FiniteFloat, Literal[0, 1]]],
                               Field(min_length=2, max_length=1024)])


def build_model(seed: int, device: torch.device) -> nn.Sequential:
    model = nn.Sequential(OrderedDict([
        ("hidden", nn.Linear(2, 4, device="meta")),
        ("tanh", nn.Tanh()),
        ("output", nn.Linear(4, 1, device="meta")),
    ])).to_empty(device=device)
    # Concurrent sessions must not advance one another's initialization sequence.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for layer in (model.hidden, model.output):
            bound = layer.in_features ** -0.5
            for param in layer.parameters():
                initial = torch.empty(param.shape, dtype=param.dtype, device="cpu")
                param.copy_(initial.uniform_(-bound, bound, generator=generator))
    return model


def snapshot(tensor_id: int, value: torch.Tensor) -> Tensor:
    array = value.detach().to(device="cpu").numpy().astype("<f4", copy=False)
    return Tensor(tensor_id, DType.F32, array.shape, array.tobytes())


class Runner(BaseRunner):
    def steps(self, dataset: list, params: dict):
        if self.cancel_event.is_set():
            return
        options = Parameters.model_validate(params)
        data = np.asarray(points.validate_python(dataset), dtype=np.float64)
        coordinates, labels = data[:, :2], data[:, 2:]
        if labels.min() == labels.max():
            raise ValueError("MLP training requires both class 0 and class 1.")
        if np.abs(coordinates).max() > np.finfo(np.float32).max:
            raise ValueError("Coordinates exceed the float32 range.")
        scale = coordinates.std(axis=0)
        scale[scale == 0] = 1
        device = select_device(options.device)
        x = torch.tensor((coordinates - coordinates.mean(axis=0)) / scale, dtype=torch.float32, device=device)
        input_snapshot = snapshot(4, x)
        y = torch.tensor(labels, dtype=torch.float32, device=device)
        model = build_model(self.seed, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=options.learning_rate)
        criterion = nn.BCEWithLogitsLoss()
        history = []
        for epoch in range(options.epochs + 1):
            if self.cancel_event.is_set():
                return
            if epoch:
                optimizer.zero_grad(set_to_none=True)
                criterion(model(x), y).backward()
                optimizer.step()
            if epoch % options.record_every and epoch != options.epochs:
                continue
            # Snapshot the updated weights. Hooks and grad modes must end before yielding
            # because the next iterator advance may run on another worker thread.
            with torch.no_grad(), capture_activations(model) as calls:
                logits = model(x)
                loss = criterion(logits, y).item()
                # Last column is the bias of each unit. Sending these small matrices
                # lets the client map an entire grid with the weights of this epoch.
                affine = [snapshot(i, torch.cat((layer.weight, layer.bias[:, None]), dim=1))
                          for i, layer in enumerate((model.hidden, model.output), start=5)]
            history.append((epoch, loss))
            trace = np.asarray(history, dtype="<f4")
            if self.cancel_event.is_set():
                return
            yield [Tensor(0, DType.F32, trace.shape, trace.tobytes()), *(call.activation for call in calls),
                   input_snapshot, *affine]
