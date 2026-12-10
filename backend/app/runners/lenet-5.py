"""Local forward passes of the ReLU/max-pooling LeNet from the PyTorch tutorial."""

import json
from collections import OrderedDict
from dataclasses import replace
from typing import Annotated, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from torch import nn
from torch.nn import functional as F

from ..protocol import DType, Tensor
from ..torch_runtime import capture_activations, initialize_affine_layers, quantize_activation, select_device, snapshot
from .base import BaseRunner


class Parameters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    input_mode: Literal["single", "pair"] = "single"


Pixel = Annotated[int, Field(strict=True, ge=0, le=255)]
Row = Annotated[list[Pixel], Field(min_length=28, max_length=28)]
FlatImage = Annotated[list[Pixel], Field(min_length=28 * 28, max_length=28 * 28)]
image_pair = TypeAdapter(Annotated[list[FlatImage], Field(min_length=2, max_length=2)])
image_rows = TypeAdapter(Annotated[list[Row], Field(min_length=28, max_length=28)])


def prepare_input(dataset: list, device: torch.device) -> torch.Tensor:
    pixels = torch.tensor(image_rows.validate_python(dataset), dtype=torch.float32, device=device)
    return F.pad(pixels[None, None], (2, 2, 2, 2)).div(127.5).sub(1)


def build_model(seed: int, device: torch.device) -> nn.Sequential:
    model = nn.Sequential(OrderedDict([
        ("conv1", nn.Conv2d(1, 6, 5, device="meta")), ("relu1", nn.ReLU()),
        ("pool1", nn.MaxPool2d(2)), ("conv2", nn.Conv2d(6, 16, 5, device="meta")),
        ("relu2", nn.ReLU()), ("pool2", nn.MaxPool2d(2)), ("flatten", nn.Flatten()),
        ("fc1", nn.Linear(400, 120, device="meta")), ("relu3", nn.ReLU()),
        ("fc2", nn.Linear(120, 84, device="meta")), ("relu4", nn.ReLU()),
        ("output", nn.Linear(84, 10, device="meta")),
    ])).to_empty(device=device)
    initialize_affine_layers(model, seed)
    return model.eval()


def forward_snapshot(model: nn.Sequential, inputs: torch.Tensor) -> list[Tensor]:
    with torch.inference_mode(), capture_activations(model) as calls:
        output = model(inputs)
    logits = calls[-1].activation
    layers = [{"name": "input", "shape": list(inputs.shape)}]
    maps = []
    for call in calls:
        activation = call.activation
        layer = {"name": call.name, "shape": activation.shape}
        if len(activation.shape) == 4:
            values = np.frombuffer(activation.payload, "<f4").reshape(activation.shape)
            height, width = values.shape[-2:]
            layer["center_values"] = values[0, :, height // 2, width // 2].tolist()
            layer["tensor_id"] = activation.tensor_id
            maps.append(quantize_activation(activation.tensor_id, values))
        layers.append(layer)
    # Keep the exact operands and pre-ReLU results alongside the 8-bit display maps.
    captured = {call.name: call.activation for call in calls}
    next_id = logits.tensor_id + 1
    exact = []
    convolutions = {}
    for name, source in (("conv1", inputs), ("conv2", captured["pool1"])):
        conv = model.get_submodule(name)
        ids = {}
        for role, value in (("input", source), ("weights", conv.weight), ("bias", conv.bias),
                            ("preactivation", captured[name])):
            tensor_id = next_id + len(exact)
            ids[role] = tensor_id
            exact.append(replace(value, tensor_id=tensor_id) if isinstance(value, Tensor) else snapshot(tensor_id, value))
        convolutions[name] = ids
    report = json.dumps({"device": str(output.device), "layers": layers, "logits_id": logits.tensor_id,
                         "convolutions": convolutions}).encode()
    return [Tensor(0, DType.U8, (len(report),), report), *maps, *exact, logits]


class Runner(BaseRunner):
    def steps(self, dataset: list, params: dict):
        if self.cancel_event.is_set():
            return
        options = Parameters.model_validate(params)
        device = select_device(options.device)
        if options.input_mode == "pair":
            images = [[flat[i:i + 28] for i in range(0, len(flat), 28)] for flat in image_pair.validate_python(dataset)]
        else:
            images = [dataset]
        model = build_model(self.seed, device)
        for rows in images:
            if self.cancel_event.is_set():
                return
            tensors = forward_snapshot(model, prepare_input(rows, device))
            if self.cancel_event.is_set():
                return
            yield tensors
