"""One fixed forward pass for checking the PyTorch device and activation hooks."""

import json
from collections import OrderedDict
from typing import Annotated

from pydantic import Field, FiniteFloat, TypeAdapter
import torch
from torch import nn

from ..protocol import DType, Tensor
from ..torch_runtime import capture_activations, select_device
from .base import BaseRunner


points_2d = TypeAdapter(Annotated[list[tuple[FiniteFloat, FiniteFloat]], Field(min_length=1, max_length=1024)])


class Runner(BaseRunner):
    def steps(self, dataset: list, params: dict):
        if self.cancel_event.is_set():
            return
        points = points_2d.validate_python(dataset)
        encoding = params.get("activation_encoding", "f32")
        if encoding not in ("f32", "u8"):
            raise ValueError("Activation encoding must be f32 or u8.")
        device = select_device(params.get("device", "auto"))
        with torch.inference_mode():
            inputs = torch.tensor(points, dtype=torch.float32, device=device)
            # Fixed weights give the same check on each device without touching the session RNG.
            model = nn.Sequential(OrderedDict([
                ("hidden", nn.Linear(2, 3, bias=False, device="meta")),
                ("relu", nn.ReLU()),
                ("output", nn.Linear(3, 1, bias=False, device="meta")),
            ])).to_empty(device=device).eval()
            model.hidden.weight.copy_(inputs.new_tensor([[1, 0], [0, 1], [1, 1]]))
            model.output.weight.copy_(inputs.new_tensor([[1, 2, -1]]))
            with capture_activations(model, quantize=encoding == "u8") as calls:
                output = model(inputs)

        if self.cancel_event.is_set():
            return
        actual = output.device
        metadata = json.dumps({
            "version": torch.__version__,
            "device": str(actual),
            "device_name": torch.cuda.get_device_name(actual) if actual.type == "cuda" else actual.type.upper(),
            "input_shape": list(inputs.shape),
            "layers": [{"name": layer.name, "module": layer.module, "call": layer.call,
                        "tensor_id": layer.activation.tensor_id} for layer in calls],
        }).encode("utf-8")
        yield [Tensor(0, DType.U8, (len(metadata),), metadata), *(layer.activation for layer in calls)]
