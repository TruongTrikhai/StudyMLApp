from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from torch import nn

from .protocol import DType, Tensor


def select_device(requested: str = "auto") -> torch.device:
    if requested in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if requested in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested in ("auto", "cpu"):
        return torch.device("cpu")
    raise ValueError(f"PyTorch device unavailable: {requested}")


@dataclass(frozen=True)
class LayerCall:
    name: str
    module: str
    call: int
    activation: Tensor


@contextmanager
def capture_activations(model: nn.Module, *, quantize: bool = False):
    """Record leaf-module outputs in execution order for this forward pass."""
    calls: list[LayerCall] = []
    counts: Counter[str] = Counter()

    def record(name: str, module: nn.Module, inputs, output):
        if not isinstance(output, torch.Tensor):
            raise ValueError(f"Layer {name} must return a tensor.")
        values = output.detach().to(device="cpu", dtype=torch.float32).numpy().astype("<f4", copy=False)
        if not np.isfinite(values).all():
            raise ValueError(f"The output of layer {name} exceeds the float32 range.")
        # Freeze the values before the next layer can modify its input in place.
        tensor_id = len(calls) + 1
        if quantize:
            low, high = float(values.min()), float(values.max())
            # Widen before subtracting so even opposite float32 extremes have a finite span.
            codes = (np.rint((values.astype(np.float64) - low) * (255 / (high - low))).astype(np.uint8)
                     if high > low else np.zeros(values.shape, dtype=np.uint8))
            tensor = Tensor(tensor_id, DType.U8, tuple(values.shape), codes.tobytes(), (low, high))
        else:
            tensor = Tensor(tensor_id, DType.F32, tuple(values.shape), values.tobytes())
        counts[name] += 1
        calls.append(LayerCall(name, type(module).__name__, counts[name], tensor))

    with ExitStack() as hooks:
        for name, module in model.named_modules():
            if not any(module.children()):
                hook = module.register_forward_hook(partial(record, name or type(module).__name__))
                hooks.callback(hook.remove)
        yield calls
