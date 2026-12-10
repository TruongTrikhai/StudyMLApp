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


def initialize_affine_layers(model: nn.Module, seed: int) -> None:
    """Initialize dense and convolutional layers without advancing another session's RNG."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, (nn.Linear, nn.Conv2d)):
                bound = layer.weight[0].numel() ** -0.5
                for param in layer.parameters(recurse=False):
                    initial = torch.empty(param.shape, dtype=param.dtype, device="cpu")
                    param.copy_(initial.uniform_(-bound, bound, generator=generator))


@dataclass(frozen=True)
class LayerCall:
    name: str
    module: str
    call: int
    activation: Tensor


def snapshot(tensor_id: int, value: torch.Tensor) -> Tensor:
    array = value.detach().to(device="cpu", dtype=torch.float32).numpy().astype("<f4", copy=False)
    return Tensor(tensor_id, DType.F32, array.shape, array.tobytes())


def quantize_activation(tensor_id: int, values: np.ndarray) -> Tensor:
    """Encode a finite float32 activation with one 8-bit scale for the entire tensor."""
    low, high = float(values.min()), float(values.max())
    # Widen before subtracting so even opposite float32 extremes have a finite span.
    codes = (np.rint((values.astype(np.float64) - low) * (255 / (high - low))).astype(np.uint8)
             if high > low else np.zeros(values.shape, dtype=np.uint8))
    return Tensor(tensor_id, DType.U8, tuple(values.shape), codes.tobytes(), (low, high))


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
            tensor = quantize_activation(tensor_id, values)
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
