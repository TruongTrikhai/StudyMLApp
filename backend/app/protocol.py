"""Version 2 multi-tensor frames. Headers and raw tensor payloads are little-endian."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from math import isfinite, prod
from struct import Struct, pack

SUBPROTOCOL = "mlviz.v2"


class DType(IntEnum):
    U8 = 0
    U16 = 1  # Raw IEEE 754 binary16 bits
    F32 = 2


@dataclass(frozen=True, slots=True)
class Tensor:
    tensor_id: int
    dtype: DType
    shape: tuple[int, ...]
    payload: bytes
    minmax: tuple[float, float] | None = None


_ENVELOPE = Struct("<HBBHHII")
_TENSOR_HEADER = Struct("<IBBBBII")
_ITEM_BYTES = {DType.U8: 1, DType.U16: 2, DType.F32: 4}


def _is_u32(value: int) -> bool:
    return isinstance(value, int) and 0 <= value <= 0xFFFFFFFF


def pack_frame(session_id: int, step_id: int, tensors: Sequence[Tensor]) -> bytes:
    if not (_is_u32(session_id) and _is_u32(step_id)):
        raise ValueError("Session and step IDs must fit uint32")
    if not 1 <= len(tensors) <= 0xFFFF:
        raise ValueError("A frame must contain 1 to 65535 tensors")
    frame = bytearray(_ENVELOPE.pack(0x4D56, 2, 0, len(tensors), 0, session_id, step_id))

    for tensor in tensors:
        rank = len(tensor.shape)
        if not _is_u32(tensor.tensor_id) or tensor.dtype not in _ITEM_BYTES:
            raise ValueError("Invalid tensor ID or dtype")
        if not 1 <= rank <= 4 or not all(_is_u32(size) for size in tensor.shape):
            raise ValueError("Expected 1 to 4 uint32 dimensions")
        size = len(tensor.payload)
        if size > 0xFFFFFFFF or size != prod(tensor.shape) * _ITEM_BYTES[tensor.dtype]:
            raise ValueError("Payload length does not match tensor shape and dtype")

        metadata = pack(f"<{rank}I", *tensor.shape)
        if tensor.minmax is not None:
            low, high = tensor.minmax
            if not (isfinite(low) and isfinite(high) and low <= high):
                raise ValueError("Invalid tensor range")
            metadata += pack("<ff", low, high)
        header_size = _TENSOR_HEADER.size + len(metadata)
        header_padding = -header_size % 8
        frame.extend(_TENSOR_HEADER.pack(
            tensor.tensor_id, tensor.dtype, rank, int(tensor.minmax is not None), 0,
            header_size + header_padding, size,
        ))
        frame.extend(metadata)
        frame.extend(bytes(header_padding))
        frame.extend(tensor.payload)
        frame.extend(bytes(-size % 8))
    return bytes(frame)
