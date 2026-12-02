import json
from pathlib import Path
import struct
import sys
import unittest

from app.protocol import DType, Tensor, pack_frame

FIXTURES = json.loads((Path(__file__).resolve().parents[2] / "tests/fixtures/protocol-v2.json").read_text())
SAMPLES = {sample["id"]: sample for sample in FIXTURES["tensors"]}
FORMATS = {"u8": "B", "u16": "H", "f32": "f"}


def make_frame(case):
    tensors = []
    for tensor_id in case["ids"]:
        sample = SAMPLES[tensor_id]
        values = sample["values"]
        dtype = sample["dtype"]
        payload = struct.pack(f"<{len(values)}{FORMATS[dtype]}", *values)
        tensors.append(Tensor(tensor_id, DType[dtype.upper()], tuple(sample["shape"]),
                              payload, tuple(sample["minmax"]) if "minmax" in sample else None))
    return pack_frame(case["session"], case["step"], tensors)


class ProtocolTests(unittest.TestCase):
    def test_reference_wire_layout(self):
        for case in FIXTURES["frames"]:
            with self.subTest(ids=case["ids"]):
                data = make_frame(case)
                if "hex" in case:
                    self.assertEqual(data, bytes.fromhex(case["hex"]))
                self.assertEqual(struct.unpack_from("<HBBHHII", data),
                                 (0x4D56, 2, 0, len(case["ids"]), 0, case["session"], case["step"]))
                block = 16
                for tensor_id, offset in zip(case["ids"], case["offsets"], strict=True):
                    sample = SAMPLES[tensor_id]
                    dtype = sample["dtype"]
                    rank = len(sample["shape"])
                    values = sample["values"]
                    fmt = f"<{len(values)}{FORMATS[dtype]}"
                    size = struct.calcsize(fmt)
                    self.assertEqual(struct.unpack_from("<IBBBBII", data, block),
                                     (tensor_id, DType[dtype.upper()], rank, int("minmax" in sample),
                                      0, offset - block, size))
                    self.assertEqual(struct.unpack_from(f"<{rank}I", data, block + 16), tuple(sample["shape"]))
                    metadata_end = block + 16 + rank * 4
                    if "minmax" in sample:
                        self.assertEqual(struct.unpack_from("<ff", data, metadata_end), tuple(sample["minmax"]))
                        metadata_end += 8
                    self.assertEqual(data[metadata_end:offset], bytes(offset - metadata_end))
                    self.assertEqual(offset % 8, 0)
                    self.assertEqual(struct.unpack_from(fmt, data, offset), tuple(values))
                    end = offset + size
                    block = end + (-size % 8)
                    self.assertEqual(data[end:block], bytes(block - end))
                self.assertEqual(len(data), block)

    def test_empty_dimension(self):
        data = pack_frame(1, 0, [Tensor(1, DType.F32, (2, 0), b"")])
        self.assertEqual(len(data), 40)

    def test_reject_inconsistent_descriptors(self):
        for shape, dtype, payload in [
            ((), DType.U8, b""), ((1,) * 5, DType.U8, b"x"), ((-1,), DType.U8, b""),
            ((1,), DType.U16, b"x"), ((1,), 3, b"x"),
        ]:
            with self.subTest(shape=shape, dtype=dtype), self.assertRaises(ValueError):
                pack_frame(1, 2, [Tensor(1, dtype, shape, payload)])
        with self.assertRaises(ValueError):
            pack_frame(1, 0, [])


if __name__ == "__main__":
    if sys.argv[1:] == ["--emit-frames"]:
        # The TypeScript tests consume fresh bytes from the production Python packer.
        print(json.dumps([make_frame(case).hex() for case in FIXTURES["frames"]]))
    else:
        unittest.main()
