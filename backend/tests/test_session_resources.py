import asyncio
import gc
import json
import os
import struct
import subprocess
import sys
import unittest
import weakref
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch

from app.session import GetSnapshot, SessionManager, Start
from app.torch_runtime import select_device


FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures"


def working_set_bytes():
    if sys.platform == "win32":
        return int(subprocess.check_output([
            "powershell.exe", "-NoProfile", "-Command", f"(Get-Process -Id {os.getpid()}).WorkingSet64"
        ]))
    return 1024 * int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]))


def digit(name):
    text = (FIXTURES / f"lenet-{name}.pgm").read_text()
    tokens = " ".join(line.partition("#")[0] for line in text.splitlines()).split()
    return [int(value) for value in tokens[4:]]


class RecordingSocket:
    def __init__(self):
        self.first_frame = asyncio.Event()
        self.frames = []
        self.states = []

    async def send_bytes(self, frame):
        self.frames.append(struct.unpack_from("<II", frame, 8))
        self.first_frame.set()

    async def send_json(self, packet):
        self.states.append(packet)


class SessionResourceTests(unittest.IsolatedAsyncioTestCase):
    async def test_switches_drop_workers_hooks_models_and_cached_frames(self):
        # Cold PyTorch startup and full garbage collection can span multiple event-loop ticks.
        asyncio.get_running_loop().slow_callback_duration = 2
        reference = json.loads((FIXTURES / "transformer-reference.json").read_text())
        cases = [
            ("svm", [[-1, 0, 0], [1, 0, 1]], {"kernel": "rbf"}, 0),
            ("lenet-5", [digit("seven"), digit("zero")], {"input_mode": "pair"}, 31),
            ("vanilla-transformer", [reference["source_ids"], reference["decoder_ids"]],
             {"decoder_mode": "prefixes"}, reference["seed"]),
        ]
        models = weakref.WeakSet()

        def observe(builder):
            def build(*args):
                model = builder(*args)
                models.add(model)
                return model
            return build

        device = select_device()
        gpu_baseline = None
        with ExitStack() as patches:
            for name in ("lenet-5", "vanilla-transformer"):
                module = import_module("app.runners." + name)
                patches.enter_context(patch.object(module, "build_model", observe(module.build_model)))
            for cycle in range(12):
                cache_bytes = 0
                for offset, (name, data, params, seed) in enumerate(cases):
                    with self.subTest(cycle=cycle, plugin=name):
                        socket = RecordingSocket()
                        session = SessionManager(socket, use_tensors=True)
                        sid = 3 * cycle + offset + 1
                        try:
                            await session.start(Start(type="START", session_id=sid, algo_id=name,
                                                      dataset=data, params=params, seed=seed))
                            await asyncio.wait_for(socket.first_frame.wait(), timeout=60)
                            self.assertEqual(socket.frames, [(sid, 0)])
                            self.assertEqual(session.waiting_step, 0)
                            self.assertFalse(session.task.done())
                            if name != "svm":
                                self.assertEqual(len(models), 1)
                                self.assertFalse(any(layer._forward_hooks or layer._forward_pre_hooks
                                                     for model in models for layer in model.modules()))
                            if name != "vanilla-transformer":
                                self.assertEqual(session.cache_window, [0, 0])
                            cache_bytes += sum(map(len, session.heavy_frames.values()))
                            if cycle % 2 == 0:
                                await session.cancel(explicit=True)
                                self.assertEqual(socket.states[-1]["state"], "cancelled")
                                self.assertIsNone(socket.states[-1]["cache_window"])
                        finally:
                            await session.close()
                        self.assertIsNone(session.task)
                        self.assertIsNone(session.waiting_step)
                        self.assertIsNone(session.plugin)
                        self.assertFalse(session.heavy_frames)
                        message_count = len(socket.states)
                        await session.snapshot(GetSnapshot(type="GET_SNAPSHOT", session_id=sid, step_id=0))
                        self.assertEqual(len(socket.states), message_count)
                        self.assertEqual(socket.frames, [(sid, 0)])
                        await asyncio.to_thread(gc.collect)
                        self.assertFalse(models, "a closed worker still owns its model")
                memory = "GPU allocation counters unavailable on CPU"
                if device.type == "cuda":
                    torch.cuda.synchronize()
                    allocated, reserved = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
                    if cycle == 0:
                        gpu_baseline = allocated
                    self.assertEqual(allocated, gpu_baseline)
                    memory = f"CUDA allocated {allocated} B, reserved {reserved / 2**20:.2f} MiB"
                elif device.type == "mps":
                    torch.mps.synchronize()
                    memory = f"MPS allocated {torch.mps.current_allocated_memory()} B"
                rss = await asyncio.to_thread(working_set_bytes)
                print(f"Resource cycle {cycle} | cache before closing {cache_bytes} B, after 0 B | "
                      f"working set {rss / 2**20:.2f} MiB | {memory}", flush=True)
