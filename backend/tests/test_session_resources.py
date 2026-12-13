import asyncio
import gc
import json
import math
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

from app.session import Ack, GetSnapshot, SessionManager, Start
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
    async def test_release_extension_runners_release_heavy_frames_on_cancel_and_disconnect(self):
        # Repeat the real examples to cross the heavy-frame threshold, including single-result fits.
        square = json.loads((FIXTURES / "ridge-lasso.json").read_text())["square"] * 300
        groups = json.loads((FIXTURES / "dbscan.json").read_text())["groups"] * 100
        steps = json.loads((FIXTURES / "xgboost.json").read_text())["steps"] * 150
        cases = [
            ("ridge-lasso", square, {"mode": "ridge"}, 0),
            ("ridge-lasso", square, {"mode": "lasso"}, 0),
            ("dbscan", groups, {"trace": "expansion"}, 1),
            ("xgboost", steps, {"rounds": 6}, 1),
        ]
        for explicit in (True, False):
            for sid, (name, data, params, last) in enumerate(cases, 1):
                with self.subTest(plugin=name, params=params, explicit=explicit):
                    socket = RecordingSocket()
                    session = SessionManager(socket, use_tensors=True)
                    try:
                        await session.start(Start(type="START", session_id=sid, algo_id=name,
                                                  dataset=data, params=params))
                        for step in range(last + 1):
                            await asyncio.wait_for(socket.first_frame.wait(), timeout=30)
                            self.assertEqual(socket.frames[-1], (sid, step))
                            self.assertEqual(session.waiting_step, step)
                            if step < last:
                                socket.first_frame.clear()
                                session.ack(Ack(type="ACK", session_id=sid, last_step_id=step))
                        self.assertEqual(session.cache_window, [0, last])
                        task = session.task
                        self.assertFalse(task.done())
                        if explicit:
                            await session.cancel(explicit=True)
                            self.assertEqual(socket.states[-1]["state"], "cancelled")
                            self.assertFalse(session.heavy_frames)
                    finally:
                        await session.close()
                    self.assertTrue(task.done())
                    self.assertIsNone(session.plugin)
                    self.assertIsNone(session.waiting_step)
                    self.assertIsNone(session.task)
                    self.assertFalse(session.heavy_frames)
                    await session.snapshot(GetSnapshot(type="GET_SNAPSHOT", session_id=sid, step_id=last))
                    self.assertEqual(len(socket.frames), last + 1)

    async def test_full_cache_releases_every_packet_on_switch(self):
        asyncio.get_running_loop().slow_callback_duration = 2
        dataset = []
        for i in range(1200):
            x = -3 + 6 * i / 1199
            dataset.append([x, 2 * x + 1 + 0.4 * math.sin(i)])

        # Drive the real runner one ACK at a time without keeping a second copy of the frames.
        socket = RecordingSocket()
        session = SessionManager(socket, use_tensors=True)
        self.addAsyncCleanup(session.close)
        for sid in range(1, 13):
            socket.frames.clear()
            socket.states.clear()
            socket.first_frame.clear()
            await session.start(Start(type="START", session_id=sid, algo_id="linear-regression",
                                      dataset=dataset, params={"epochs": 120, "learning_rate": 0.01}))
            async with asyncio.timeout(30):
                for step in range(121):
                    await socket.first_frame.wait()
                    socket.first_frame.clear()
                    self.assertEqual(socket.frames[-1], (sid, step))
                    self.assertEqual(list(session.heavy_frames), list(range(max(0, step - 63), step + 1)))
                    self.assertEqual(socket.states[-1]["cache_window"], session.cache_window)
                    session.ack(Ack(type="ACK", session_id=sid, last_step_id=step))
                await session.task
            self.assertEqual(socket.states[-1]["state"], "done")
            self.assertEqual(session.cache_window, [57, 120])
            cache_bytes = sum(map(len, session.heavy_frames.values()))
            self.assertEqual(cache_bytes, 64 * len(session.heavy_frames[120]))
            for step in (57, 120, 56):
                await session.snapshot(GetSnapshot(type="GET_SNAPSHOT", session_id=sid, step_id=step))
            self.assertEqual(socket.frames[121:], [(sid, 57), (sid, 120)])
            self.assertEqual(socket.states[-1]["type"], "SNAPSHOT_MISS")
            self.assertEqual(socket.states[-1]["step_id"], 56)
            self.assertEqual(socket.states[-1]["cache_window"], [57, 120])
            await session.cancel(explicit=True)
            self.assertFalse(session.heavy_frames)
            self.assertIsNone(session.cache_window)
            self.assertIsNone(session.task)
            self.assertIsNone(session.plugin)
            if sid in (1, 4, 8, 12):
                rss = await asyncio.to_thread(working_set_bytes)
                print(f"Cache cycle {sid} | full {cache_bytes} B, after cancel 0 B | "
                      f"working set {rss / 2**20:.2f} MiB", flush=True)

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
