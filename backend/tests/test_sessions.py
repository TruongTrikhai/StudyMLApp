import asyncio
import json
import socket
import struct
import unittest
from threading import Event
from unittest.mock import patch

import uvicorn
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from app.main import app
from app.protocol import DType, SUBPROTOCOL, Tensor, pack_frame
from app.runners import svm
from app.session import sample_mean


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        self.addCleanup(listener.close)
        self.url = f"ws://127.0.0.1:{listener.getsockname()[1]}/ws"
        self.server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        self.server_task = asyncio.create_task(self.server.serve(sockets=[listener]))
        self.addAsyncCleanup(self.stop_server)
        async with asyncio.timeout(5):
            while not self.server.started:
                await asyncio.sleep(0.01)

    async def stop_server(self):
        self.server.should_exit = True
        await asyncio.wait_for(self.server_task, timeout=5)

    def client(self, origin="http://127.0.0.1:5173"):
        return connect(self.url, origin=origin, proxy=None, open_timeout=3)

    async def start(self, ws, session_id, values):
        await ws.send(json.dumps({
            "type": "START", "session_id": session_id, "algo_id": "sample-mean",
            "dataset": values, "params": {}, "seed": 0,
        }))
        await self.expect(ws, session_id, "computing")

    async def expect(self, ws, session_id, state):
        message = json.loads(await asyncio.wait_for(ws.recv(), timeout=3))
        self.assertEqual((message["type"], message["session_id"], message["state"]),
                         ("STATUS", session_id, state))
        self.assertGreaterEqual(message["compute_ms"], 0)
        self.assertEqual(message["cache_window"], None if "revision" in message else [0, 0])
        return message

    async def test_origin_allowlist(self):
        for origin in ["http://localhost:5173", "http://127.0.0.1:5173"]:
            async with self.client(origin):
                pass
        for origin in [None, "http://localhost:5174", "https://example.invalid", "null"]:
            with self.subTest(origin=origin), self.assertRaises(InvalidStatus) as denied:
                async with self.client(origin):
                    self.fail("Origin was accepted")
            self.assertEqual(denied.exception.response.status_code, 403)

    async def test_cancel_then_finish_another_session(self):
        async with self.client() as ws:
            await self.start(ws, 1, [2] * 20)
            await ws.send(json.dumps({"type": "CANCEL", "session_id": 1}))
            await self.expect(ws, 1, "cancelled")
            await self.start(ws, 2, [2, 8])
            await ws.send(json.dumps({"type": "CANCEL", "session_id": 1}))
            result = await self.expect(ws, 2, "done")
            self.assertEqual(result["message"], "Trung bình = 5")

    async def test_tensor_result_only_for_completed_session(self):
        async with connect(self.url, origin="http://localhost:5173",
                           subprotocols=[SUBPROTOCOL], proxy=None) as ws:
            self.assertEqual(ws.subprotocol, SUBPROTOCOL)
            await self.start(ws, 1, [3] * 20)
            await ws.send(json.dumps({"type": "CANCEL", "session_id": 1}))
            await self.expect(ws, 1, "cancelled")
            await self.start(ws, 2, [-1, 5])
            frame = await asyncio.wait_for(ws.recv(), timeout=3)
            self.assertEqual(frame, pack_frame(2, 0, [
                Tensor(1, DType.F32, (2,), struct.pack("<2f", -1, 5)),
                Tensor(2, DType.F32, (1,), struct.pack("<f", 2)),
            ]))
            await self.expect(ws, 2, "done")

    async def test_replacement_and_separate_connections(self):
        async with self.client() as first, self.client() as second:
            await self.start(first, 1, [2] * 20)
            await self.start(second, 1, [9])
            await first.send(json.dumps({
                "type": "START", "session_id": 2, "algo_id": "sample-mean", "dataset": [4],
            }))
            await self.expect(first, 1, "cancelled")
            await self.expect(first, 2, "computing")
            self.assertEqual((await self.expect(first, 2, "done"))["message"], "Trung bình = 4")
            self.assertEqual((await self.expect(second, 1, "done"))["message"], "Trung bình = 9")

    async def test_plugin_stream_cancel_and_restart(self):
        async with connect(self.url, origin="http://localhost:5173", subprotocols=[SUBPROTOCOL], proxy=None) as ws:
            for session_id in (1, 2):
                await ws.send(json.dumps({
                    "type": "START", "session_id": session_id, "algo_id": "linear-regression",
                    "dataset": [[-1, -1], [0, 1], [1, 3]],
                    "params": {"epochs": 120 if session_id == 1 else 2, "learning_rate": 0.5},
                }))
                await self.expect(ws, session_id, "computing")
                await self.expect(ws, session_id, "streaming")
                steps = []
                while True:
                    message = await asyncio.wait_for(ws.recv(), timeout=3)
                    if isinstance(message, str):
                        terminal = json.loads(message)
                        self.assertEqual(terminal["session_id"], session_id)
                        break
                    wire_id, step = struct.unpack_from("<II", message, 8)
                    self.assertEqual(wire_id, session_id)
                    self.assertEqual(step, len(steps))
                    steps.append(step)
                    if session_id == 1 and step == 0:
                        await ws.send(json.dumps({"type": "CANCEL", "session_id": 1}))
                    else:
                        await ws.send(json.dumps({"type": "ACK", "session_id": session_id, "last_step_id": step}))
                if session_id == 1:
                    self.assertEqual(terminal["state"], "cancelled")
                    self.assertLess(len(steps), 121)
                else:
                    self.assertEqual(steps, [0, 1, 2])
                    self.assertEqual(terminal["state"], "done")

    async def test_cancel_rbf_while_scoring_releases_worker_without_sending_frame(self):
        scoring, finished = Event(), Event()
        original_steps = svm.Runner.steps
        original_score = svm.SVC.decision_function

        def observed_steps(runner, dataset, params):
            def score_first_batch(model, samples):
                scores = original_score(model, samples)
                scoring.set()
                # Keep the real worker in its first scored batch until CANCEL arrives.
                if not runner.cancel_event.wait(5):
                    raise TimeoutError("SVM did not receive cancellation")
                return scores

            try:
                with patch.object(svm.SVC, "decision_function", score_first_batch):
                    yield from original_steps(runner, dataset, params)
            finally:
                finished.set()

        with patch.object(svm.Runner, "steps", observed_steps):
            async with connect(self.url, origin="http://localhost:5173", subprotocols=[SUBPROTOCOL], proxy=None) as ws:
                await ws.send(json.dumps({
                    "type": "START", "session_id": 1, "algo_id": "svm", "params": {"kernel": "rbf"},
                    "dataset": [[-1, 0, 0], [0, 1, 1], [1, 0, 0], [1, 1, 1]],
                }))
                await self.expect(ws, 1, "computing")
                self.assertTrue(await asyncio.to_thread(scoring.wait, 3))
                await ws.send(json.dumps({"type": "CANCEL", "session_id": 1}))
                await self.expect(ws, 1, "cancelled")
                self.assertTrue(finished.is_set())

    async def test_disconnect_releases_worker(self):
        started, finished = Event(), Event()

        def observed_worker(values, stop):
            started.set()
            try:
                return sample_mean(values, stop)
            finally:
                finished.set()

        with patch("app.session.sample_mean", observed_worker):
            async with self.client() as ws:
                await self.start(ws, 1, [3] * 20)
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
            self.assertTrue(await asyncio.to_thread(finished.wait, 2))

    async def test_live_updates_merge_and_only_latest_revision_finishes(self):
        async with connect(self.url, origin="http://localhost:5173", subprotocols=[SUBPROTOCOL], proxy=None) as ws:
            await ws.send(json.dumps({
                "type": "START", "session_id": 8, "algo_id": "linear-regression",
                "dataset": [[-1, -1, 0], [0, 1, 1], [1, 1, 1]],
                "params": {"mode": "logistic", "epochs": 120},
            }))
            await self.expect(ws, 8, "computing")
            await self.expect(ws, 8, "streaming")
            await ws.send(json.dumps({"type": "UPDATE_PARAMS", "session_id": 7, "params": {"epochs": 0}}))
            for params in [{"epochs": 9}, {"threshold": 0.3}, {"threshold": 0.8}]:
                await ws.send(json.dumps({"type": "UPDATE_PARAMS", "session_id": 8, "params": params}))

            async def final_frame(revision, expected_step, expected_threshold):
                current = None
                frames = []
                async with asyncio.timeout(5):
                    while True:
                        packet = await ws.recv()
                        if isinstance(packet, bytes):
                            if current == revision:
                                frames.append(packet)
                                await ws.send(json.dumps({"type": "ACK", "session_id": 8, "revision": revision,
                                                          "last_step_id": expected_step}))
                            continue
                        status = json.loads(packet)
                        if status["state"] == "computing":
                            current = status["revision"]
                        if status.get("revision") == revision and status["state"] == "done":
                            break
                self.assertEqual(len(frames), 1)
                frame = frames[0]
                self.assertEqual(struct.unpack_from("<II", frame, 8), (8, expected_step))
                # Three f32 probabilities followed by five f32 metrics.
                self.assertAlmostEqual(struct.unpack_from("<f", frame, 96)[0], expected_threshold)

            await final_frame(3, 9, 0.8)
            await ws.send(json.dumps({"type": "UPDATE_PARAMS", "session_id": 8, "params": {"epochs": 3}}))
            await final_frame(4, 3, 0.8)

    async def test_ack_pressure_and_heavy_snapshot_window(self):
        async with connect(self.url, origin="http://localhost:5173", subprotocols=[SUBPROTOCOL], proxy=None) as ws:
            async def send(kind, **fields):
                await ws.send(json.dumps({"type": kind, "session_id": 1, **fields}))

            await send("START", algo_id="linear-regression", dataset=[[i, 2 * i + 1] for i in range(1200)],
                       params={"epochs": 70})
            await self.expect(ws, 1, "computing")
            saved = None
            for step in range(71):
                status = json.loads(await asyncio.wait_for(ws.recv(), 3))
                self.assertEqual(status["cache_window"], [max(0, step - 63), step])
                frame = await asyncio.wait_for(ws.recv(), 3)
                self.assertEqual(struct.unpack_from("<II", frame, 8), (1, step))
                if step == 7:
                    saved = frame
                if step == 1:
                    await send("ACK", last_step_id=0)
                    await send("ACK", last_step_id=1, revision=5)
                    with self.assertRaises(TimeoutError):
                        await asyncio.wait_for(ws.recv(), 0.1)
                if step == 70:
                    await send("GET_SNAPSHOT", step_id=7)
                    self.assertEqual(await asyncio.wait_for(ws.recv(), 3), saved)
                    with self.assertRaises(TimeoutError):
                        await asyncio.wait_for(ws.recv(), 0.1)
                await send("ACK", last_step_id=step)
            self.assertEqual(json.loads(await ws.recv())["state"], "done")
            await send("GET_SNAPSHOT", step_id=7)
            self.assertEqual(await ws.recv(), saved)
            await send("GET_SNAPSHOT", step_id=6)
            miss = json.loads(await ws.recv())
            self.assertEqual((miss["type"], miss["step_id"], miss["cache_window"]), ("SNAPSHOT_MISS", 6, [7, 70]))
            await send("UPDATE_PARAMS", params={"epochs": 2})
            status = await self.expect(ws, 1, "computing")
            self.assertEqual(status["revision"], 1)
            await send("GET_SNAPSHOT", step_id=7, revision=1)
            while True:
                packet = await asyncio.wait_for(ws.recv(), 3)
                if isinstance(packet, str) and json.loads(packet)["type"] == "SNAPSHOT_MISS":
                    break
