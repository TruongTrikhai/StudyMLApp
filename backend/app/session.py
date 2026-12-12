import asyncio
import logging
from collections import OrderedDict
from statistics import mean
from struct import pack
from threading import Event
from time import monotonic
from typing import Annotated, Literal

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, FiniteFloat, TypeAdapter, model_validator
from starlette.concurrency import run_in_threadpool

from .protocol import DType, Tensor, pack_frame
from .runners import load_runner

SessionId = Annotated[int, Field(strict=True, ge=1, le=0xFFFFFFFF)]
StepId = Annotated[int, Field(strict=True, ge=0, le=0xFFFFFFFF)]
LIGHT_FRAME_BYTES = 4096
HEAVY_CACHE_STEPS = 64
sample_dataset = TypeAdapter(Annotated[list[FiniteFloat], Field(min_length=1, max_length=32)])


class Start(BaseModel):
    type: Literal["START"]
    session_id: SessionId
    algo_id: Annotated[str, Field(pattern=r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")]
    dataset: list
    params: dict = Field(default_factory=dict)
    seed: Annotated[int, Field(strict=True, ge=0, le=0xFFFFFFFF)] = 0

    @model_validator(mode="after")
    def validate_sample(self):
        if self.algo_id == "sample-mean":
            self.dataset = sample_dataset.validate_python(self.dataset)
        return self


class Cancel(BaseModel):
    type: Literal["CANCEL"]
    session_id: SessionId


class UpdateParams(BaseModel):
    type: Literal["UPDATE_PARAMS"]
    session_id: SessionId
    params: dict


class PlaybackCommand(BaseModel):
    session_id: SessionId
    revision: StepId = 0


class Ack(PlaybackCommand):
    type: Literal["ACK"]
    last_step_id: StepId


class GetSnapshot(PlaybackCommand):
    type: Literal["GET_SNAPSHOT"]
    step_id: StepId


control_message = TypeAdapter(Annotated[Start | Cancel | UpdateParams | Ack | GetSnapshot, Field(discriminator="type")])


def sample_mean(values: list[float], stop: Event) -> float | None:
    # Pace the demo so a user can cancel it between samples.
    for _ in values:
        if stop.wait(0.6):
            return None
    return mean(values)


class SessionManager:
    """One active worker per WebSocket. Only the event loop writes to the socket."""

    def __init__(self, socket: WebSocket, *, use_tensors: bool = False) -> None:
        self.socket = socket
        self.use_tensors = use_tensors
        self.session_id = 0
        self.stop = Event()
        self.task: asyncio.Task[None] | None = None
        self.closed = False
        self.plugin: Start | None = None
        self.revision = 0
        self.plugin_step = 0
        self.plugin_ms = 0
        self.heavy_frames: OrderedDict[int, bytes] = OrderedDict()
        self.credit = asyncio.Event()
        self.waiting_step: int | None = None

    @property
    def cache_window(self) -> list[int] | None:
        if not self.heavy_frames:
            return None
        return [next(iter(self.heavy_frames)), next(reversed(self.heavy_frames))]

    def clear_playback(self) -> None:
        self.heavy_frames.clear()
        self.waiting_step = None
        self.credit.set()

    def matches(self, command: PlaybackCommand) -> bool:
        return self.plugin is not None and (command.session_id, command.revision) == (self.session_id, self.revision)

    def ack(self, command: Ack) -> None:
        if self.matches(command) and command.last_step_id == self.waiting_step:
            self.waiting_step = None
            self.credit.set()

    async def snapshot(self, command: GetSnapshot) -> None:
        if not self.matches(command):
            return
        frame = self.heavy_frames.get(command.step_id)
        if frame is not None:
            await self.socket.send_bytes(frame)
        else:
            await self.socket.send_json({
                "type": "SNAPSHOT_MISS", "session_id": self.session_id, "revision": self.revision,
                "step_id": command.step_id, "cache_window": self.cache_window,
            })

    async def start(self, command: Start) -> None:
        if command.session_id <= self.session_id:
            return
        await self.cancel()
        self.session_id = command.session_id
        self.stop = Event()
        self.revision = 0
        self.plugin_step = self.plugin_ms = 0
        if command.algo_id == "sample-mean":
            await self.status("computing", 0)
            self.task = asyncio.create_task(self.run(command.dataset))
        else:
            self.plugin = command
            self.task = asyncio.create_task(self.run_revisions())

    def update(self, command: UpdateParams) -> None:
        if self.plugin is None or command.session_id != self.session_id:
            return
        self.plugin = self.plugin.model_copy(update={"params": self.plugin.params | command.params})
        self.revision += 1
        self.stop.set()
        self.clear_playback()
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self.run_revisions())

    async def run_revisions(self) -> None:
        # Only retain the most recent parameters while the previous worker exits.
        while self.plugin is not None:
            command, revision = self.plugin, self.revision
            self.stop = Event()
            self.plugin_step = self.plugin_ms = 0
            try:
                await self.status("computing", 0, revision=revision)
            except WebSocketDisconnect:
                return
            await self.run_plugin(command, revision)
            if self.revision == revision:
                return

    async def run_plugin(self, command: Start, revision: int) -> None:
        started = monotonic()
        streaming = False
        try:
            if not self.use_tensors:
                raise ValueError("This plugin requires the mlviz.v2 WebSocket protocol.")
            # Reuse the most recently idle worker so numerical libraries can reuse per-thread allocations.
            runner_type = await run_in_threadpool(load_runner, command.algo_id)
            runner = runner_type(self.stop, seed=command.seed)
            frames = runner.frame_steps(command.session_id, command.dataset, command.params, final_only=revision > 0)
            try:
                while not self.stop.is_set():
                    item = await run_in_threadpool(next, frames, None)
                    if item is None or self.stop.is_set():
                        break
                    step, frame = item
                    heavy = len(frame) > LIGHT_FRAME_BYTES
                    if heavy:
                        self.heavy_frames[step] = frame
                        if len(self.heavy_frames) > HEAVY_CACHE_STEPS:
                            self.heavy_frames.popitem(last=False)
                    if not streaming or heavy:
                        await self.status("streaming", round((monotonic() - started) * 1000), revision=revision)
                        streaming = True
                    if self.stop.is_set():
                        break
                    self.credit.clear()
                    self.waiting_step = step
                    self.plugin_step = step
                    await self.socket.send_bytes(frame)
                    await self.credit.wait()
            finally:
                frames.close()
            state, message = ("cancelled" if self.stop.is_set() else "done"), None
        except WebSocketDisconnect:
            return
        except (ValueError, NotImplementedError) as exc:
            state, message = "error", str(exc)
        except Exception:
            logging.getLogger(__name__).exception("Plugin %s failed", command.algo_id)
            state, message = "error", "The computation could not be completed."
        self.plugin_ms = round((monotonic() - started) * 1000)
        if not self.closed and self.plugin is command:
            try:
                await self.status(state, self.plugin_ms, message, self.plugin_step, revision)
            except WebSocketDisconnect:
                pass

    async def run(self, values: list[float]) -> None:
        started = monotonic()
        frame = None
        try:
            result = await asyncio.to_thread(sample_mean, values, self.stop)
            if self.stop.is_set() or result is None:
                state, message = "cancelled", None
            else:
                state, message = "done", f"Mean = {result:g}"
                if self.use_tensors:
                    frame = pack_frame(self.session_id, 0, [
                        Tensor(1, DType.F32, (len(values),), pack(f"<{len(values)}f", *values)),
                        Tensor(2, DType.F32, (1,), pack("<f", result)),
                    ])
        except Exception:
            logging.getLogger(__name__).exception("Sample worker failed")
            state, message = "error", "The computation could not be completed."
        if not self.closed:
            try:
                if frame is not None:
                    await self.socket.send_bytes(frame)
                await self.status(state, round((monotonic() - started) * 1000), message)
            except WebSocketDisconnect:
                pass

    async def status(self, state: str, compute_ms: int, message: str | None = None,
                     step: int = 0, revision: int | None = None) -> None:
        payload = {
            "type": "STATUS",
            "session_id": self.session_id,
            "state": state,
            "cache_window": self.cache_window if revision is not None else [step, step],
            "compute_ms": compute_ms,
        }
        if message:
            payload["message"] = message
        if revision is not None:
            payload["revision"] = revision
            if state == "computing":
                payload["light_frame_bytes"] = LIGHT_FRAME_BYTES
        await self.socket.send_json(payload)

    async def cancel(self, *, explicit: bool = False) -> None:
        notify = self.plugin is not None and self.task is not None and (explicit or not self.task.done())
        self.plugin = None
        self.clear_playback()
        if self.task is not None:
            self.stop.set()
            await self.task
            self.task = None
        if notify and not self.closed:
            await self.status("cancelled", self.plugin_ms, step=self.plugin_step, revision=self.revision)

    async def close(self) -> None:
        self.closed = True
        await self.cancel()
