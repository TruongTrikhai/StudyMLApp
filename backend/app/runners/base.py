from collections.abc import Iterator, Sequence
from threading import Event

from ..protocol import Tensor, pack_frame


class BaseRunner:
    def __init__(self, cancel_event: Event, *, seed: int = 0):
        self.cancel_event = cancel_event
        self.seed = seed

    def steps(self, dataset: list, params: dict) -> Iterator[Sequence[Tensor]]:
        raise NotImplementedError

    def frame_steps(
        self, session_id: int, dataset: list, params: dict, *, final_only: bool = False,
    ) -> Iterator[tuple[int, bytes]]:
        final = None
        for step, tensors in enumerate(self.steps(dataset, params)):
            if self.cancel_event.is_set():
                return
            if final_only:
                final = (step, tensors)
            else:
                yield step, pack_frame(session_id, step, tensors)
        if final is not None and not self.cancel_event.is_set():
            step, tensors = final
            yield step, pack_frame(session_id, step, tensors)

    def frames(self, session_id: int, dataset: list, params: dict) -> Iterator[bytes]:
        for _, frame in self.frame_steps(session_id, dataset, params):
            yield frame
