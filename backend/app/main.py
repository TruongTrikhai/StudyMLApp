import tomllib
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from .protocol import SUBPROTOCOL
from .session import Ack, GetSnapshot, SessionManager, Start, UpdateParams, control_message

with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as manifest:
    version = tomllib.load(manifest)["project"]["version"]

app = FastAPI(title="AI & ML Visualization Studio", version=version)
ALLOWED_ORIGINS = {"http://127.0.0.1:5173", "http://localhost:5173"}


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"service": "ml-viz-backend", "status": "ok", "version": app.version}


@app.websocket("/ws")
async def session_socket(socket: WebSocket) -> None:
    origins = socket.headers.getlist("origin")
    if len(origins) != 1 or origins[0] not in ALLOWED_ORIGINS:
        await socket.close(code=1008)
        return

    use_tensors = SUBPROTOCOL in socket.scope.get("subprotocols", ())
    await socket.accept(subprotocol=SUBPROTOCOL if use_tensors else None)
    session = SessionManager(socket, use_tensors=use_tensors)
    try:
        while True:
            packet = await socket.receive()
            if packet["type"] == "websocket.disconnect":
                break
            try:
                command = control_message.validate_json(packet.get("text") or "")
            except ValidationError:
                await session.close()
                await socket.close(code=1008, reason="Invalid control message")
                break
            if isinstance(command, Start):
                await session.start(command)
            elif isinstance(command, UpdateParams):
                session.update(command)
            elif isinstance(command, Ack):
                session.ack(command)
            elif isinstance(command, GetSnapshot):
                await session.snapshot(command)
            elif command.session_id == session.session_id:
                await session.cancel(explicit=True)
    except WebSocketDisconnect:
        pass
    finally:
        await session.close()
