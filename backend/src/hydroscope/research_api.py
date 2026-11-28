"""Serve immutable research outputs and bounded recorded-sample WebSocket replay."""

import asyncio
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from .schema import BENCHMARKS, ROOT

router = APIRouter(prefix="/api/v2", tags=["research"])
REPLAY_PATH = ROOT / "frontend/public/research-replay.json"


def file(path: Path, media: str) -> FileResponse:
    if not path.is_file():
        raise HTTPException(404, "Research export unavailable. Run scripts/research_v2.py.")
    return FileResponse(path, media_type=media)


@router.get("/benchmarks")
def research_benchmarks():
    return file(BENCHMARKS / "v2_results.json", "application/json")


@router.get("/benchmarks/metrics")
def research_metrics():
    return file(BENCHMARKS / "v2_metrics.csv", "text/csv")


@router.get("/benchmarks/cases")
def research_cases():
    return file(BENCHMARKS / "v2_paired_cases.csv", "text/csv")


@router.get("/benchmarks/configuration")
def research_configuration():
    return file(BENCHMARKS / "v2_selection.json", "application/json")


@router.get("/replay")
def research_replay():
    return file(REPLAY_PATH, "application/json")


@lru_cache(maxsize=1)
def catalog(path: Path, modified: int) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def frames(points: list, limit: int = 20) -> list[list]:
    if not points:
        raise ValueError("Recorded signal must include sample points")
    step = max(1, (len(points) + limit - 1) // limit)
    return [points[index : index + step] for index in range(0, len(points), step)]


def allowed_origin(socket: WebSocket) -> bool:
    origin = socket.headers.get("origin")
    if origin is None:
        return True
    protocol = "https" if socket.url.scheme == "wss" else "http"
    same = f"{protocol}://{socket.headers.get('host')}"
    dev = os.getenv("HYDROSCOPE_CORS", "http://127.0.0.1:5173,http://localhost:5173").split(",")
    return origin == same or origin in dev


@router.websocket("/replay/stream")
async def stream(
    socket: WebSocket,
    dataset: Literal["uci", "aviation"],
    case: int = Query(ge=0),
    channel: str = Query(min_length=1, max_length=40),
    speed: float = Query(default=4, ge=0.5, le=16),
    offset: int = Query(default=0, ge=0, le=20),
):
    if not allowed_origin(socket):
        await socket.close(code=1008)
        return
    try:
        systems = catalog(REPLAY_PATH, REPLAY_PATH.stat().st_mtime_ns)["systems"]
        entry = next(row for row in systems[dataset]["cases"] if row["id"] == case)
        signal = entry["signals"][channel]
        batches = frames(signal["points"])
    except (OSError, KeyError, StopIteration, ValueError):
        await socket.close(code=1008)
        return
    await socket.accept()
    try:
        await socket.send_json(
            {
                "kind": "metadata",
                "frames": len(batches),
                "duration": entry["duration"],
                "channel": channel,
                "rate": signal["rate"],
                "mode": "recorded",
            }
        )
        for index in range(offset, len(batches)):
            await asyncio.sleep(entry["duration"] / len(batches) / speed)
            await socket.send_json({"kind": "frame", "index": index, "points": batches[index]})
        await socket.send_json({"kind": "complete"})
        await socket.close()
    except (WebSocketDisconnect, OSError):
        return
