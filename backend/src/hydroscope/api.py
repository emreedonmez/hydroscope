import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Annotated, Literal
from uuid import UUID

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import Headers
from starlette.middleware.trustedhost import TrustedHostMiddleware
from threadpoolctl import threadpool_limits

from .diagnostics import AcquisitionCosts, DecisionCosts, Settings, diagnose, feature_reader
from .origins import browser_origins
from .research_api import router as research_router
from .robustness import corrupted_features
from .schema import BENCHMARKS, BITS, CHANNELS, ROOT, ROWS, SEED
from .service import Service, paired_signal, telemetry
from .storage import get_record, history, save_record

logger = logging.getLogger("uvicorn.error")
Group = Literal["pressure", "flow_power", "temperature", "vibration"]
Cycle = Annotated[int, Path(ge=0, lt=ROWS)]


class BodyLimit:
    def __init__(self, app, allowed_origins: list[str], limit: int = 16_384):
        self.app = app
        self.allowed_origins = set(allowed_origins)
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        origin = headers.get("origin")
        host_origin = f"{scope['scheme']}://{headers.get('host')}"
        if origin and origin != host_origin and origin not in self.allowed_origins:
            await JSONResponse({"error": "Origin is not allowed"}, 403)(scope, receive, send)
            return
        data = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(data) + len(chunk) > self.limit:
                await JSONResponse({"error": "Request body exceeds 16 KiB"}, 413)(
                    scope, receive, send
                )
                return
            data.extend(chunk)
            if not message.get("more_body"):
                break

        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": bytes(data), "more_body": False}

        await self.app(scope, replay, send)


class DiagnosticRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cycle: int = Field(ge=0, lt=ROWS)
    initial: set[Group] = Field(default_factory=set, max_length=4)
    unavailable: set[Group] = Field(default_factory=set, max_length=4)
    budget: int = Field(default=8, ge=0, le=100)
    confidence: float = Field(default=0.80, ge=0.4, le=0.999)
    min_gain: float = Field(default=0.02, ge=0, le=2)
    costs: DecisionCosts = Field(default_factory=DecisionCosts)
    group_costs: AcquisitionCosts = Field(default_factory=AcquisitionCosts)
    adaptive: bool = True
    save: bool = False

    def settings(self) -> Settings:
        return Settings(
            budget=self.budget,
            initial=sum(BITS[group] for group in self.initial),
            unavailable=sum(BITS[group] for group in self.unavailable),
            confidence=self.confidence,
            min_gain=self.min_gain,
            costs=self.costs,
            adaptive=self.adaptive,
            group_costs=self.group_costs.model_dump(),
        )


class SimulationRequest(DiagnosticRequest):
    channel: str
    kind: Literal["missing", "noise", "bias", "drift", "stuck", "clip"]
    intensity: float = Field(default=1, ge=0, le=3)
    seed: int = Field(default=SEED, ge=0, le=2**32 - 1)


class ClassResult(BaseModel):
    label: int
    condition: str
    probability: float


class ComponentResult(BaseModel):
    key: str
    predicted: int
    condition: str
    classes: list[ClassResult]
    confidence: float
    entropy: float
    risk: float
    expected_losses: dict[str, float]
    action: str
    rule: str
    accepted: bool


class Candidate(BaseModel):
    group: Group
    bit: int
    cost: int
    post_risk: float
    gain: float
    utility: float
    affordable: bool


class StateResult(BaseModel):
    components: list[ComponentResult]
    accepted: bool
    risk: float
    mask: int
    cost: int
    candidates: list[Candidate]
    observed: list[Group]
    missing: list[Group]
    unavailable: list[Group]


class Step(StateResult):
    acquire: Group | None
    reason: str


class Diagnosis(StateResult):
    trace: list[Step]
    stop_reason: str
    budget: int


class DiagnosticResponse(BaseModel):
    cycle: int
    model: str
    diagnosis: Diagnosis
    record_id: UUID | None


class SimulationResponse(BaseModel):
    before: Diagnosis
    after: Diagnosis
    signal: dict


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    with threadpool_limits(limits=1):
        try:
            app.state.service = Service.load()
            logger.info(
                "hydroscope artifacts_ready=true version=%s", app.state.service.model_id[:12]
            )
        except (OSError, ValueError, KeyError):
            logger.exception("hydroscope artifacts_ready=false")
            app.state.service = None
        yield


app = FastAPI(title="HydroScope", version="1.0.0", lifespan=lifespan)
origins = browser_origins()
app.add_middleware(BodyLimit, allowed_origins=origins)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
BASE = "/api/v1"
app.include_router(research_router)


@app.middleware("http")
async def response_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(HTTPException)
async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse({"error": exc.detail}, exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        {
            "error": "Invalid request",
            "issues": [
                {"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()
            ],
        },
        422,
    )


def ready(request: Request) -> Service:
    if request.app.state.service is None:
        raise HTTPException(503, "Prepare the UCI dataset and train the local models.")
    return request.app.state.service


Local = Annotated[Service, Depends(ready)]


@app.get(BASE + "/health")
def health() -> dict:
    return {"status": "ok", "mode": "local"}


@app.get(BASE + "/ready")
def readiness(service: Local) -> dict:
    return {"ready": True, "model": service.model_id}


@app.get(BASE + "/dataset")
def dataset(service: Local) -> dict:
    return {
        **service.data.manifest,
        "model": service.model_id,
        "channels": CHANNELS,
        "test_cases": len(service.manifest["split"]["partitions"]["test"]),
    }


@app.get(BASE + "/cases")
def cases(
    service: Local, offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100)
) -> list[dict]:
    return service.cases(offset, limit)


@app.get(BASE + "/cases/{cycle}/telemetry/{channel}")
def readings(
    service: Local, cycle: Cycle, channel: str, points: int = Query(240, ge=30, le=6000)
) -> dict:
    if channel not in CHANNELS:
        raise HTTPException(404, "Unknown channel")
    return telemetry(service.data, cycle, channel, points)


@app.post(BASE + "/diagnostics", response_model=DiagnosticResponse)
def diagnostics(request: DiagnosticRequest, service: Local) -> dict:
    try:
        result = diagnose(
            service.registry,
            feature_reader(service.data.features[request.cycle]),
            request.settings(),
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    saved = None
    if request.save:
        configuration = request.model_dump(mode="json", exclude={"save"})
        saved = save_record(
            request.cycle, service.model_id, {**result, "configuration": configuration}
        )
    return {
        "cycle": request.cycle,
        "model": service.model_id,
        "diagnosis": result,
        "record_id": saved["id"] if saved else None,
    }


@app.post(BASE + "/predictions", response_model=DiagnosticResponse)
def predictions(request: DiagnosticRequest, service: Local) -> dict:
    return diagnostics(request.model_copy(update={"adaptive": False, "save": False}), service)


@app.post(BASE + "/robustness", response_model=SimulationResponse)
def robustness(request: SimulationRequest, service: Local) -> dict:
    if request.channel not in CHANNELS:
        raise HTTPException(404, "Unknown channel")
    try:
        x = corrupted_features(
            service.data,
            np.array([request.cycle]),
            request.channel,
            request.kind,
            request.intensity,
            request.seed,
        )[0]
        settings = request.settings()
        return {
            "before": diagnose(
                service.registry,
                feature_reader(service.data.features[request.cycle]),
                replace(settings, unavailable=0),
            ),
            "after": diagnose(service.registry, feature_reader(x), settings),
            "signal": paired_signal(
                service.data,
                request.cycle,
                request.channel,
                request.kind,
                request.intensity,
                request.seed,
            ),
        }
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get(BASE + "/benchmarks")
def benchmarks() -> dict:
    path = BENCHMARKS / "results.json"
    if not path.is_file():
        raise HTTPException(404, "Run the benchmark to produce evaluation results.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get(BASE + "/history")
def diagnostic_history(limit: int = Query(50, ge=1, le=100)) -> list[dict]:
    return history(limit)


@app.get(BASE + "/history/{record_id}/report")
def export_report(record_id: UUID) -> JSONResponse:
    record = get_record(str(record_id))
    if record is None:
        raise HTTPException(404, "Diagnostic record not found")
    return JSONResponse(
        record,
        headers={"Content-Disposition": f'attachment; filename="hydroscope-{record_id}.json"'},
    )


if os.getenv("HYDROSCOPE_SERVE_FRONTEND") == "1":
    app.mount("/", StaticFiles(directory=ROOT / "frontend" / "dist", html=True), name="workstation")
