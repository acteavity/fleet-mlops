"""FastAPI service for the registered champion model.

    export FLEET_API_KEY="change-me"            # never commit the real key
    uvicorn serve.app:app --port 8000
    curl -s localhost:8000/health
    curl -s -X POST localhost:8000/predict -H "X-API-Key: $FLEET_API_KEY" \
         -H "Content-Type: application/json" -d @scripts/example_request.json

The model is loaded from the MLflow registry alias models:/fleet-unplanned-repair@champion.
The request carries one day of raw telemetry; the server adds the vehicle's stored recent history
and runs the same cleaning + feature code as training (fleet/scoring.py).
Driver fields are rejected: personal data is never accepted by the API.
"""
import os
import secrets
from contextlib import asynccontextmanager
import datetime as dt
from typing import List, Optional

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from fleet.config import MAX_BATCH_ROWS, RISK_THRESHOLD
from fleet.logs import get_logger
from fleet.scoring import score_rows

log = get_logger("fleet.api")


class TelemetryIn(BaseModel):
    """One vehicle-day of telemetry. Ranges are the physically possible ones (fleet/config.py)."""
    model_config = ConfigDict(extra="forbid")   # e.g. driver_name -> 422

    date: dt.date
    vehicle_id: str = Field(pattern=r"^[Vv]-?\d{1,4}$", examples=["V012"])
    odometer_km: float = Field(ge=0, le=2_000_000)
    km_today: float = Field(ge=0, le=1000)
    engine_hours_today: Optional[float] = Field(default=None, ge=0, le=24)
    idle_min: Optional[float] = Field(default=None, ge=0, le=1440)
    avg_speed_kmh: Optional[float] = Field(default=None, ge=0, le=130)
    harsh_brake_count: Optional[int] = Field(default=None, ge=0, le=200)
    harsh_accel_count: Optional[int] = Field(default=None, ge=0, le=200)
    max_engine_temp_c: Optional[float] = Field(default=None, ge=40, le=150)
    min_oil_pressure_kpa: Optional[float] = Field(default=None, ge=50, le=700)
    min_battery_v: Optional[float] = Field(default=None, ge=8, le=16)
    min_tire_pressure_kpa: Optional[float] = Field(default=None, ge=100, le=400)
    fuel_l_per_100km: Optional[float] = Field(default=None, ge=2, le=60)
    active_fault_codes: int = Field(ge=0, le=50)
    cargo_load_pct: Optional[float] = Field(default=None, ge=0, le=100)
    ambient_temp_c: Optional[float] = Field(default=None, ge=-40, le=55)
    last_service_date: Optional[dt.date] = None
    last_service_odometer_km: Optional[float] = Field(default=None, ge=0, le=2_000_000)


class BatchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rows: List[TelemetryIn] = Field(min_length=1, max_length=MAX_BATCH_ROWS)


class PredictionOut(BaseModel):
    vehicle_id: str
    date: dt.date
    probability: float
    service_soon: bool
    model_version: str


def _load_from_registry():
    from fleet import registry, versioning
    registry.setup()
    model, tags, version = registry.champion_info()
    if model is None:
        raise RuntimeError("no champion registered: run `python pipeline.py run-all` first")
    data, manifest = versioning.load_version()
    log.info("loaded champion v%s (%s), data %s", version, tags.get("model_name"), manifest["version"])
    return model, data, version


def create_app(model=None, data=None, version="test"):
    """Pass model/data to skip the registry (used by the tests)."""

    @asynccontextmanager
    async def lifespan(app):
        if model is None:
            app.state.model, app.state.data, app.state.version = _load_from_registry()
        else:
            app.state.model, app.state.data, app.state.version = model, data, version
        yield

    app = FastAPI(title="Fleet unplanned-repair risk", version="1.0", lifespan=lifespan)

    def require_key(x_api_key: Optional[str] = Header(default=None)):
        expected = os.environ.get("FLEET_API_KEY")
        if not expected:
            raise HTTPException(503, "server has no FLEET_API_KEY set")
        if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
            raise HTTPException(401, "missing or wrong X-API-Key")

    def _score(rows):
        df = pd.DataFrame([r.model_dump() for r in rows])
        try:
            out = score_rows(app.state.model, df, app.state.data)
        except KeyError as err:
            raise HTTPException(422, str(err.args[0]))
        except ValueError as err:
            raise HTTPException(422, str(err))
        log.info("scored %d row(s)", len(out))   # no inputs logged: keep logs small and clean
        return [PredictionOut(vehicle_id=r.vehicle_id, date=r.date.date(), probability=round(float(r.probability), 4),
                              service_soon=bool(r.probability >= RISK_THRESHOLD),
                              model_version=str(app.state.version))
                for r in out.itertuples()]

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": str(app.state.version)}

    @app.post("/predict", response_model=PredictionOut, dependencies=[Depends(require_key)])
    def predict(row: TelemetryIn):
        return _score([row])[0]

    @app.post("/predict_batch", response_model=List[PredictionOut], dependencies=[Depends(require_key)])
    def predict_batch(batch: BatchIn):
        return _score(batch.rows)

    return app


# `uvicorn serve.app:app` builds the real app (loads the champion when the server starts).
app = create_app()
