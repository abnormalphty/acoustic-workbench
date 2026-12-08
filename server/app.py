"""Local workbench application and numerical REST API."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import Field, ValidationError
import yaml

from analysis import analytical_modes
from config import Project, Settings, air_properties, default_config, validate_config
from geometry import estimate_mesh, geometry_info

from .jobs import Jobs

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def lifespan(app):
    app.state.jobs = Jobs()
    try:
        yield
    finally:
        app.state.jobs.close()


app = FastAPI(title="三维声学耦合仿真工作台", version="1.0", lifespan=lifespan)


class ConfigRequest(Settings):
    config: Project = Field(default_factory=Project)


class JobRequest(ConfigRequest):
    kind: Literal["mesh", "field", "sweep", "compare", "sensitivity"]
    frequency: Annotated[float, Field(gt=0)] | None = None


def as_config(payload):
    return payload.config.model_dump(mode="json", exclude_none=True)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def configuration():
    return default_config()


@app.post("/api/preview")
def preview(payload: ConfigRequest):
    cfg = as_config(payload)
    study = cfg["study"]
    fmin = min(study["start"], study["frequency"])
    fmax = max(study["stop"], study["frequency"])
    try:
        geometry = geometry_info(cfg)
        estimate = estimate_mesh(cfg, fmax)
        modes = analytical_modes(cfg, fmin, fmax)
    except (ValueError, OverflowError, ZeroDivisionError) as exc:
        raise HTTPException(422, str(exc)) from exc
    c, rho = air_properties(cfg)
    return {"geometry": geometry, "estimate": estimate, "modes": modes, "air": {"c": c, "rho": rho}}


@app.post("/api/yaml/import")
def import_settings(raw: Annotated[bytes, Body(media_type="text/plain")]):
    if len(raw) > 128_000:
        raise HTTPException(413, "配置文件超过 128 KB")
    try:
        return validate_config(yaml.safe_load(raw))
    except (yaml.YAMLError, ValidationError, UnicodeError, RecursionError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/yaml/export")
def export_settings(payload: ConfigRequest):
    return Response(
        yaml.safe_dump(as_config(payload), allow_unicode=True, sort_keys=False),
        media_type="application/yaml",
        headers={"Content-Disposition": 'attachment; filename="acoustic-model.yaml"'},
    )


@app.post("/api/jobs", status_code=202)
def submit(payload: JobRequest, request: Request):
    cfg = as_config(payload)
    try:
        geometry_info(cfg)
        frequency = payload.frequency or cfg["study"]["frequency"]
        return request.app.state.jobs.submit(payload.kind, cfg, frequency)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OverflowError as exc:
        raise HTTPException(429, str(exc)) from exc


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, request: Request):
    try:
        return request.app.state.jobs.get(job_id)
    except KeyError as exc:
        raise HTTPException(404, "计算任务不存在或已清理") from exc


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request):
    try:
        return request.app.state.jobs.cancel(job_id)
    except KeyError as exc:
        raise HTTPException(404, "计算任务不存在或已清理") from exc


_FILES = {
    "mesh": ("mesh.json", "application/json"),
    "field": ("field.json", "application/json"),
    "csv": ("response.csv", "text/csv"),
    "vtu": ("mesh.vtu", "application/xml"),
}


@app.get("/api/jobs/{job_id}/{artifact}")
def download(job_id: str, artifact: Literal["mesh", "field", "csv", "vtu"], request: Request):
    name, media_type = _FILES[artifact]
    try:
        path = request.app.state.jobs.file(job_id, name)
    except KeyError as exc:
        raise HTTPException(404, "计算任务不存在或已清理") from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, "任务未生成该输出或仍在计算中") from exc
    return FileResponse(path, media_type=media_type, filename=name if artifact in ("csv", "vtu") else None)


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="workbench")
