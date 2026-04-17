from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles


@dataclass
class GatewayConfig:
    project_root: Path
    frontend_dir: Path
    service_registry_path: Path
    timeout_seconds: int
    cors_allow_origins: list[str]


def _env_path(name: str, default: str) -> Path:
    return Path(os.getenv(name, default)).expanduser().resolve()


def load_gateway_config() -> GatewayConfig:
    project_root = _env_path("SYNAGENT_PROJECT_ROOT", ".")
    frontend_dir = _env_path("SYNAGENT_FRONTEND_DIR", str(project_root / "platform" / "frontend"))
    service_registry_path = _env_path(
        "SYNAGENT_SERVICE_REGISTRY",
        str(project_root / "platform" / "runtime" / "backend_registry.json"),
    )

    cors_origins_raw = os.getenv("SYNAGENT_CORS_ALLOW_ORIGINS", "*")
    cors_allow_origins = [x.strip() for x in cors_origins_raw.split(",") if x.strip()]

    return GatewayConfig(
        project_root=project_root,
        frontend_dir=frontend_dir,
        service_registry_path=service_registry_path,
        timeout_seconds=int(os.getenv("SYNAGENT_GATEWAY_TIMEOUT_SECONDS", "120")),
        cors_allow_origins=cors_allow_origins,
    )


cfg = load_gateway_config()
app = FastAPI(title="SynAgent-KG Platform Gateway", version="1.0.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.cors_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_registry() -> Dict[str, Any]:
    if not cfg.service_registry_path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Backend registry not found: {cfg.service_registry_path}",
        )

    try:
        data = json.loads(cfg.service_registry_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Failed to parse backend registry: {e}")

    backend_url = str(data.get("backend_url", "")).strip().rstrip("/")
    token = str(data.get("token", "")).strip()

    if not backend_url:
        raise HTTPException(status_code=503, detail="Backend registry exists but backend_url is empty.")

    return {
        "backend_url": backend_url,
        "token": token,
        "host": data.get("host", ""),
        "port": data.get("port", ""),
        "job_id": data.get("job_id", ""),
    }


def _proxy_get(path: str):
    reg = _load_registry()
    headers = {}
    if reg["token"]:
        headers["x-synagent-kg-internal-token"] = reg["token"]

    url = f"{reg['backend_url']}{path}"
    try:
        resp = requests.get(url, headers=headers, timeout=cfg.timeout_seconds)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gateway failed to reach backend: {e}")

    try:
        payload = resp.json()
    except Exception:
        payload = {"detail": resp.text}

    return JSONResponse(status_code=resp.status_code, content=payload)


def _proxy_post(path: str, payload: Dict[str, Any]):
    reg = _load_registry()
    headers = {"Content-Type": "application/json"}
    if reg["token"]:
        headers["x-synagent-kg-internal-token"] = reg["token"]

    url = f"{reg['backend_url']}{path}"
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout_seconds)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gateway failed to reach backend: {e}")

    try:
        body = resp.json()
    except Exception:
        body = {"detail": resp.text}

    return JSONResponse(status_code=resp.status_code, content=body)


@app.get("/api/health")
def health():
    return _proxy_get("/api/health")


@app.get("/api/meta")
def meta():
    return _proxy_get("/api/meta")


@app.post("/api/predict")
def predict(payload: Dict[str, Any]):
    return _proxy_post("/api/predict", payload)


@app.get("/api/gateway_status")
def gateway_status():
    reg = _load_registry()
    return {
        "status": "ok",
        "registry_path": str(cfg.service_registry_path),
        "backend_url": reg["backend_url"],
        "backend_host": reg["host"],
        "backend_port": reg["port"],
        "backend_job_id": reg["job_id"],
    }


if cfg.frontend_dir.exists():
    @app.get("/")
    def root():
        return FileResponse(cfg.frontend_dir / "index.html")

    app.mount("/static", StaticFiles(directory=cfg.frontend_dir), name="static")
