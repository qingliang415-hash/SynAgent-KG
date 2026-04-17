from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import load_config
from .inference_service import SynAgentKGPlatformService
from .schemas import MetaResponse, PredictionRequest, PredictionResponse


config = load_config()
service = SynAgentKGPlatformService(config)

app = FastAPI(title="SynAgent-KG Platform Backend", version="1.1.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_internal_token(request: Request) -> None:
    expected = (config.internal_api_token or "").strip()
    if not expected:
        return

    received = request.headers.get("x-synagent-kg-internal-token", "").strip()
    if received != expected:
        raise HTTPException(status_code=401, detail="Invalid internal API token.")


@app.get("/api/health")
def health(request: Request):
    _check_internal_token(request)
    return {
        "status": "ok",
        "llm_enabled": service.llm_client.enabled,
        "llm_provider": config.llm_provider,
        "llm_model": config.llm_model,
        "device": service.device,
        "checkpoint": str(config.model_checkpoint_path),
    }


@app.get("/api/meta", response_model=MetaResponse)
def meta(request: Request) -> MetaResponse:
    _check_internal_token(request)
    return MetaResponse(
        drugs=service.list_drugs(),
        cell_lines=service.list_cell_lines(),
        llm_enabled=service.llm_client.enabled,
        llm_provider=config.llm_provider,
        llm_model=config.llm_model,
    )


@app.post("/api/predict", response_model=PredictionResponse)
def predict(request: Request, payload: PredictionRequest) -> PredictionResponse:
    _check_internal_token(request)
    try:
        return service.predict(payload)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Missing required file: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if config.frontend_dir.exists():
    @app.get("/")
    def root():
        return FileResponse(config.frontend_dir / "index.html")

    app.mount("/static", StaticFiles(directory=config.frontend_dir), name="static")
