from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AppConfig:
    project_root: Path
    host: str
    port: int
    debug: bool

    model_config_path: Path
    model_checkpoint_path: Path
    reference_data_csv: Path

    smiles_map_path: Path
    semantic_embeddings_path: Path
    cell_feature_path: Path
    drug_targets_path: Path
    drug_motif_ids_path: Path
    motif_vocab_path: Path
    pathway_manager_path: Path
    literature_evidence_json: Path | None

    llm_provider: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout_seconds: int
    llm_temperature: float
    llm_max_tokens: int

    frontend_dir: Path
    cors_allow_origins: list[str]


    internal_api_token: str
    service_registry_path: Path


def _env_path(name: str, default: str) -> Path:
    return Path(os.getenv(name, default)).expanduser().resolve()


def load_config() -> AppConfig:
    project_root = _env_path("SYNAGENT_PROJECT_ROOT", ".")
    frontend_dir = _env_path("SYNAGENT_FRONTEND_DIR", str(project_root / "synagent_platform" / "frontend"))
    literature_env = os.getenv("SYNAGENT_LITERATURE_EVIDENCE_JSON", "").strip()
    literature_path = Path(literature_env).expanduser().resolve() if literature_env else None

    cors_origins_raw = os.getenv("SYNAGENT_CORS_ALLOW_ORIGINS", "*")
    cors_allow_origins = [x.strip() for x in cors_origins_raw.split(",") if x.strip()]

    return AppConfig(
        project_root=project_root,
        host=os.getenv("SYNAGENT_HOST", "0.0.0.0"),
        port=int(os.getenv("SYNAGENT_PORT", "8080")),
        debug=os.getenv("SYNAGENT_DEBUG", "false").lower() == "true",

        model_config_path=_env_path(
            "SYNAGENT_MODEL_CONFIG",
            str(project_root / "configs" / "v3_supervised_align_inner_val_20.yaml"),
        ),
        model_checkpoint_path=_env_path(
            "SYNAGENT_MODEL_CHECKPOINT",
            str(project_root / "results_final_retrain" / "cold_start" / "synagent-kg" / "best_model.pt"),
        ),
        reference_data_csv=_env_path(
            "SYNAGENT_REFERENCE_DATA_CSV",
            str(project_root / "data" / "processed" / "final_retrain" / "cold_start" / "train_cold_start.csv"),
        ),

        smiles_map_path=_env_path(
            "SYNAGENT_SMILES_MAP",
            str(project_root / "data" / "processed" / "drug_smiles_map.pkl"),
        ),
        semantic_embeddings_path=_env_path(
            "SYNAGENT_SEMANTIC_EMBEDDINGS",
            str(project_root / "data" / "processed" / "semantic_embeddings.pkl"),
        ),
        cell_feature_path=_env_path(
            "SYNAGENT_CELL_FEATURES",
            str(project_root / "data" / "processed" / "cell_line_features.pkl"),
        ),
        drug_targets_path=_env_path(
            "SYNAGENT_DRUG_TARGETS",
            str(project_root / "data" / "processed" / "drug_targets.pkl"),
        ),
        drug_motif_ids_path=_env_path(
            "SYNAGENT_DRUG_MOTIF_IDS",
            str(project_root / "data" / "processed" / "drug_motif_ids.pkl"),
        ),
        motif_vocab_path=_env_path(
            "SYNAGENT_MOTIF_VOCAB",
            str(project_root / "data" / "processed" / "motif_vocab.pkl"),
        ),
        pathway_manager_path=_env_path(
            "SYNAGENT_PATHWAY_MANAGER",
            str(project_root / "data" / "processed" / "pathway_manager.pkl"),
        ),
        literature_evidence_json=literature_path,

        llm_provider=os.getenv("SYNAGENT_LLM_PROVIDER", "openai_compatible"),
        llm_base_url=os.getenv("SYNAGENT_LLM_BASE_URL", "https://api.openai.com/v1"),
        llm_api_key=os.getenv("SYNAGENT_LLM_API_KEY", ""),
        llm_model=os.getenv("SYNAGENT_LLM_MODEL", "gpt-4.1"),
        llm_timeout_seconds=int(os.getenv("SYNAGENT_LLM_TIMEOUT_SECONDS", "90")),
        llm_temperature=float(os.getenv("SYNAGENT_LLM_TEMPERATURE", "0.2")),
        llm_max_tokens=int(os.getenv("SYNAGENT_LLM_MAX_TOKENS", "1200")),

        frontend_dir=frontend_dir,
        cors_allow_origins=cors_allow_origins,


        internal_api_token=os.getenv("SYNAGENT_INTERNAL_API_TOKEN", "").strip(),
        service_registry_path=_env_path(
            "SYNAGENT_SERVICE_REGISTRY",
            str(project_root / "synagent_platform" / "runtime" / "backend_registry.json"),
        ),
    )
