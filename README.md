# SynAgent-KG

SynAgent-KG is a multimodal framework for drug-combination synergy prediction. The repository centers on `SynAgentKGSynergy`, a PyTorch/PyG model that integrates molecular structure graphs, semantic drug embeddings, drug-target profiles, pathway priors, BRICS-derived motifs, and cell-line context to predict Loewe synergy scores while jointly learning a binary synergistic/non-synergistic auxiliary task.

This repository also includes data rebuilding scripts, baseline models, external-dataset evaluation utilities, and a lightweight FastAPI inference service for platform-style deployment. The current README is written against the codebase as it exists in this repository and is intended to support research-grade reproducibility rather than serve as a marketing summary.

## 1. Scope and Implemented Method

### 1.1 Prediction task

Given a drug pair `(drug1, drug2)` and a cell line, the model predicts:

- a continuous Loewe synergy score
- an auxiliary binary synergy label derived from the raw score threshold (`0.0` in the dataset loader)

The main data object is defined in [`src/training/dataset.py`](src/training/dataset.py), where each sample may contain:

- molecular graphs derived from SMILES
- semantic embeddings for both drugs
- target IDs for both drugs
- motif IDs for both drugs
- cell-line ID and optional expression vector
- standardized regression target and binary classification label

### 1.2 Core model design

The primary architecture is implemented in [`src/models/synagent_kg.py`](src/models/synagent_kg.py). In the current code, the model is composed of:

1. **Structural tower**
   - `StructuralTower` for standard molecular graph encoding
   - `MotifAwareStructuralTower` for graph + BRICS motif fusion
   - implemented in [`src/models/structural_tower.py`](src/models/structural_tower.py) and [`src/models/structural_tower_v3.py`](src/models/structural_tower_v3.py)

2. **Semantic tower**
   - transforms fixed drug semantic embeddings into the shared hidden space
   - implemented in [`src/models/semantic_tower.py`](src/models/semantic_tower.py)

3. **Target tower**
   - `TargetTower` for learned target embeddings
   - `KnowledgeAwareTargetTower` for pathway-aware target projection using a gene-pathway matrix
   - implemented in [`src/models/target_tower.py`](src/models/target_tower.py) and [`src/models/target_tower_v3.py`](src/models/target_tower_v3.py)

4. **Cell-line tower**
   - uses cell-line IDs and optional expression vectors
   - implemented in [`src/models/cell_line_tower.py`](src/models/cell_line_tower.py)

5. **Interaction and fusion**
   - per-modality drug-drug interaction encoding
   - context-aware fusion via multi-head attention conditioned on cell-line representation
   - implemented in [`src/models/drug_interaction.py`](src/models/drug_interaction.py) and [`src/models/context_fusion.py`](src/models/context_fusion.py)

6. **Multi-task prediction head**
   - one regression head and one auxiliary classification head
   - implemented in [`src/models/multi_task_head.py`](src/models/multi_task_head.py)

### 1.3 Biological priors currently supported in code

The current implementation includes two biology-aware extensions beyond a structure-only model:

- **Pathway-aware target encoding**
  - [`tools/prepare_target_data_from_chembl.py`](tools/prepare_target_data_from_chembl.py) builds drug-target mappings from a local ChEMBL SQLite database
  - [`tools/prepare_pathway_data.py`](tools/prepare_pathway_data.py) prepares a `PathwayManager` object from KEGG GMT data
  - [`src/models/target_tower_v3.py`](src/models/target_tower_v3.py) projects target multi-hot vectors into pathway space

- **Motif-aware structural encoding**
  - [`src/features/motif_extraction.py`](src/features/motif_extraction.py) extracts BRICS motifs from SMILES
  - [`tools/build_motif_vocabulary.py`](tools/build_motif_vocabulary.py) builds motif vocabularies and per-drug motif IDs
  - [`src/models/structural_tower_v3.py`](src/models/structural_tower_v3.py) fuses graph and motif branches

## 2. Repository Layout

```text
.
|-- configs/
|   |-- v3_supervised_align_inner_val_20.yaml
|   `-- ablations_v20/
|-- src/
|   |-- baselines/
|   |-- data/
|   |-- evaluation/
|   |-- features/
|   |-- models/
|   `-- training/
|-- synagent_platform/
|   |-- backend/
|   |-- frontend/
|   |-- literature/
|   `-- requirements-platform.txt
|-- tools/
|-- DATA.md
`-- LICENSE
```

### 2.1 Directory roles

- `configs/`: model/training configurations and ablation settings
- `src/training/`: main training loop, curriculum logic, loss functions, and dataset class
- `src/models/`: multimodal model components
- `src/features/`: feature construction for structure, pathways, motifs, and validation helpers
- `src/data/`: legacy preprocessing utilities and external-dataset preparation
- `src/evaluation/`: checkpoint evaluation and simple cross-validation entry points
- `src/baselines/`: traditional ML, DeepSynergy-style, and DeepDDS-style baselines
- `tools/`: active preprocessing utilities used by the current practical pipeline
- `synagent_platform/`: FastAPI backend, static frontend, LLM-assisted explanation layer

## 3. Data Provenance and Curation

This repository does **not** ship the full raw datasets or large derived artifacts. The authoritative data-provenance document is [`DATA.md`](DATA.md). At minimum, the current pipeline expects the following raw files under `data/raw/`:

- `summary_v_1_5.csv`
- `sample_info.csv`
- `OmicsExpressionProteinCodingGenesTPMLogp1.csv`

### 3.1 Public data sources referenced by the code

- **DrugComb**: combination screening records from `summary_v_1_5.csv`
- **DepMap**: cell-line expression matrix `OmicsExpressionProteinCodingGenesTPMLogp1.csv`
- **Sample metadata / cell-line mapping**: `sample_info.csv`
- **Optional ChEMBL SQLite database**: required for target mapping generation
- **Optional KEGG GMT file / API retrieval**: required for pathway-aware target encoding
- **Optional Hugging Face model download**: required when generating semantic embeddings with PubMedBERT

### 3.2 Active curation behavior in the current code

The practical preprocessing path begins with [`tools/prepare_clean_data.py`](tools/prepare_clean_data.py). That script currently:

- standardizes heterogeneous raw column names
- filters invalid `synergy_loewe` values
- preferentially keeps **ALMANAC** records if such records exist in the downloaded DrugComb file
- otherwise falls back to the top three studies by frequency
- clips the retained synergy range to `[-100, 100]`
- keeps only drugs showing sufficient activity magnitude (`abs(score) > 10` at the per-drug level)
- maps cell-line names to DepMap IDs
- aligns drug-combination rows with available expression profiles

As a result, the training set used by this repository is **not** a raw pass-through of the upstream DrugComb dump. If exact dataset reconstruction matters for a manuscript, this curation logic should be described explicitly in the Methods section and version-locked together with the raw source files.

## 4. Environment Setup

### 4.1 Python environment

The repository currently does **not** provide a single end-to-end training `requirements.txt` or `pyproject.toml`. For reproducible training, prepare a Python environment manually. A practical setup is:

```bash
conda create -n synagent python=3.10 -y
conda activate synagent
```

Then install:

- PyTorch matching your CUDA or CPU environment
- PyTorch Geometric matching your PyTorch build
- RDKit
- the scientific Python stack used throughout the repository

At minimum, the code imports the following packages during training or preprocessing:

- `torch`
- `torch_geometric`
- `rdkit`
- `pandas`
- `numpy`
- `scipy`
- `scikit-learn`
- `pyyaml`
- `tqdm`
- `pubchempy`
- `transformers`

For the deployment service, the repository already includes a platform-specific dependency file:

```bash
pip install -r synagent_platform/requirements-platform.txt
```

### 4.2 Recommended practice

- Install PyTorch and PyTorch Geometric using the official compatibility instructions for your platform.
- Install RDKit from a controlled source such as `conda-forge`.
- Always pass `--config` explicitly to training and evaluation scripts, because the default `configs/default.yaml` referenced by `train.py` is not part of this repository snapshot.

## 5. End-to-End Data Preparation Workflow

The codebase contains both older preprocessing modules under `src/data/` and the currently practical data-building scripts under `tools/`. For the current repository state, the recommended order is:

### 5.1 Step 1: build the cleaned internal dataset

```bash
python tools/prepare_clean_data.py
```

Primary outputs:

- `data/processed/synergy_data_clean.csv`
- `data/processed/cell_line_features.pkl`

### 5.2 Step 2: build SMILES map and legacy processed assets

```bash
python src/data/preprocess_data.py
```

Primary outputs:

- `data/processed/cleaned_data.csv`
- `data/processed/drug_smiles_map.pkl`
- `data/processed/train_cold_start.csv`
- `data/processed/test_cold_start.csv`
- `data/processed/kfold_splits.pkl`

This step is still useful even though the active split materialization now lives in `tools/`, because downstream training expects `drug_smiles_map.pkl`.

### 5.3 Step 3: generate semantic drug embeddings

```bash
python tools/extract_local_embeddings.py
```

Primary output:

- `data/processed/semantic_embeddings.pkl`

By default, this script uses `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext` and therefore requires local access to Hugging Face model downloads on first run.

### 5.4 Step 4: prepare target and pathway artifacts for the full model

```bash
python tools/prepare_target_data_from_chembl.py --chembl_db /path/to/chembl_xx.db
python tools/prepare_pathway_data.py
```

Primary outputs:

- `data/processed/drug_targets.pkl`
- `data/processed/pathway_manager.pkl`

### 5.5 Step 5: prepare motif vocabulary

```bash
python tools/build_motif_vocabulary.py
```

Primary outputs:

- `data/processed/motif_vocab.pkl`
- `data/processed/drug_motif_ids.pkl`

### 5.6 Step 6: materialize reproducible splits

For 10-fold experiments:

```bash
python tools/create_kfold_splits.py --mode cold_start --k 10
python tools/create_kfold_splits.py --mode random --k 10
```

Primary outputs:

- `data/processed/kfold/cold_start/fold_*/train_cold_start.csv`
- `data/processed/kfold/cold_start/fold_*/test_cold_start.csv`
- `data/processed/kfold/random/fold_*/train_cold_start.csv`
- `data/processed/kfold/random/fold_*/test_cold_start.csv`

For final retraining or platform-facing deployment:

```bash
python tools/create_full_retrain_split.py --mode cold_start
python tools/create_full_retrain_split.py --mode random
```

Primary outputs:

- `data/processed/final_retrain/cold_start/train_cold_start.csv`
- `data/processed/final_retrain/cold_start/test_cold_start.csv`
- `data/processed/final_retrain/cold_start/full_retrain_all.csv`
- `data/processed/final_retrain/cold_start/split_meta.json`

## 6. Training the Main Model

The main training entry point is [`src/training/train.py`](src/training/train.py).

### 6.1 What the trainer actually does

The current training pipeline follows a clean inner/outer evaluation discipline:

1. read an **outer-train** CSV and an **outer-test** CSV
2. derive an **inner validation split** from the outer-train set
3. train on the inner-fit split
4. select the best checkpoint using inner validation
5. evaluate only once on the untouched outer-test split

This is important for reproducibility because the repository does **not** tune on the final outer-test set inside the main training script.

### 6.2 Example: final retraining style run

```bash
python src/training/train.py \
  --config configs/v3_supervised_align_inner_val_20.yaml \
  --train_file data/processed/final_retrain/cold_start/train_cold_start.csv \
  --test_file data/processed/final_retrain/cold_start/test_cold_start.csv \
  --output_dir results_final_retrain/cold_start/synagent-kg
```

### 6.3 Example: one fold of cold-start cross-validation

```bash
python src/training/train.py \
  --config configs/v3_supervised_align_inner_val_20.yaml \
  --train_file data/processed/kfold/cold_start/fold_0/train_cold_start.csv \
  --test_file data/processed/kfold/cold_start/fold_0/test_cold_start.csv \
  --output_dir results_cv/cold_start/synagent-kg/fold_0
```

### 6.4 Main configuration file

The provided research configuration [`configs/v3_supervised_align_inner_val_20.yaml`](configs/v3_supervised_align_inner_val_20.yaml) currently enables:

- `hidden_dim: 256`
- `num_structural_layers: 4`
- `num_heads: 8`
- `dropout: 0.25`
- `use_kg_augmentation: true`
- `use_motif_gnn: true`
- `split_mode: cold_start`
- `batch_size: 128`
- `num_epochs: 50`
- `scheduler_type: cosine_warmup`
- `reg_weight: 10.0`
- `cls_weight: 1.0`

Related ablations are provided in `configs/ablations_v20/`.

### 6.5 Output artifacts

Each training run writes to the selected output directory:

- `best_model.pt`
- `metrics.json`
- `predictions.csv`
- `_inner_split/fit_train.csv`
- `_inner_split/inner_val.csv`

`metrics.json` currently reports:

- `RMSE`
- `PCC`
- `AUC`
- `MSE`

## 7. Checkpoint Evaluation

The standalone evaluation entry point is [`src/evaluation/evaluate.py`](src/evaluation/evaluate.py).

Example:

```bash
python src/evaluation/evaluate.py \
  --checkpoint results_final_retrain/cold_start/synagent-kg/best_model.pt \
  --data data/processed/final_retrain/cold_start/test_cold_start.csv \
  --config configs/v3_supervised_align_inner_val_20.yaml
```

This script reconstructs the model from the dataset-derived dimensions and the provided config, then reports regression and classification metrics.

## 8. Baselines Included in the Repository

The repository is not limited to the main model. It also includes multiple comparators under [`src/baselines/`](src/baselines/):

- **Traditional ML baselines**
  - random forest
  - XGBoost
  - SVM
  - entry point: [`src/baselines/train_ml_baselines.py`](src/baselines/train_ml_baselines.py)

- **DeepSynergy-style MLP baseline**
  - entry point: [`src/baselines/train_chemicalx.py`](src/baselines/train_chemicalx.py)

- **DeepDDS-style graph baseline**
  - entry point: [`src/baselines/train_deepdds_pyg.py`](src/baselines/train_deepdds_pyg.py)

### 8.1 Prepare baseline features

```bash
python src/baselines/prepare_data.py --write_scaled_cell_features
```

This script builds:

- `data/processed/drug_ecfp_fingerprints.pkl`
- `data/processed/cell_line_features_scaled.pkl`

### 8.2 Example: traditional ML baseline

```bash
python src/baselines/train_ml_baselines.py \
  --train_file data/processed/kfold/cold_start/fold_0/train_cold_start.csv \
  --test_file data/processed/kfold/cold_start/fold_0/test_cold_start.csv \
  --output_dir results_baseline_ml/cold_start/fold_0 \
  --model all
```

### 8.3 External O'Neil evaluation utilities

The repository includes support for preparing and evaluating on an external O'Neil subset:

- data preparation: [`src/data/prepare_external_oneil.py`](src/data/prepare_external_oneil.py)
- ML evaluation: [`src/baselines/evaluate_ml_oneil_10fold.py`](src/baselines/evaluate_ml_oneil_10fold.py)
- DeepSynergy-style evaluation: [`src/baselines/evaluate_deepsynergy_oneil_10fold.py`](src/baselines/evaluate_deepsynergy_oneil_10fold.py)
- DeepDDS-style evaluation: [`src/baselines/evaluate_deepdds_oneil_10fold.py`](src/baselines/evaluate_deepdds_oneil_10fold.py)

## 9. Platform Inference Service

The repository contains a lightweight deployment stack under `synagent_platform/`.

### 9.1 Backend

The FastAPI app is defined in [`synagent_platform/backend/app.py`](synagent_platform/backend/app.py), with runtime configuration loaded from [`synagent_platform/backend/config.py`](synagent_platform/backend/config.py).

Core endpoints:

- `GET /api/health`
- `GET /api/meta`
- `POST /api/predict`

The service can optionally attach explanation text using an OpenAI-compatible LLM client and a structured literature evidence store.

### 9.2 Run the backend

Set environment variables explicitly rather than relying on the example defaults:

```bash
export SYNAGENT_PROJECT_ROOT=/absolute/path/to/this/repo
export SYNAGENT_FRONTEND_DIR=/absolute/path/to/this/repo/synagent_platform/frontend
export SYNAGENT_MODEL_CONFIG=/absolute/path/to/this/repo/configs/v3_supervised_align_inner_val_20.yaml
export SYNAGENT_MODEL_CHECKPOINT=/absolute/path/to/your/best_model.pt
export SYNAGENT_REFERENCE_DATA_CSV=/absolute/path/to/your/train_cold_start.csv
```

Then launch:

```bash
uvicorn synagent_platform.backend.app:app --host 0.0.0.0 --port 8080
```

### 9.3 Inference-time assets expected by the backend

The service expects the same modality assets used during training, including:

- `drug_smiles_map.pkl`
- `semantic_embeddings.pkl`
- `cell_line_features.pkl`
- `drug_targets.pkl`
- `drug_motif_ids.pkl`
- `motif_vocab.pkl`
- `pathway_manager.pkl`

If `explain=true` is requested, additional LLM and literature-evidence configuration is needed.

## 10. Reproducibility Notes

For manuscript-quality reuse, the following repository-specific details are important:

- The project contains both legacy preprocessing code and the currently practical `tools/` pipeline. Use the workflow documented in this README and in [`DATA.md`](DATA.md), not an ad hoc mixture of scripts.
- The current curated internal dataset is a filtered subset of the upstream DrugComb dump, not a direct raw export.
- The main model can operate with optional modalities, but the provided `v3` config is intended for the **full** pathway-aware and motif-aware version.
- Some preparation steps require internet access or external local resources:
  - PubChem queries for SMILES fallback
  - Hugging Face model downloads for semantic embeddings
  - ChEMBL SQLite database for target extraction
  - KEGG/GMT retrieval for pathway data
- The repository does not currently publish prebuilt large intermediate artifacts by default. This is expected and is consistent with the repository policy described in [`DATA.md`](DATA.md).

## 11. Limitations of the Current Repository Snapshot

This README reflects the code as currently versioned, but several practical limitations should be stated openly:

- there is no single lockfile for the full training environment
- training defaults should be treated cautiously and overridden explicitly by config/CLI arguments
- some scripts are clearly part of earlier pipeline iterations and coexist with newer tooling
- no benchmark table or manuscript citation metadata is bundled in the repository snapshot

These limitations do not prevent use of the code, but they should be acknowledged in any serious attempt at strict reproduction.

## 12. License

This repository is distributed under the Apache License 2.0. See [`LICENSE`](LICENSE) for the full text.
