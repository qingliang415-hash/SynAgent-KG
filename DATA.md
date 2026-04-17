# Data

This repository does not include large raw datasets or generated `.pkl` files. All required inputs can be rebuilt from public data sources plus the preprocessing scripts shipped in this repo.

## Raw data

Place the following files under `data/raw/`:

- `summary_v_1_5.csv`
- `sample_info.csv`
- `OmicsExpressionProteinCodingGenesTPMLogp1.csv`

### 1. Drug synergy data

All drug-combination records used in this project come from `summary_v_1_5.csv`.

Suggested download command:

```bash
mkdir -p data/init data/raw data/processed
wget -P ./data/init https://drugcomb.fimm.fi/jing/summary_v_1_5.csv
cp ./data/init/summary_v_1_5.csv ./data/raw/summary_v_1_5.csv
```

Although the download command uses `data/init/`, the current code reads the file from `data/raw/summary_v_1_5.csv`.

### 2. Cell-line expression data

`OmicsExpressionProteinCodingGenesTPMLogp1.csv` should be downloaded from the DepMap portal `All Data` page using the **25Q2** release:

- https://depmap.org/portal/data_page/?tab=allData

Then place it at:

```text
data/raw/OmicsExpressionProteinCodingGenesTPMLogp1.csv
```

### 3. Cell-line metadata

`sample_info.csv` should be downloaded from **Figshare** using the following direct link:

- https://ndownloader.figshare.com/files/35020903

Then place it at:

```text
data/raw/sample_info.csv
```

## Rebuild order

Run the preprocessing steps in the following order:

```bash
python tools/prepare_clean_data.py
python src/data/preprocess_data.py
python tools/create_kfold_splits.py --mode cold_start --k 10
```

## Main generated files

`tools/prepare_clean_data.py` generates:

- `data/processed/synergy_data_clean.csv`
- `data/processed/cell_line_features.pkl`

`src/data/preprocess_data.py` generates:

- `data/processed/drug_smiles_map.pkl`
- `data/processed/cleaned_data.csv`
- `data/processed/train_cold_start.csv`
- `data/processed/test_cold_start.csv`
- `data/processed/kfold_splits.pkl`

`tools/create_kfold_splits.py` generates fold-wise files such as:

- `data/processed/kfold/cold_start/fold_0/train_cold_start.csv`
- `data/processed/kfold/cold_start/fold_0/test_cold_start.csv`

## What is actually used

The current training and baseline code uses a mixed pipeline rather than a single preprocessing branch.

The most important runtime files are:

- `data/processed/train_cold_start.csv`
- `data/processed/test_cold_start.csv`
- `data/processed/drug_smiles_map.pkl`
- `data/processed/cell_line_features.pkl`

So `tools/` alone is **not** sufficient for the full active pipeline: `src/data/preprocess_data.py` is also required.

## Repository policy

It is normal that this Git repository does not include large generated `.pkl` files, fold directories, or other derived intermediates, as long as:

- raw data sources are documented
- preprocessing scripts are provided
- regeneration order is explicit

This file serves that purpose.
