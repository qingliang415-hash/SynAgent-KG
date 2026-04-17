import numpy as np
import pandas as pd


def _ndcg_at_k(rels: np.ndarray, k: int) -> float:
    k = min(k, len(rels))
    if k == 0:
        return np.nan

    gains = (2**rels[:k] - 1) / np.log2(np.arange(2, k + 2))
    dcg = gains.sum()

    ideal = np.sort(rels)[::-1]
    ideal_gains = (2**ideal[:k] - 1) / np.log2(np.arange(2, k + 2))
    idcg = ideal_gains.sum()

    return float(dcg / idcg) if idcg > 0 else 0.0


def _build_pair_key(df: pd.DataFrame) -> pd.Series:
    return df.apply(
        lambda r: "||".join(sorted([str(r["drug1"]), str(r["drug2"])])),
        axis=1
    )


def compute_topk_by_cellline(
    df: pd.DataFrame,
    score_col: str,
    y_col: str = "y_true_raw",
    threshold: float = 0.0,
    ks=(10, 50, 100),
    fracs=(0.01, 0.05),
    dedup_pair: bool = True,
) -> dict:
    d = df.copy()

    required_cols = {score_col, y_col, "cell_line_id"}
    missing_cols = required_cols - set(d.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns for top-k: {sorted(missing_cols)}")


    d["label"] = (pd.to_numeric(d[y_col], errors="coerce") >= threshold).astype(int)


    if dedup_pair and {"drug1", "drug2", "cell_line_id"}.issubset(d.columns):
        d["pair_key"] = _build_pair_key(d)

        d = d.groupby(["pair_key", "cell_line_id"], as_index=False).agg(
            {
                "drug1": "first",
                "drug2": "first",
                y_col: "mean",
                score_col: "mean",
            }
        )


        d["label"] = (pd.to_numeric(d[y_col], errors="coerce") >= threshold).astype(int)

    global_base_pos_rate = float(d["label"].mean()) if len(d) > 0 else np.nan

    per_cell = []
    for cell, g in d.groupby("cell_line_id"):
        g = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        rels = g["label"].to_numpy(dtype=int)

        if len(rels) == 0:
            continue

        cell_base_pos_rate = float(rels.mean())

        row = {
            "cell_line_id": cell,
            "n": int(len(g)),
            "base_pos_rate": cell_base_pos_rate,
        }

        for k in ks:
            kk = min(k, len(rels))
            row[f"Precision@{k}"] = float(rels[:kk].mean()) if kk > 0 else np.nan
            row[f"NDCG@{k}"] = _ndcg_at_k(rels, kk) if kk > 0 else np.nan

        for p in fracs:
            topn = max(1, int(np.ceil(len(rels) * p)))
            top_pos_rate = float(rels[:topn].mean())


            if cell_base_pos_rate > 0:
                row[f"EF@{int(p * 100)}%"] = float(top_pos_rate / cell_base_pos_rate)
            else:
                row[f"EF@{int(p * 100)}%"] = np.nan

        per_cell.append(row)

    per_cell_df = pd.DataFrame(per_cell)

    summary = {}
    if not per_cell_df.empty:
        for col in per_cell_df.columns:
            if col in ("cell_line_id", "n", "base_pos_rate"):
                continue
            vals = per_cell_df[col].dropna().to_numpy()
            if len(vals) == 0:
                continue
            summary[col] = (float(vals.mean()), float(vals.std(ddof=0)))

    return {
        "global_base_pos_rate": global_base_pos_rate,
        "per_cell": per_cell_df,
        "summary": summary,
    }
