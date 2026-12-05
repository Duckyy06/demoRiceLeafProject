import json
import re
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]

HISTORY_COLUMNS = [
    "image_name",
    "old_label",
    "new_label",
    "decision",
    "reason",
    "review_time",
]


def resolve_path(raw_path: str | Path, root: Path | None = None) -> Path:
    base = root or ROOT
    p = Path(raw_path)
    return p if p.is_absolute() else (base / p)


def load_config(config_path: Path | str | None = None) -> dict:
    path = resolve_path(config_path) if config_path else (ROOT / "config.yaml")
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def safe_read_csv(
    file_path: Path | str,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    path = resolve_path(file_path)
    if not path.is_file() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns or [])
    try:
        df = pd.read_csv(path)
        if df.empty and columns:
            return pd.DataFrame(columns=columns)
        return df
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=columns or [])


def load_classes_meta(class_file: Path | str | None = None) -> list[dict]:
    if class_file is None:
        cfg = load_config()
        raw = cfg.get("dataset", {}).get("class_file", "dataset/metadata/classes.json")
        path = resolve_path(raw)
    else:
        path = resolve_path(class_file)

    if not path.is_file():
        return []

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and isinstance(data.get("classes"), list):
        return [item for item in data["classes"] if isinstance(item, dict) and item.get("name")]
    return []


def get_class_lookup(classes_meta: list[dict]) -> dict[str, dict]:
    return {str(item["name"]).strip(): item for item in classes_meta if item.get("name")}


def normalize_folder_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def build_alias_map(classes_meta: list[dict]) -> dict[str, str]:
    alias_map: dict[str, str] = {}
    for item in classes_meta:
        canonical = str(item["name"]).strip()
        alias_map[normalize_folder_key(canonical)] = canonical
        for alias in item.get("aliases", []):
            key = normalize_folder_key(alias)
            if key:
                alias_map[key] = canonical
    return alias_map


def get_effective_metadata(
    metadata_df: pd.DataFrame,
    review_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    if metadata_df is None or metadata_df.empty:
        cols = list(metadata_df.columns) if metadata_df is not None else ["image_name", "label"]
        if "embedding_index" not in cols:
            cols.append("embedding_index")
        return pd.DataFrame(columns=cols)

    eff = metadata_df.reset_index(drop=True).copy()
    eff["embedding_index"] = eff.index.astype(int)

    required_cols = {"image_name", "new_label", "decision"}
    if review_df is None or review_df.empty or not required_cols.issubset(review_df.columns):
        return eff

    rev = review_df.copy()
    if "review_time" in rev.columns:
        rev = rev.sort_values("review_time")
    rev["_img_key"] = rev["image_name"].astype(str).str.strip().str.lower()
    latest = rev.drop_duplicates("_img_key", keep="last")

    eff["_img_key"] = eff["image_name"].astype(str).str.strip().str.lower()
    merged = eff.merge(
        latest[["_img_key", "new_label", "decision"]],
        on="_img_key",
        how="left",
    )

    change_mask = (merged["decision"] == "Change label") & merged["new_label"].notna() & (
        merged["new_label"].astype(str).str.strip() != ""
    )
    merged.loc[change_mask, "label"] = merged.loc[change_mask, "new_label"]

    exclude_mask = merged["decision"] == "Exclude image"
    cleaned = (
        merged.loc[~exclude_mask]
        .drop(columns=["_img_key", "new_label", "decision"])
        .reset_index(drop=True)
    )
    return cleaned
