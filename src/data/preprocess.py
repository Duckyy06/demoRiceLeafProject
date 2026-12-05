import hashlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import (
    load_classes_meta,
    load_config,
    resolve_path,
    safe_read_csv,
)


def get_hash(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha.update(chunk)
    return sha.hexdigest()


def validate_dataset(config: dict | None = None) -> pd.DataFrame:
    cfg = config or load_config()
    dataset_cfg = cfg.get("dataset", {})
    preprocess_cfg = cfg.get("preprocess", {})
    results_cfg = cfg.get("results", {})

    image_dir = resolve_path(dataset_cfg.get("image_dir", "dataset/images"))
    label_file = resolve_path(dataset_cfg.get("label_file", "dataset/metadata/labels.csv"))
    class_file = resolve_path(dataset_cfg.get("class_file", "dataset/metadata/classes.json"))
    output_dir = resolve_path(results_cfg.get("output_dir", "results"))
    output_dir.mkdir(parents=True, exist_ok=True)

    min_res = int(preprocess_cfg.get("min_resolution", 128))

    df = safe_read_csv(label_file, columns=["image_name", "label"])
    classes = load_classes_meta(class_file)
    valid_labels = {str(item["name"]).strip() for item in classes}

    errors: list[dict] = []
    hashes: dict[str, str] = {}

    for _, row in df.iterrows():
        img_name = str(row.get("image_name", "")).strip()
        label = str(row.get("label", "")).strip()
        path = image_dir / img_name

        if not img_name or not path.is_file():
            errors.append({"image_name": img_name, "error": "File not found"})
            continue

        if label not in valid_labels:
            errors.append({"image_name": img_name, "error": f"Invalid label: {label}"})
            continue

        try:
            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                width, height = img.size

            if width < min_res or height < min_res:
                errors.append({
                    "image_name": img_name,
                    "error": f"Image resolution too small ({width}x{height} < {min_res})",
                })
                continue

            digest = get_hash(path)
            if digest in hashes:
                errors.append({
                    "image_name": img_name,
                    "error": f"Duplicate of {hashes[digest]}",
                })
            else:
                hashes[digest] = img_name

        except Exception as e:
            errors.append({"image_name": img_name, "error": str(e)})

    error_df = pd.DataFrame(errors, columns=["image_name", "error"])
    error_df.to_csv(output_dir / "preprocess_errors.csv", index=False, encoding="utf-8")

    print("Total images:", len(df))
    print("Errors:", len(errors))
    print("Valid unique images:", len(hashes))

    return error_df


if __name__ == "__main__":
    validate_dataset()
