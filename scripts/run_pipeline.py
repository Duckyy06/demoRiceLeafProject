import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.fusion import combine_results
from src.detection.knn_detector import detect_knn
from src.detection.prototype_detector import build_prototypes, detect_prototype
from src.utils.config import load_classes_meta, load_config, resolve_path, safe_read_csv
from src.vlm.verifier import verify_image


def run_audit_pipeline(
    use_vlm: bool | None = None,
    config: dict | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    cfg = config or load_config()
    emb_dir = resolve_path(cfg.get("embedding", {}).get("output_dir", "embeddings"))
    embeddings_path = emb_dir / "image_embeddings.npy"
    metadata_path = emb_dir / "embedding_metadata.csv"

    if not embeddings_path.is_file():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    embeddings = np.load(embeddings_path)
    df = safe_read_csv(metadata_path)
    if len(df) != len(embeddings):
        raise ValueError(
            f"Mismatch between embeddings ({len(embeddings)}) and metadata rows ({len(df)})"
        )

    for col in ("label", "image_name"):
        if col not in df.columns:
            raise KeyError(f"Missing required column '{col}' in {metadata_path}")

    labels = df["label"].astype(str).to_numpy()
    image_names = df["image_name"].astype(str).to_numpy()
    print("Total images:", len(image_names))

    if len(image_names) < 2:
        print("Dataset needs at least 2 images to run audit pipeline.")
        return pd.DataFrame()

    unique_labels, label_counts = np.unique(labels, return_counts=True)
    singleton_classes = [str(u) for u, cnt in zip(unique_labels, label_counts) if cnt < 2]
    if singleton_classes:
        print(
            "Warning: classes with < 2 images detected (KNN agreement will be 0 for them):",
            ", ".join(singleton_classes),
        )

    detection_cfg = cfg.get("detection", {})
    fusion_cfg = cfg.get("fusion", {})
    knn_k = int(detection_cfg.get("knn_neighbors", 10))
    vlm_top_percent = float(detection_cfg.get("vlm_top_percent", 20))

    print("Running KNN...")
    knn_results = detect_knn(embeddings, labels, image_names, k=knn_k)

    print("Running Prototype...")
    prototypes = build_prototypes(embeddings, labels)
    prototype_results = detect_prototype(embeddings, labels, prototypes, image_names)

    initial = combine_results(
        knn_results,
        prototype_results,
        fusion_cfg=fusion_cfg,
        detection_cfg=detection_cfg,
    )
    if "final_score" in initial.columns:
        initial = initial.sort_values("final_score", ascending=False)

    candidate_count = max(1, int(len(initial) * vlm_top_percent / 100.0))
    vlm_max = detection_cfg.get("vlm_max_candidates")
    if vlm_max is not None:
        candidate_count = min(candidate_count, int(vlm_max))
    candidate_count = min(candidate_count, len(initial))
    candidates = initial.head(candidate_count)

    dataset_cfg = cfg.get("dataset", {})
    classes_meta = load_classes_meta(dataset_cfg.get("class_file", "dataset/metadata/classes.json"))
    class_names = [str(item["name"]).strip() for item in classes_meta]
    image_dir = resolve_path(dataset_cfg.get("image_dir", "dataset/images"))

    vlm_cfg = cfg.get("vlm", {})
    vlm_enabled = bool(vlm_cfg.get("enabled", False)) if use_vlm is None else bool(use_vlm)
    vlm_results: list[dict] = []

    if vlm_enabled:
        print(f"Running local VLM on {len(candidates)} candidates...")
        total_cand = len(candidates)
        for idx_num, (_, row) in enumerate(candidates.iterrows(), start=1):
            image_name = str(row["image_name"])
            current_label = str(row.get("current_label", row.get("label", "")))
            image_path = image_dir / image_name

            try:
                result = verify_image(
                    image_path,
                    current_label,
                    class_names,
                    classes_meta=classes_meta,
                    config=cfg,
                )
                if not isinstance(result, dict):
                    result = {"raw_result": result}
                result["image_name"] = image_name
                vlm_results.append(result)
                print("Verified:", image_name)
            except Exception as e:
                print("VLM error:", image_name, str(e))

            if progress_callback is not None:
                progress_callback(idx_num, total_cand)
    else:
        print("VLM disabled.")

    final_df = combine_results(
        knn_results,
        prototype_results,
        vlm_results,
        fusion_cfg=fusion_cfg,
        detection_cfg=detection_cfg,
    )
    if "final_score" in final_df.columns:
        final_df = final_df.sort_values("final_score", ascending=False)

    output_dir = resolve_path(cfg.get("results", {}).get("output_dir", "results"))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "suspicious_images.csv"
    final_df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print("\nPipeline completed!")
    print("Saved results to:", output_csv)
    if "status" in final_df.columns:
        print(final_df["status"].value_counts(dropna=False))

    return final_df


def main() -> pd.DataFrame:
    return run_audit_pipeline()


if __name__ == "__main__":
    main()
