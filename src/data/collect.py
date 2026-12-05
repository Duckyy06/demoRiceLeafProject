import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import (
    build_alias_map,
    load_classes_meta,
    load_config,
    normalize_folder_key,
    resolve_path,
    safe_read_csv,
)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _clear_stale_artifacts(cfg: dict) -> None:
    emb_dir = resolve_path(cfg.get("embedding", {}).get("output_dir", "embeddings"))
    res_dir = resolve_path(cfg.get("results", {}).get("output_dir", "results"))
    stale_files = [
        emb_dir / "image_embeddings.npy",
        emb_dir / "embedding_metadata.csv",
        res_dir / "suspicious_images.csv",
        res_dir / "review_history.csv",
        res_dir / "preprocess_errors.csv",
        res_dir / "evaluation" / "metrics_summary.json",
        res_dir / "evaluation" / "per_class_metrics.csv",
    ]
    for sf in stale_files:
        if sf.is_file():
            sf.unlink()


def index_inplace_dataset(config: dict | None = None) -> dict:
    """Quét trực tiếp các thư mục con của 10 lớp bệnh đặt ngay trong dataset/images/ mà không copy nhân bản file."""
    cfg = config or load_config()
    dataset_cfg = cfg.get("dataset", {})
    preprocess_cfg = cfg.get("preprocess", {})

    image_dir = resolve_path(dataset_cfg.get("image_dir", "dataset/images"))
    label_file = resolve_path(dataset_cfg.get("label_file", "dataset/metadata/labels.csv"))
    class_file = resolve_path(dataset_cfg.get("class_file", "dataset/metadata/classes.json"))
    min_res = int(preprocess_cfg.get("min_resolution", 128))

    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    classes_meta = load_classes_meta(class_file)
    alias_map = build_alias_map(classes_meta)
    label_file.parent.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    rows: list[dict] = []
    unmatched_folders: list[str] = []
    skipped_duplicates = 0
    skipped_corrupt = 0
    skipped_low_res = 0
    class_counts: dict[str, int] = {}
    next_id = 1

    subdirs = sorted([p for p in image_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    for folder in subdirs:
        norm_key = normalize_folder_key(folder.name)
        canonical_label = alias_map.get(norm_key)
        if not canonical_label:
            unmatched_folders.append(folder.name)
            continue

        files = sorted(
            [f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS],
            key=lambda p: p.as_posix().lower(),
        )
        for file_path in files:
            try:
                with Image.open(file_path) as img:
                    img.verify()
                with Image.open(file_path) as img:
                    width, height = img.size

                if width < min_res or height < min_res:
                    skipped_low_res += 1
                    continue

                digest = file_sha256(file_path)
                if digest in seen_hashes:
                    skipped_duplicates += 1
                    continue
                seen_hashes.add(digest)

                rel_posix = file_path.relative_to(image_dir).as_posix()
                rows.append({
                    "image_id": next_id,
                    "image_name": rel_posix,
                    "label": canonical_label,
                    "source": folder.name,
                    "verified": False,
                })
                class_counts[canonical_label] = class_counts.get(canonical_label, 0) + 1
                next_id += 1
            except Exception:
                skipped_corrupt += 1

    out_df = pd.DataFrame(
        rows,
        columns=["image_id", "image_name", "label", "source", "verified"],
    )

    # Nếu danh sách ảnh/nhãn thay đổi so với kho embedding hiện tại thì xóa cache cũ để tránh lệch chỉ mục
    emb_dir = resolve_path(cfg.get("embedding", {}).get("output_dir", "embeddings"))
    old_emb_meta = safe_read_csv(emb_dir / "embedding_metadata.csv")
    changed = True
    if not old_emb_meta.empty and {"image_name", "label"}.issubset(old_emb_meta.columns):
        if (
            list(old_emb_meta["image_name"].astype(str)) == list(out_df["image_name"].astype(str))
            and list(old_emb_meta["label"].astype(str)) == list(out_df["label"].astype(str))
        ):
            changed = False

    if changed:
        _clear_stale_artifacts(cfg)

    out_df.to_csv(label_file, index=False, encoding="utf-8")

    return {
        "indexed": len(rows),
        "total_images": len(rows),
        "skipped_duplicates": skipped_duplicates,
        "skipped_low_res": skipped_low_res,
        "skipped_corrupt": skipped_corrupt,
        "unmatched_folders": unmatched_folders,
        "class_counts": class_counts,
        "artifacts_reset": changed,
    }


def collect_dataset(
    source_dir: Path | str | None = None,
    mode: str = "replace",
    config: dict | None = None,
) -> dict:
    cfg = config or load_config()
    image_dir = resolve_path(cfg.get("dataset", {}).get("image_dir", "dataset/images"))

    if source_dir is None or Path(source_dir).expanduser().resolve() == image_dir.resolve():
        res = index_inplace_dataset(config=cfg)
        res["imported"] = res["indexed"]
        return res

    if mode not in {"replace", "append"}:
        raise ValueError(f"Invalid mode '{mode}'. Expected 'replace' or 'append'.")

    src_root = Path(source_dir).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_root}")

    dataset_cfg = cfg.get("dataset", {})
    label_file = resolve_path(dataset_cfg.get("label_file", "dataset/metadata/labels.csv"))
    class_file = resolve_path(dataset_cfg.get("class_file", "dataset/metadata/classes.json"))

    classes_meta = load_classes_meta(class_file)
    alias_map = build_alias_map(classes_meta)

    image_dir.mkdir(parents=True, exist_ok=True)
    label_file.parent.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    existing_rows: list[dict] = []
    next_id = 1

    if mode == "replace":
        for old_file in image_dir.iterdir():
            if old_file.is_file() and old_file.suffix.lower() in VALID_EXTENSIONS:
                old_file.unlink()
        _clear_stale_artifacts(cfg)
    else:
        existing_df = safe_read_csv(
            label_file,
            columns=["image_id", "image_name", "label", "source", "verified"],
        )
        if not existing_df.empty:
            existing_rows = existing_df.to_dict(orient="records")
            if "image_id" in existing_df.columns and existing_df["image_id"].notna().any():
                next_id = int(existing_df["image_id"].max()) + 1
            else:
                next_id = len(existing_rows) + 1
            for row in existing_rows:
                existing_img = image_dir / str(row.get("image_name", ""))
                if existing_img.is_file():
                    seen_hashes.add(file_sha256(existing_img))

    new_rows: list[dict] = []
    unmatched_folders: list[str] = []
    skipped_duplicates = 0
    skipped_corrupt = 0
    class_counts: dict[str, int] = {}

    subdirs = sorted([p for p in src_root.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    for folder in subdirs:
        norm_key = normalize_folder_key(folder.name)
        canonical_label = alias_map.get(norm_key)
        if not canonical_label:
            unmatched_folders.append(folder.name)
            continue

        files = sorted([f for f in folder.rglob("*") if f.is_file() and f.suffix.lower() in VALID_EXTENSIONS])
        for file_path in files:
            try:
                digest = file_sha256(file_path)
                if digest in seen_hashes:
                    skipped_duplicates += 1
                    continue

                with Image.open(file_path) as img:
                    rgb_img = img.convert("RGB")
                    out_name = f"RICE_{next_id:06d}.jpg"
                    out_path = image_dir / out_name
                    rgb_img.save(out_path, format="JPEG", quality=95)

                seen_hashes.add(digest)
                seen_hashes.add(file_sha256(out_path))

                new_rows.append({
                    "image_id": next_id,
                    "image_name": out_name,
                    "label": canonical_label,
                    "source": folder.name,
                    "verified": False,
                })
                class_counts[canonical_label] = class_counts.get(canonical_label, 0) + 1
                next_id += 1
            except Exception:
                skipped_corrupt += 1

    all_rows = existing_rows + new_rows
    out_df = pd.DataFrame(
        all_rows,
        columns=["image_id", "image_name", "label", "source", "verified"],
    )
    out_df.to_csv(label_file, index=False, encoding="utf-8")

    return {
        "imported": len(new_rows),
        "total_images": len(all_rows),
        "skipped_duplicates": skipped_duplicates,
        "skipped_corrupt": skipped_corrupt,
        "unmatched_folders": unmatched_folders,
        "class_counts": class_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Index 10-class RiceLeaf folders directly in dataset/images/ (or import from --source-dir)."
    )
    parser.add_argument(
        "--source-dir",
        default=None,
        help="Optional external path; omit to scan dataset/images/ directly in-place.",
    )
    parser.add_argument("--mode", choices=["replace", "append"], default="replace")
    args = parser.parse_args()

    if args.source_dir is None:
        summary = index_inplace_dataset()
        print("Indexed in-place images:", summary["indexed"])
        print("Skipped duplicates:", summary["skipped_duplicates"])
        print("Skipped low-resolution:", summary["skipped_low_res"])
        print("Skipped corrupt:", summary["skipped_corrupt"])
    else:
        summary = collect_dataset(args.source_dir, mode=args.mode)
        print("Imported images:", summary["imported"])
        print("Total images in dataset:", summary["total_images"])
        print("Skipped duplicates:", summary["skipped_duplicates"])
        print("Skipped corrupt:", summary["skipped_corrupt"])

    if summary["unmatched_folders"]:
        print("Unmatched folders skipped:", ", ".join(summary["unmatched_folders"]))
    print("Class counts:", summary["class_counts"])


if __name__ == "__main__":
    main()
