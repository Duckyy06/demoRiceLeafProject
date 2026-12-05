import hashlib
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import load_classes_meta, load_config, resolve_path, safe_read_csv


class RiceLeafDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, image_dir: Path, transform):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        image_path = self.image_dir / str(row["image_name"])
        with Image.open(image_path) as img:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
        tensor = self.transform(rgb_img)
        return tensor, index


def load_clip_model(config: dict | None = None) -> tuple[object, object, str]:
    cfg = config or load_config()
    emb_cfg = cfg.get("embedding", {})
    model_name = emb_cfg.get("model_name", "ViT-B-32")
    pretrained = emb_cfg.get("pretrained", "laion2b_s34b_b79k")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
    )
    model = model.to(device)
    model.eval()
    return model, preprocess, device


def encode_pil_image(
    image: Image.Image,
    model: object,
    preprocess: object,
    device: str,
) -> np.ndarray:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    tensor = preprocess(rgb).unsqueeze(0).to(device)

    with torch.inference_mode():
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device == "cuda"),
        ):
            features = model.encode_image(tensor)
        features = features.float()
        features = torch.nn.functional.normalize(features, dim=-1)

    return features.squeeze(0).cpu().numpy().astype(np.float32)


def extract_all_embeddings(
    config: dict | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    cfg = config or load_config()
    dataset_cfg = cfg.get("dataset", {})
    emb_cfg = cfg.get("embedding", {})

    csv_path = resolve_path(dataset_cfg.get("label_file", "dataset/metadata/labels.csv"))
    image_dir = resolve_path(dataset_cfg.get("image_dir", "dataset/images"))
    class_file = resolve_path(dataset_cfg.get("class_file", "dataset/metadata/classes.json"))
    output_dir = resolve_path(emb_cfg.get("output_dir", "embeddings"))
    output_dir.mkdir(parents=True, exist_ok=True)

    min_res = int(cfg.get("preprocess", {}).get("min_resolution", 128))
    classes_meta = load_classes_meta(class_file)
    valid_labels = {str(c["name"]).strip() for c in classes_meta}

    df = safe_read_csv(csv_path)
    if df.empty or "image_name" not in df.columns:
        raise ValueError(f"No valid records found in {csv_path}")

    valid_rows = []
    seen_hashes: set[str] = set()
    for _, row in df.iterrows():
        img_name = str(row["image_name"]).strip()
        lbl = str(row.get("label", "")).strip()
        img_path = image_dir / img_name
        if not img_name or not img_path.is_file():
            print(f"Warning: skipping missing image {img_path}")
            continue
        if valid_labels and lbl not in valid_labels:
            print(f"Warning: skipping invalid label '{lbl}' for {img_name}")
            continue
        try:
            with Image.open(img_path) as img:
                img.verify()
            with Image.open(img_path) as img:
                w, h = img.size
            if w < min_res or h < min_res:
                print(f"Warning: skipping low-resolution image {img_name} ({w}x{h} < {min_res})")
                continue
            sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
            if sha in seen_hashes:
                print(f"Warning: skipping duplicate image {img_name}")
                continue
            seen_hashes.add(sha)
            valid_rows.append(row)
        except Exception as exc:
            print(f"Warning: skipping unreadable image {img_path}: {exc}")

    if not valid_rows:
        raise ValueError("No valid readable images found to extract embeddings.")

    clean_df = pd.DataFrame(valid_rows).reset_index(drop=True)
    model, preprocess, device = load_clip_model(cfg)
    print("Device:", device)

    dataset = RiceLeafDataset(clean_df, image_dir, preprocess)
    loader = DataLoader(
        dataset,
        batch_size=int(emb_cfg.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(emb_cfg.get("num_workers", 0)),
    )

    all_embeddings: list[np.ndarray] = []
    processed = 0
    total = len(clean_df)

    with torch.inference_mode():
        for images, _indices in tqdm(loader):
            images = images.to(device)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device == "cuda"),
            ):
                features = model.encode_image(images)
            features = features.float()
            features = torch.nn.functional.normalize(features, dim=-1)
            batch_np = features.cpu().numpy().astype(np.float32)
            all_embeddings.append(batch_np)

            processed += len(batch_np)
            if progress_callback is not None:
                progress_callback(processed, total)

    embeddings = np.concatenate(all_embeddings, axis=0)
    np.save(output_dir / "image_embeddings.npy", embeddings)
    clean_df.to_csv(output_dir / "embedding_metadata.csv", index=False, encoding="utf-8")

    print("Embedding shape:", embeddings.shape)
    print("Saved successfully!")
    return embeddings, clean_df


if __name__ == "__main__":
    extract_all_embeddings()
