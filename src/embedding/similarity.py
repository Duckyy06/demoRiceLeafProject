import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.prototype_detector import build_prototypes
from src.utils.config import (
    HISTORY_COLUMNS,
    get_class_lookup,
    get_effective_metadata,
    load_config,
    resolve_path,
    safe_read_csv,
)


def load_clean_reference_index(
    config: dict | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    cfg = config or load_config()
    emb_dir = resolve_path(cfg.get("embedding", {}).get("output_dir", "embeddings"))
    res_dir = resolve_path(cfg.get("results", {}).get("output_dir", "results"))

    emb_path = emb_dir / "image_embeddings.npy"
    meta_path = emb_dir / "embedding_metadata.csv"
    hist_path = res_dir / "review_history.csv"

    if not emb_path.is_file() or not meta_path.is_file():
        return np.empty((0, 0), dtype=np.float32), pd.DataFrame(columns=["image_name", "label", "embedding_index"])

    embeddings = np.load(emb_path)
    meta_df = safe_read_csv(meta_path)
    if len(embeddings) != len(meta_df):
        raise ValueError(
            f"Mismatch between embeddings ({len(embeddings)}) and metadata rows ({len(meta_df)})"
        )

    review_df = safe_read_csv(hist_path, columns=HISTORY_COLUMNS)
    eff_df = get_effective_metadata(meta_df, review_df)
    if eff_df.empty:
        return np.empty((0, embeddings.shape[1]), dtype=np.float32), eff_df

    indices = eff_df["embedding_index"].to_numpy(dtype=int)
    clean_embeddings = embeddings[indices].astype(np.float32)
    norms = np.linalg.norm(clean_embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    clean_embeddings = clean_embeddings / norms
    return clean_embeddings, eff_df


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    total = np.sum(exps)
    if total <= 0:
        return np.ones_like(logits) / len(logits)
    return exps / total


def diagnose_by_embedding(
    query_vec: np.ndarray,
    ref_embeddings: np.ndarray,
    ref_df: pd.DataFrame,
    classes_meta: list[dict],
    config: dict | None = None,
) -> dict:
    if len(ref_embeddings) == 0 or ref_df.empty:
        raise ValueError("Reference embedding index is empty.")

    cfg = config or {}
    diag_cfg = cfg.get("diagnosis", {})
    top_k_neighbors = int(diag_cfg.get("top_k_neighbors", 5))
    knn_vote_k = int(diag_cfg.get("knn_vote_k", 15))
    top_m_candidates = int(diag_cfg.get("top_m_candidates", 3))
    min_sim_threshold = float(diag_cfg.get("min_similarity_threshold", 0.55))
    knn_w = float(diag_cfg.get("knn_weight", 0.55))
    proto_w = float(diag_cfg.get("prototype_weight", 0.45))
    temp = max(1e-4, float(diag_cfg.get("prototype_temperature", 0.07)))

    q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
    q_norm = float(np.linalg.norm(q))
    if q_norm > 0:
        q = q / q_norm

    sims = ref_embeddings @ q
    max_similarity = float(np.max(sims))
    out_of_distribution = max_similarity < min_sim_threshold

    class_lookup = get_class_lookup(classes_meta)
    canonical_names = [str(c["name"]).strip() for c in classes_meta]
    labels = ref_df["label"].astype(str).to_numpy()
    image_names = ref_df["image_name"].astype(str).to_numpy()

    sorted_idx = np.argsort(-sims)
    k_display = min(top_k_neighbors, len(sorted_idx))
    neighbors = []
    for idx in sorted_idx[:k_display]:
        lbl = str(labels[idx])
        meta = class_lookup.get(lbl, {})
        neighbors.append({
            "image_name": str(image_names[idx]),
            "label": lbl,
            "name_vi": meta.get("name_vi", lbl),
            "similarity": float(sims[idx]),
        })

    # 1. Weighted KNN voting
    k_vote = min(knn_vote_k, len(sorted_idx))
    vote_idx = sorted_idx[:k_vote]
    vote_weights = np.maximum(sims[vote_idx], 0.0) ** 2
    knn_probs: dict[str, float] = {name: 0.0 for name in canonical_names}
    total_vote_w = float(np.sum(vote_weights))
    if total_vote_w > 0:
        for idx, w in zip(vote_idx, vote_weights):
            lbl = str(labels[idx])
            knn_probs[lbl] = knn_probs.get(lbl, 0.0) + float(w) / total_vote_w
    else:
        for idx in vote_idx:
            lbl = str(labels[idx])
            knn_probs[lbl] = knn_probs.get(lbl, 0.0) + 1.0 / len(vote_idx)

    # 2. Temperature-scaled Prototype softmax over present classes
    prototypes = build_prototypes(ref_embeddings, labels)
    present_classes = list(prototypes.keys())
    proto_matrix = np.stack([prototypes[c] for c in present_classes], axis=0)
    proto_sims = proto_matrix @ q
    present_probs = _softmax(proto_sims / temp)
    proto_probs: dict[str, float] = {name: 0.0 for name in canonical_names}
    for cls_name, p_val in zip(present_classes, present_probs):
        proto_probs[str(cls_name)] = float(p_val)

    # 3. Combined Tier 1 probability distribution
    all_keys = list(dict.fromkeys(canonical_names + list(present_classes)))
    raw_combined = {
        c: knn_w * knn_probs.get(c, 0.0) + proto_w * proto_probs.get(c, 0.0)
        for c in all_keys
    }
    total_combined = sum(raw_combined.values())
    if total_combined > 0:
        class_scores = {c: val / total_combined for c, val in raw_combined.items()}
    else:
        class_scores = raw_combined

    ranked = sorted(class_scores.items(), key=lambda kv: kv[1], reverse=True)
    top_candidates = []
    for cls_name, score in ranked[:top_m_candidates]:
        meta = class_lookup.get(cls_name, {})
        top_candidates.append({
            "label": cls_name,
            "name_vi": meta.get("name_vi", cls_name),
            "plant_part": meta.get("plant_part", "Lá"),
            "symptoms_vi": meta.get("symptoms_vi", ""),
            "score": float(score),
        })

    predicted_label = ranked[0][0] if ranked else None
    confidence = float(ranked[0][1]) if ranked else 0.0

    return {
        "max_similarity": max_similarity,
        "out_of_distribution": out_of_distribution,
        "neighbors": neighbors,
        "class_scores": class_scores,
        "top_candidates": top_candidates,
        "predicted_label": predicted_label,
        "confidence": confidence,
    }
