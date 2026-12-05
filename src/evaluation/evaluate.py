import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.config import (
    HISTORY_COLUMNS,
    get_effective_metadata,
    load_classes_meta,
    load_config,
    resolve_path,
    safe_read_csv,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    total = np.sum(exps)
    if total <= 0:
        return np.ones_like(logits) / len(logits)
    return exps / total


def evaluate_loocv(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: list[str] | None = None,
    knn_weight: float = 0.55,
    prototype_weight: float = 0.45,
    k_vote: int = 15,
    temperature: float = 0.07,
) -> tuple[dict, pd.DataFrame]:
    n = len(embeddings)
    if n < 2:
        raise ValueError("At least 2 samples are required for Leave-One-Out evaluation.")

    normed = embeddings.astype(np.float32)
    norms = np.linalg.norm(normed, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed = normed / norms

    str_labels = np.asarray([str(x) for x in labels])
    unique_labels = sorted(set(str_labels))
    eval_classes = class_names if class_names else unique_labels

    # Precompute class sums and counts for O(1) leave-one-out prototype update
    class_sums = {c: normed[str_labels == c].sum(axis=0) for c in unique_labels}
    class_counts = {c: int(np.sum(str_labels == c)) for c in unique_labels}

    sim_matrix = normed @ normed.T
    preds: list[str] = []
    temp = max(1e-4, float(temperature))

    for i in range(n):
        q = normed[i]
        sims_i = sim_matrix[i].copy()
        sims_i[i] = -np.inf

        k_eff = min(k_vote, n - 1)
        top_idx = np.argsort(-sims_i)[:k_eff]
        weights = np.maximum(sims_i[top_idx], 0.0) ** 2
        w_sum = float(np.sum(weights))

        knn_probs: dict[str, float] = {c: 0.0 for c in unique_labels}
        if w_sum > 0:
            for idx, w in zip(top_idx, weights):
                lbl = str_labels[idx]
                knn_probs[lbl] = knn_probs.get(lbl, 0.0) + float(w) / w_sum
        else:
            for idx in top_idx:
                lbl = str_labels[idx]
                knn_probs[lbl] = knn_probs.get(lbl, 0.0) + 1.0 / len(top_idx)

        # Leave-one-out prototypes
        loo_classes = []
        loo_protos = []
        for c in unique_labels:
            cnt = class_counts[c]
            vec_sum = class_sums[c]
            if str_labels[i] == c:
                if cnt <= 1:
                    continue
                center = (vec_sum - q) / (cnt - 1)
            else:
                center = vec_sum / cnt
            c_norm = np.linalg.norm(center)
            if c_norm > 0:
                center = center / c_norm
            loo_classes.append(c)
            loo_protos.append(center)

        proto_probs: dict[str, float] = {c: 0.0 for c in unique_labels}
        if loo_protos:
            proto_mat = np.stack(loo_protos, axis=0)
            p_vals = _softmax((proto_mat @ q) / temp)
            for c_name, p_val in zip(loo_classes, p_vals):
                proto_probs[c_name] = float(p_val)

        combined = {
            c: knn_weight * knn_probs.get(c, 0.0) + prototype_weight * proto_probs.get(c, 0.0)
            for c in unique_labels
        }
        best_label = max(combined.items(), key=lambda kv: kv[1])[0]
        preds.append(best_label)

    y_pred = np.asarray(preds)
    acc = float(accuracy_score(str_labels, y_pred))

    prec, rec, f1, sup = precision_recall_fscore_support(
        str_labels,
        y_pred,
        labels=eval_classes,
        zero_division=0,
    )

    present_mask = sup > 0
    macro_f1 = float(np.mean(f1[present_mask])) if np.any(present_mask) else 0.0

    per_class_df = pd.DataFrame({
        "label": eval_classes,
        "support": sup.astype(int),
        "precision": np.round(prec.astype(float), 4),
        "recall": np.round(rec.astype(float), 4),
        "f1": np.round(f1.astype(float), 4),
    })

    summary = {
        "total_samples": int(n),
        "present_classes": int(np.sum(present_mask)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
    }
    return summary, per_class_df


def run_evaluation(config: dict | None = None) -> dict:
    cfg = config or load_config()
    emb_dir = resolve_path(cfg.get("embedding", {}).get("output_dir", "embeddings"))
    res_dir = resolve_path(cfg.get("results", {}).get("output_dir", "results"))
    eval_dir = res_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    diag_cfg = cfg.get("diagnosis", {})
    knn_w = float(diag_cfg.get("knn_weight", 0.55))
    proto_w = float(diag_cfg.get("prototype_weight", 0.45))
    k_vote = int(diag_cfg.get("knn_vote_k", 15))
    temp = float(diag_cfg.get("prototype_temperature", 0.07))

    emb_path = emb_dir / "image_embeddings.npy"
    meta_path = emb_dir / "embedding_metadata.csv"
    if not emb_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError("Embeddings not found. Run extract_all_embeddings first.")

    embeddings = np.load(emb_path)
    meta_df = safe_read_csv(meta_path)
    classes_meta = load_classes_meta(cfg.get("dataset", {}).get("class_file"))
    canonical_names = [str(c["name"]).strip() for c in classes_meta] or None

    raw_summary, raw_per_class = evaluate_loocv(
        embeddings,
        meta_df["label"].to_numpy(),
        class_names=canonical_names,
        knn_weight=knn_w,
        prototype_weight=proto_w,
        k_vote=k_vote,
        temperature=temp,
    )

    review_df = safe_read_csv(res_dir / "review_history.csv", columns=HISTORY_COLUMNS)
    eff_df = get_effective_metadata(meta_df, review_df)
    clean_emb = embeddings[eff_df["embedding_index"].to_numpy(dtype=int)]
    clean_summary, clean_per_class = evaluate_loocv(
        clean_emb,
        eff_df["label"].to_numpy(),
        class_names=canonical_names,
        knn_weight=knn_w,
        prototype_weight=proto_w,
        k_vote=k_vote,
        temperature=temp,
    )

    merged_per_class = clean_per_class.merge(
        raw_per_class[["label", "f1"]].rename(columns={"f1": "raw_f1"}),
        on="label",
        how="left",
    )
    merged_per_class.to_csv(eval_dir / "per_class_metrics.csv", index=False, encoding="utf-8")

    report = {
        "raw": raw_summary,
        "cleaned": clean_summary,
    }
    with open(eval_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


if __name__ == "__main__":
    result = run_evaluation()
    print(json.dumps(result, indent=2, ensure_ascii=False))
