import numpy as np
import pandas as pd


def calculate_final_score(
    row: pd.Series,
    knn_weight: float = 0.40,
    prototype_weight: float = 0.30,
    vlm_weight: float = 0.30,
) -> float:
    scores = [
        (row.get("knn_score"), knn_weight),
        (row.get("prototype_score"), prototype_weight),
        (row.get("vlm_score"), vlm_weight),
    ]

    numerator = 0.0
    denominator = 0.0

    for score, weight in scores:
        if pd.notna(score):
            numerator += float(score) * float(weight)
            denominator += float(weight)

    if denominator == 0:
        return np.nan

    return numerator / denominator


def combine_results(
    knn_results: list[dict],
    prototype_results: list[dict],
    vlm_results: list[dict] | None = None,
    fusion_cfg: dict | None = None,
    detection_cfg: dict | None = None,
) -> pd.DataFrame:
    f_cfg = fusion_cfg or {}
    d_cfg = detection_cfg or {}

    knn_weight = float(f_cfg.get("knn_weight", 0.40))
    prototype_weight = float(f_cfg.get("prototype_weight", 0.30))
    vlm_weight = float(f_cfg.get("vlm_weight", 0.30))
    suspicious_threshold = float(d_cfg.get("suspicious_threshold", 0.60))
    review_threshold = float(d_cfg.get("review_threshold", 0.40))

    knn_df = pd.DataFrame(knn_results)
    proto_df = pd.DataFrame(prototype_results)

    df = knn_df.merge(
        proto_df,
        on=["image_name", "current_label"],
    )

    if vlm_results is None:
        vlm_results = []

    vlm_df = pd.DataFrame(vlm_results)
    if len(vlm_df) > 0:
        if "current_label" in vlm_df.columns:
            vlm_df = vlm_df.drop(columns=["current_label"])

        df = df.merge(
            vlm_df,
            on="image_name",
            how="left",
        )

        def get_vlm_score(row: pd.Series) -> float:
            uncertain_val = row.get("uncertain", True)
            if pd.isna(uncertain_val) or bool(uncertain_val):
                return np.nan
            if row.get("label_compatible") is False:
                return float(row.get("confidence", 0.0))
            return 0.0

        df["vlm_score"] = df.apply(get_vlm_score, axis=1)
    else:
        df["vlm_score"] = np.nan
        df["predicted_label"] = None
        df["reason"] = None
        df["confidence"] = np.nan
        df["uncertain"] = True

    df["final_score"] = df.apply(
        calculate_final_score,
        axis=1,
        knn_weight=knn_weight,
        prototype_weight=prototype_weight,
        vlm_weight=vlm_weight,
    )

    def classify(score: float) -> str:
        if pd.isna(score):
            return "Needs Review"
        if score >= suspicious_threshold:
            return "Suspicious"
        if score >= review_threshold:
            return "Needs Review"
        return "Normal"

    df["status"] = df["final_score"].apply(classify)
    return df
