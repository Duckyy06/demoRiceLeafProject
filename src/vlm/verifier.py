import base64
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.embedding.similarity import diagnose_by_embedding
from src.utils.config import get_class_lookup, load_classes_meta, load_config

FORBIDDEN_TREATMENT_PATTERNS = [
    r"\bthuốc\b",
    r"\bphun\b",
    r"\bxịt\b",
    r"\bbón\b",
    r"\bphân\s+bón\b",
    r"\bphân\s+đạm\b",
    r"\bđạm\b",
    r"\bkali\b",
    r"\blân\b",
    r"\bhóa\s+chất\b",
    r"\bhoạt\s+chất\b",
    r"\bliều\s+lượng\b",
    r"\bkháng\s+sinh\b",
    r"\bđiều\s+trị\b",
    r"\bphòng\s+trừ\b",
    r"\bphòng\s+ngừa\b",
    r"\bcách\s+trị\b",
    r"\btrị\s+bệnh\b",
    r"\btiêu\s+hủy\b",
    r"\bcắt\s+tỉa\b",
    r"\bcanh\s+tác\b",
    r"\bkiểm\s+soát\b",
    r"\bbiện\s+pháp\s+xử\s+lý\b",
    r"\bkhuyến\s+cáo\b",
    r"\bpesticide\b",
    r"\bfungicide\b",
    r"\binsecticide\b",
    r"\bfertilizer\b",
]


def encode_image(image_source: Image.Image | Path | str) -> str:
    if isinstance(image_source, Image.Image):
        buf = io.BytesIO()
        image_source.convert("RGB").save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    with open(image_source, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_json(text: str) -> dict:
    cleaned = re.sub(r"```(?:json)?", "", str(text)).replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("VLM did not return valid JSON")
    return json.loads(cleaned[start : end + 1])


def sanitize_symptom_text(text: str, fallback_symptom_vi: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return fallback_symptom_vi

    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw) if s.strip()]
    safe_parts: list[str] = []
    for sentence in parts:
        lowered = sentence.lower()
        if any(re.search(pat, lowered) for pat in FORBIDDEN_TREATMENT_PATTERNS):
            continue
        safe_parts.append(sentence)

    joined = " ".join(safe_parts).strip()
    return joined if len(joined) >= 5 else fallback_symptom_vi


def _call_ollama_json(prompt: str, image_b64: str, vlm_config: dict) -> dict:
    url = str(vlm_config.get("base_url", "http://localhost:11434")).rstrip("/") + "/api/chat"
    payload = {
        "model": vlm_config.get("model", "qwen2.5vl:3b"),
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [image_b64],
            }
        ],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0,
            "num_predict": int(vlm_config.get("max_new_tokens", 512)),
        },
    }
    response = requests.post(
        url,
        json=payload,
        timeout=int(vlm_config.get("timeout", 180)),
    )
    response.raise_for_status()
    result = response.json()
    raw_text = result["message"]["content"]
    return extract_json(raw_text)


def verify_image(
    image_path: Path | str,
    current_label: str,
    class_names: list[str],
    classes_meta: list[dict] | None = None,
    config: dict | None = None,
) -> dict:
    cfg = config or load_config()
    vlm_config = cfg.get("vlm", {})
    image_data = encode_image(image_path)

    symptom_hint = ""
    if classes_meta:
        lookup = get_class_lookup(classes_meta)
        cur_meta = lookup.get(current_label)
        if cur_meta:
            symptom_hint = (
                f"\nExpected visual symptoms for '{current_label}' "
                f"({cur_meta.get('plant_part', 'Lá')}): {cur_meta.get('symptoms_vi', '')}\n"
            )

    prompt = f"""You are an assistant for rice plant disease dataset auditing (leaf, panicle neck, and sheath images).

Your task is to assess whether an existing dataset label is visually compatible with the image.

Allowed labels:
{class_names}

Current dataset label:
{current_label}
{symptom_hint}
Analyze:
1. Visible plant part and lesion/color characteristics.
2. Compatibility with the current label.
3. Most plausible allowed label if incompatible.
4. Whether the image is ambiguous or unclear.

Return ONLY JSON:
{{
  "current_label": "{current_label}",
  "predicted_label": "one allowed label or null",
  "label_compatible": true,
  "confidence": 0.0,
  "reason": "short objective visual explanation",
  "uncertain": false
}}

Rules:
- Never invent visible symptoms.
- Only use allowed labels.
- If visual evidence is insufficient, uncertain must be true.
"""

    parsed = _call_ollama_json(prompt, image_data, vlm_config)

    if parsed.get("predicted_label") not in class_names:
        parsed["predicted_label"] = None
        parsed["uncertain"] = True

    parsed["current_label"] = current_label

    try:
        confidence = float(parsed.get("confidence", 0.0))
    except (ValueError, TypeError):
        confidence = 0.0
    parsed["confidence"] = max(0.0, min(1.0, confidence))

    compatible = parsed.get("label_compatible")
    if not isinstance(compatible, bool):
        compatible = None
    parsed["label_compatible"] = compatible
    parsed["uncertain"] = bool(parsed.get("uncertain", False))

    return parsed


def diagnose_image_with_vlm(
    image: Image.Image | Path | str,
    top_candidates: list[dict],
    classes_meta: list[dict],
    config: dict | None = None,
) -> dict:
    cfg = config or load_config()
    vlm_config = cfg.get("vlm", {})
    image_b64 = encode_image(image)

    lookup = get_class_lookup(classes_meta)
    allowed_names = [str(c["name"]).strip() for c in classes_meta]

    # Always include Healthy in candidate context so healthy leaves are never forced into disease
    candidate_names = [str(c["label"]) for c in top_candidates]
    enriched_candidates = list(top_candidates)
    if "Healthy" in lookup and "Healthy" not in candidate_names:
        h_meta = lookup["Healthy"]
        enriched_candidates.append({
            "label": "Healthy",
            "name_vi": h_meta.get("name_vi", "Lá khỏe mạnh"),
            "plant_part": h_meta.get("plant_part", "Lá"),
            "symptoms_vi": h_meta.get("symptoms_vi", ""),
            "score": 0.0,
        })

    candidate_lines = []
    for c in enriched_candidates:
        candidate_lines.append(
            f"- {c['label']} ({c.get('name_vi', '')} | Bộ phận: {c.get('plant_part', 'Lá')}): "
            f"{c.get('symptoms_vi', '')}"
        )
    candidates_block = "\n".join(candidate_lines)

    prompt = f"""Bạn là trợ lý nhận diện triệu chứng bệnh trên cây lúa (lá lúa, cổ bông lúa, bẹ lá lúa).

Danh sách ứng viên hàng đầu từ đối chiếu hình ảnh tương đồng:
{candidates_block}

Tất cả các nhãn hợp lệ:
{allowed_names}

Nhiệm vụ:
1. Kiểm tra xem ảnh có thực sự chụp rõ lá lúa, cổ bông lúa hoặc bẹ lá lúa hay không (`is_valid_rice_image`). Nếu ảnh chụp vật thể khác, quá mờ hoặc không thấy cây lúa, đặt `is_valid_rice_image` = false.
2. Đối chiếu đặc điểm vết đốm, màu sắc và vị trí tổn thương trên ảnh với các ứng viên để chọn nhãn phù hợp nhất (`predicted_label`).
3. Viết `symptoms_observed_vi` bằng tiếng Việt tự nhiên, ngắn gọn (2-3 câu) chỉ mô tả các dấu hiệu hình thái nhìn thấy trực tiếp trên ảnh.

QUY TẮC BẮT BUỘC:
- TUYỆT ĐỐI KHÔNG đề cập thuốc bảo vệ thực vật, thuốc trừ sâu/nấm, phân bón, liều lượng hóa chất hay bất kỳ hướng dẫn điều trị/canh tác nào.
- Chỉ chọn `predicted_label` nằm trong danh sách nhãn hợp lệ hoặc null.

Chỉ trả về JSON:
{{
  "is_valid_rice_image": true,
  "predicted_label": "tên nhãn tiếng Anh hợp lệ hoặc null",
  "confidence": 0.0,
  "symptoms_observed_vi": "mô tả triệu chứng trực quan bằng tiếng Việt",
  "uncertain": false
}}
"""

    parsed = _call_ollama_json(prompt, image_b64, vlm_config)
    is_valid = parsed.get("is_valid_rice_image", True)
    if not isinstance(is_valid, bool):
        is_valid = True

    pred = parsed.get("predicted_label")
    if pred not in allowed_names:
        pred = None

    try:
        conf = float(parsed.get("confidence", 0.0))
    except (ValueError, TypeError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))

    return {
        "is_valid_rice_image": is_valid,
        "predicted_label": pred,
        "confidence": conf,
        "symptoms_observed_vi": str(parsed.get("symptoms_observed_vi") or "").strip(),
        "uncertain": bool(parsed.get("uncertain", pred is None)),
    }


def run_full_diagnosis(
    image: Image.Image,
    query_vec: np.ndarray,
    ref_embeddings: np.ndarray,
    ref_df: pd.DataFrame,
    classes_meta: list[dict],
    config: dict | None = None,
    use_vlm: bool = True,
) -> dict:
    cfg = config or load_config()
    diag_cfg = cfg.get("diagnosis", {})
    vlm_cfg = cfg.get("vlm", {})
    lookup = get_class_lookup(classes_meta)

    tier1 = diagnose_by_embedding(query_vec, ref_embeddings, ref_df, classes_meta, cfg)
    if tier1["out_of_distribution"]:
        return {
            "status": "out_of_distribution",
            "vlm_status": "skipped",
            "predicted_label": None,
            "name_vi": None,
            "plant_part": None,
            "confidence": 0.0,
            "max_similarity": tier1["max_similarity"],
            "symptoms_vi": "",
            "top_candidates": tier1["top_candidates"],
            "neighbors": tier1["neighbors"],
        }

    tier1_scores: dict[str, float] = dict(tier1["class_scores"])
    top_m = int(diag_cfg.get("top_m_candidates", 3))
    tier1_w = float(diag_cfg.get("tier1_weight", 0.55))
    vlm_w = float(diag_cfg.get("vlm_weight", 0.45))

    vlm_enabled = bool(use_vlm) and bool(vlm_cfg.get("enabled", True))
    final_scores = dict(tier1_scores)
    vlm_status = "disabled"
    observed_symptoms = ""
    pred_vlm_used: str | None = None

    if vlm_enabled:
        try:
            vlm_res = diagnose_image_with_vlm(
                image=image,
                top_candidates=tier1["top_candidates"],
                classes_meta=classes_meta,
                config=cfg,
            )
            if not vlm_res["is_valid_rice_image"] and vlm_res["confidence"] >= 0.6:
                return {
                    "status": "invalid_image",
                    "vlm_status": "used",
                    "predicted_label": None,
                    "name_vi": None,
                    "plant_part": None,
                    "confidence": vlm_res["confidence"],
                    "max_similarity": tier1["max_similarity"],
                    "symptoms_vi": "",
                    "top_candidates": tier1["top_candidates"],
                    "neighbors": tier1["neighbors"],
                }

            pred_vlm = vlm_res["predicted_label"]
            if pred_vlm and not vlm_res["uncertain"]:
                conf = vlm_res["confidence"]
                vlm_dist = {k: 0.0 for k in tier1_scores}
                vlm_dist[pred_vlm] = conf
                other_cands = [
                    c["label"] for c in tier1["top_candidates"] if c["label"] != pred_vlm
                ]
                rem = max(0.0, 1.0 - conf)
                if other_cands and rem > 0:
                    share = rem / len(other_cands)
                    for oc in other_cands:
                        vlm_dist[oc] = vlm_dist.get(oc, 0.0) + share

                blended = {
                    k: tier1_w * tier1_scores.get(k, 0.0) + vlm_w * vlm_dist.get(k, 0.0)
                    for k in set(tier1_scores) | set(vlm_dist)
                }
                tot = sum(blended.values())
                if tot > 0:
                    final_scores = {k: v / tot for k, v in blended.items()}
                observed_symptoms = vlm_res["symptoms_observed_vi"]
                pred_vlm_used = pred_vlm
                vlm_status = "used"
            else:
                vlm_status = "fallback"
        except Exception:
            vlm_status = "fallback"

    ranked = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)
    winner = ranked[0][0]
    winner_conf = float(ranked[0][1])
    winner_meta = lookup.get(winner, {})
    canonical_symptom = winner_meta.get(
        "symptoms_vi",
        "Chưa có mô tả triệu chứng chuẩn cho lớp này.",
    )

    if vlm_status == "used" and winner == pred_vlm_used and observed_symptoms:
        safe_symptoms = sanitize_symptom_text(observed_symptoms, canonical_symptom)
    else:
        safe_symptoms = canonical_symptom

    final_top_candidates = []
    for cls_name, sc in ranked[:top_m]:
        m = lookup.get(cls_name, {})
        final_top_candidates.append({
            "label": cls_name,
            "name_vi": m.get("name_vi", cls_name),
            "plant_part": m.get("plant_part", "Lá"),
            "symptoms_vi": m.get("symptoms_vi", ""),
            "score": float(sc),
        })

    return {
        "status": "ok",
        "vlm_status": vlm_status,
        "predicted_label": winner,
        "name_vi": winner_meta.get("name_vi", winner),
        "plant_part": winner_meta.get("plant_part", "Lá"),
        "confidence": winner_conf,
        "max_similarity": tier1["max_similarity"],
        "symptoms_vi": safe_symptoms,
        "top_candidates": final_top_candidates,
        "neighbors": tier1["neighbors"],
    }


if __name__ == "__main__":
    classes = load_classes_meta()
    names = [c["name"] for c in classes]
    test_image = ROOT / "dataset" / "images" / "RICE_000001.jpg"
    res = verify_image(test_image, "Healthy", names, classes_meta=classes)
    print(json.dumps(res, indent=2, ensure_ascii=False))
