from datetime import datetime
import json
from pathlib import Path
import sys

import pandas as pd
from PIL import Image, ImageOps
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_pipeline import run_audit_pipeline
from src.data.collect import index_inplace_dataset
from src.data.preprocess import validate_dataset
from src.embedding.extract import encode_pil_image, extract_all_embeddings, load_clip_model
from src.embedding.similarity import load_clean_reference_index
from src.evaluation.evaluate import run_evaluation
from src.utils.config import (
    HISTORY_COLUMNS,
    get_class_lookup,
    load_classes_meta,
    load_config,
    resolve_path,
    safe_read_csv,
)
from src.vlm.verifier import run_full_diagnosis


def format_confidence_badge(score: float) -> str:
    val = float(score)
    pct = round(val * 100, 1)
    if val >= 0.75:
        return f"🟢 Độ tin cậy Cao ({pct}%)"
    if val >= 0.50:
        return f"🟡 Độ tin cậy Trung bình ({pct}%)"
    return f"🟠 Cần đối chiếu kỹ ({pct}%)"


def build_export_dataframe(
    source_df: pd.DataFrame,
    review_df: pd.DataFrame | None,
) -> pd.DataFrame:
    if source_df is None or source_df.empty:
        return pd.DataFrame(columns=["image_id", "image_name", "label", "review_status"])

    base = source_df.copy()
    required_cols = {"image_name", "new_label", "decision"}
    if review_df is None or review_df.empty or not required_cols.issubset(review_df.columns):
        base["review_status"] = "Not reviewed"
        return base

    rev = review_df.copy()
    if "review_time" in rev.columns:
        rev = rev.sort_values("review_time")
    rev["_img_key"] = rev["image_name"].astype(str).str.strip().str.lower()
    latest = rev.drop_duplicates("_img_key", keep="last")

    base["_img_key"] = base["image_name"].astype(str).str.strip().str.lower()
    merged = base.merge(
        latest[["_img_key", "new_label", "decision"]],
        on="_img_key",
        how="left",
    )

    change_mask = (merged["decision"] == "Change label") & merged["new_label"].notna() & (
        merged["new_label"].astype(str).str.strip() != ""
    )
    merged.loc[change_mask, "label"] = merged.loc[change_mask, "new_label"]

    exclude_mask = merged["decision"] == "Exclude image"
    cleaned = merged.loc[~exclude_mask].copy()
    cleaned["review_status"] = cleaned["decision"].fillna("Not reviewed")
    return cleaned.drop(columns=["_img_key", "new_label", "decision"]).reset_index(drop=True)


def save_review(
    history_file: Path,
    image_name: str,
    old_label: str,
    new_label: str,
    decision: str,
    reason: str,
) -> None:
    history_file.parent.mkdir(parents=True, exist_ok=True)
    record = pd.DataFrame([{
        "image_name": image_name,
        "old_label": old_label,
        "new_label": new_label,
        "decision": decision,
        "reason": reason,
        "review_time": datetime.now().isoformat(),
    }])
    old = safe_read_csv(history_file, columns=HISTORY_COLUMNS)
    combined = pd.concat([old, record], ignore_index=True) if not old.empty else record
    combined.to_csv(history_file, index=False, encoding="utf-8-sig")


@st.cache_resource
def get_cached_clip_resources(model_name: str, pretrained: str):
    cfg = {"embedding": {"model_name": model_name, "pretrained": pretrained}}
    return load_clip_model(cfg)


def render_image_safe(image_path: Path, caption: str) -> None:
    if not image_path.is_file():
        st.warning(f"Không tìm thấy tệp ảnh: {image_path.name}")
        return
    with Image.open(image_path) as img:
        st.image(ImageOps.exif_transpose(img).copy(), caption=caption, width="stretch")


def render_farmer_mode(cfg: dict, classes_meta: list[dict], image_dir: Path) -> None:
    st.header("🌾 Nhận diện Bệnh trên Cây Lúa")
    st.write(
        "Tải lên ảnh chụp rõ nét vùng **lá lúa, cổ bông hoặc bẹ lá** có dấu hiệu bất thường. "
        "Hệ thống sẽ đối chiếu với kho dữ liệu ảnh sạch và mô tả các triệu chứng trực quan giúp bà con nhận biết."
    )

    ref_embeddings, ref_df = load_clean_reference_index(cfg)
    if len(ref_embeddings) == 0 or ref_df.empty:
        st.warning(
            "Kho dữ liệu đặc trưng chưa được khởi tạo. Vui lòng chuyển sang mục "
            "**Quản trị & Kiểm chuẩn dữ liệu** ở thanh bên trái để nạp bộ ảnh 10 lớp và trích xuất đặc trưng trước."
        )
        return

    if len(ref_df) < 20:
        st.info(
            f"Lưu ý: Kho tham chiếu hiện mới có **{len(ref_df)} ảnh mẫu**. "
            "Để kết quả nhận diện chính xác nhất, quản trị viên nên nạp đầy đủ bộ ảnh 10 lớp trong mục Quản trị."
        )

    use_vlm = st.checkbox(
        "Kết hợp mô hình ngôn ngữ - thị giác (Local VLM) để đối chiếu & mô tả chi tiết vết bệnh",
        value=bool(cfg.get("vlm", {}).get("enabled", True)),
    )

    uploaded = st.file_uploader(
        "Chọn ảnh chụp lá lúa / cổ bông / bẹ lá (.jpg, .jpeg, .png, .webp)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded is None:
        with st.expander("Xem danh sách 10 nhóm bệnh & trạng thái hệ thống hỗ trợ nhận diện"):
            overview_rows = [
                {
                    "Tên tiếng Việt": c.get("name_vi", c["name"]),
                    "Tên tiếng Anh": c["name"],
                    "Bộ phận kiểm tra": c.get("plant_part", "Lá"),
                    "Triệu chứng đặc trưng": c.get("symptoms_vi", ""),
                }
                for c in classes_meta
            ]
            st.dataframe(pd.DataFrame(overview_rows), width="stretch", hide_index=True)
        return

    pil_img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
    col_img, col_res = st.columns([1, 1.35])

    with col_img:
        st.subheader("Ảnh cần kiểm tra")
        st.image(pil_img, caption=uploaded.name, width="stretch")

    with col_res:
        with st.spinner("Đang trích xuất đặc trưng hình ảnh và đối chiếu triệu chứng..."):
            emb_cfg = cfg.get("embedding", {})
            model, preprocess, device = get_cached_clip_resources(
                emb_cfg.get("model_name", "ViT-B-32"),
                emb_cfg.get("pretrained", "laion2b_s34b_b79k"),
            )
            query_vec = encode_pil_image(pil_img, model, preprocess, device)
            diag = run_full_diagnosis(
                image=pil_img,
                query_vec=query_vec,
                ref_embeddings=ref_embeddings,
                ref_df=ref_df,
                classes_meta=classes_meta,
                config=cfg,
                use_vlm=use_vlm,
            )

        if diag["status"] in {"out_of_distribution", "invalid_image"}:
            st.warning(
                "⚠️ **Chưa thể nhận diện đáng tin cậy từ bức ảnh này.**\n\n"
                "Ảnh có thể bị mờ, thiếu sáng hoặc không chụp rõ lá, cổ bông hay bẹ lá lúa. "
                "Vui lòng chụp lại gần vùng nghi nhiễm bệnh dưới ánh sáng tự nhiên rõ nét."
            )
            st.caption(f"Độ tương đồng cao nhất với kho mẫu: {round(diag['max_similarity'] * 100, 1)}%")
            return

        st.subheader("Kết quả nhận diện")
        if diag["predicted_label"] == "Healthy":
            st.success(f"### ✅ {diag['name_vi']} ({diag['predicted_label']})")
        else:
            st.error(f"### 🔎 {diag['name_vi']} ({diag['predicted_label']})")

        meta_col1, meta_col2 = st.columns(2)
        meta_col1.markdown(f"**Mức độ đánh giá:** {format_confidence_badge(diag['confidence'])}")
        meta_col2.markdown(f"**Bộ phận thường biểu hiện:** {diag['plant_part']}")

        st.markdown("#### Triệu chứng trực quan nhận biết")
        st.info(diag["symptoms_vi"])

        if diag["vlm_status"] == "used":
            st.caption("Nguồn phân tích: Kết hợp đối chiếu kho ảnh OpenCLIP (Tầng 1) & mô hình VLM cục bộ (Tầng 2).")
        elif diag["vlm_status"] == "fallback":
            st.caption(
                "Nguồn phân tích: Đối chiếu kho ảnh OpenCLIP (Tầng 1) kèm triệu chứng đặc trưng chuẩn "
                "(dịch vụ VLM cục bộ hiện ngoại tuyến)."
            )
        else:
            st.caption("Nguồn phân tích: Đối chiếu nhanh bằng kho ảnh OpenCLIP (Tầng 1).")

        st.markdown("#### Các khả năng gần nhất")
        cand_df = pd.DataFrame([
            {
                "Loại bệnh / Trạng thái": f"{c['name_vi']} ({c['label']})",
                "Bộ phận": c["plant_part"],
                "Tỷ lệ tương thích (%)": round(c["score"] * 100, 1),
            }
            for c in diag["top_candidates"]
        ])
        st.bar_chart(cand_df.set_index("Loại bệnh / Trạng thái")["Tỷ lệ tương thích (%)"])
        st.dataframe(cand_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("🖼️ Ảnh mẫu tương đồng nhất trong kho dữ liệu chuẩn")
    neighbors = diag.get("neighbors", [])[:4]
    if neighbors:
        cols = st.columns(len(neighbors))
        for col, nb in zip(cols, neighbors):
            with col:
                nb_path = image_dir / str(nb["image_name"])
                sim_pct = round(nb["similarity"] * 100, 1)
                render_image_safe(
                    nb_path,
                    caption=f"{nb['name_vi']} ({sim_pct}%)",
                )


def render_admin_mode(cfg: dict, classes_meta: list[dict], image_dir: Path) -> None:
    st.header("🛠️ Quản trị & Kiểm chuẩn Dữ liệu (10 Lớp)")

    dataset_cfg = cfg.get("dataset", {})
    res_dir = resolve_path(cfg.get("results", {}).get("output_dir", "results"))
    label_file = resolve_path(dataset_cfg.get("label_file", "dataset/metadata/labels.csv"))
    result_file = res_dir / "suspicious_images.csv"
    history_file = res_dir / "review_history.csv"
    preprocess_err_file = res_dir / "preprocess_errors.csv"

    class_names = [str(c["name"]).strip() for c in classes_meta]
    lookup = get_class_lookup(classes_meta)

    tab1, tab2, tab3 = st.tabs([
        "1. Nạp dữ liệu & Trích xuất đặc trưng",
        "2. Phát hiện nhãn sai & Duyệt thủ công",
        "3. Đánh giá LOOCV & Xuất dữ liệu sạch",
    ])

    with tab1:
        st.subheader("Quản lý Kho ảnh trực tiếp trong dự án (`dataset/images/`)")
        st.caption(
            "Hệ thống đọc trực tiếp từ 10 thư mục lớp bệnh đặt cố định trong `dataset/images/` "
            "(không cần đẩy ảnh hay nhập đường dẫn ngoài). Nếu bạn thêm/bớt ảnh trong thư mục dự án, "
            "chỉ cần bấm đồng bộ và cập nhật lại kho đặc trưng bên dưới."
        )

        btn_c1, btn_c2, btn_c3 = st.columns(3)
        if btn_c1.button("🔄 1. Quét đồng bộ `dataset/images/`", width="stretch"):
            try:
                with st.spinner("Đang quét 10 thư mục lớp bệnh và lọc trùng lặp tại chỗ..."):
                    summary = index_inplace_dataset(config=cfg)
                st.success(
                    f"Đã lập chỉ mục **{summary['indexed']}** ảnh hợp lệ "
                    f"(bỏ qua **{summary['skipped_duplicates']}** ảnh trùng, "
                    f"**{summary['skipped_low_res']}** ảnh kích thước nhỏ, "
                    f"**{summary['skipped_corrupt']}** file lỗi)."
                )
                if summary["artifacts_reset"]:
                    st.info("Danh sách ảnh có thay đổi — hãy nhấn Bước 3 để trích xuất cập nhật OpenCLIP Embedding.")
                if summary["unmatched_folders"]:
                    st.warning("Thư mục không khớp 10 lớp đã bỏ qua: " + ", ".join(summary["unmatched_folders"]))
            except Exception as exc:
                st.error(f"Lỗi khi quét thư mục dữ liệu: {exc}")

        if btn_c2.button("🔍 2. Kiểm tra chất lượng ảnh", width="stretch"):
            with st.spinner("Đang kiểm tra độ phân giải, định dạng và trùng lặp SHA-256..."):
                err_df = validate_dataset(config=cfg)
            if err_df.empty:
                st.success("Tất cả ảnh trong labels.csv đều hợp lệ và không trùng lặp!")
            else:
                st.warning(f"Phát hiện {len(err_df)} ảnh cần kiểm tra lại:")
                st.dataframe(err_df, width="stretch", hide_index=True)

        if btn_c3.button("🧬 3. Trích xuất OpenCLIP Embedding", width="stretch"):
            try:
                prog = st.progress(0, text="Đang khởi tạo mô hình OpenCLIP...")

                def _on_emb_prog(done: int, total: int) -> None:
                    prog.progress(min(1.0, done / max(1, total)), text=f"Đã trích xuất {done}/{total} ảnh...")

                emb_arr, _ = extract_all_embeddings(config=cfg, progress_callback=_on_emb_prog)
                prog.empty()
                st.success(f"Đã lưu kho đặc trưng thành công! Kích thước ma trận: {emb_arr.shape}")
            except Exception as exc:
                st.error(f"Lỗi trích xuất đặc trưng: {exc}")

        st.divider()
        metadata_df = safe_read_csv(label_file)
        st.subheader(f"Thống kê tập dữ liệu hiện tại ({len(metadata_df)} ảnh)")
        if not metadata_df.empty and "label" in metadata_df.columns:
            counts = metadata_df["label"].value_counts()
            dist_df = pd.DataFrame([
                {
                    "Nhãn chuẩn": name,
                    "Tên tiếng Việt": lookup.get(name, {}).get("name_vi", name),
                    "Số lượng ảnh": int(counts.get(name, 0)),
                }
                for name in class_names
            ])
            c_left, c_right = st.columns([1.2, 1.8])
            c_left.dataframe(dist_df, width="stretch", hide_index=True)
            c_right.bar_chart(dist_df.set_index("Tên tiếng Việt")["Số lượng ảnh"])

            if Path(preprocess_err_file).is_file():
                prev_errs = safe_read_csv(preprocess_err_file)
                if not prev_errs.empty:
                    with st.expander(f"Xem danh sách lỗi tiền xử lý gần nhất ({len(prev_errs)} mục)"):
                        st.dataframe(prev_errs, width="stretch", hide_index=True)
        else:
            st.info("Chưa có dữ liệu trong labels.csv.")

    with tab2:
        st.subheader("Kiểm chuẩn lỗi gán nhãn (KNN + Prototype + Local VLM)")
        run_col1, run_col2 = st.columns([2, 1])
        audit_use_vlm = run_col1.checkbox(
            "Sử dụng Local VLM kiểm tra nhóm ảnh đáng ngờ hàng đầu",
            value=bool(cfg.get("vlm", {}).get("enabled", True)),
            key="audit_use_vlm",
        )
        if run_col2.button("🚀 Chạy Pipeline Kiểm chuẩn", width="stretch"):
            try:
                audit_prog = st.progress(0, text="Đang chạy KNN & Prototype...")

                def _on_vlm_prog(done: int, total: int) -> None:
                    audit_prog.progress(
                        min(1.0, done / max(1, total)),
                        text=f"Đang kiểm tra VLM {done}/{total} ảnh nghi ngờ...",
                    )

                run_audit_pipeline(use_vlm=audit_use_vlm, config=cfg, progress_callback=_on_vlm_prog)
                audit_prog.empty()
                st.success("Đã hoàn thành kiểm chuẩn và cập nhật suspicious_images.csv!")
                st.rerun()
            except Exception as exc:
                st.error(f"Không thể chạy pipeline kiểm chuẩn: {exc}")

        results_df = safe_read_csv(result_file)
        history_df = safe_read_csv(history_file, columns=HISTORY_COLUMNS)

        total_imgs = len(results_df)
        has_status = total_imgs > 0 and "status" in results_df.columns
        n_susp = int((results_df["status"] == "Suspicious").sum()) if has_status else 0
        n_rev = int((results_df["status"] == "Needs Review").sum()) if has_status else 0
        n_norm = int((results_df["status"] == "Normal").sum()) if has_status else 0

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Tổng số ảnh", total_imgs)
        m2.metric("Đáng ngờ (Suspicious)", n_susp)
        m3.metric("Cần xem xét (Needs Review)", n_rev)
        m4.metric("Bình thường (Normal)", n_norm)
        m5.metric("Lượt đã duyệt", len(history_df))

        if not results_df.empty and "image_name" in results_df.columns:
            with st.expander("Bảng kết quả chấm điểm bất thường chi tiết", expanded=False):
                st.dataframe(results_df, width="stretch", hide_index=True)

            st.divider()
            st.subheader("Duyệt nhãn thủ công (Human Review)")

            reviewed_names = (
                set(history_df["image_name"].dropna().astype(str))
                if not history_df.empty and "image_name" in history_df.columns
                else set()
            )
            pending = results_df[~results_df["image_name"].astype(str).isin(reviewed_names)].copy()
            if "final_score" in pending.columns:
                pending = pending.sort_values("final_score", ascending=False)

            st.write(f"Số ảnh chờ duyệt: **{len(pending)}**")
            if not pending.empty:
                pending_names = pending["image_name"].astype(str).tolist()
                chosen_img = st.selectbox("Chọn ảnh cần rà soát (ưu tiên điểm bất thường cao nhất)", pending_names)
                row = pending[pending["image_name"].astype(str) == chosen_img].iloc[0]

                current_label = str(row.get("current_label", row.get("label", "")))
                final_score_val = row.get("final_score", None)

                r_col1, r_col2 = st.columns([1, 1.2])
                with r_col1:
                    render_image_safe(image_dir / chosen_img, caption=chosen_img)
                with r_col2:
                    cur_vi = lookup.get(current_label, {}).get("name_vi", current_label)
                    st.markdown(f"**Nhãn hiện tại:** `{current_label}` ({cur_vi})")
                    st.markdown(f"**Trạng thái hệ thống:** `{row.get('status', 'N/A')}`")
                    st.markdown(f"**Gợi ý từ KNN:** `{row.get('knn_predicted_label', 'N/A')}`")
                    st.markdown(f"**Gợi ý từ Prototype:** `{row.get('prototype_predicted_label', 'N/A')}`")
                    vlm_pred = row.get("predicted_label", None)
                    st.markdown(f"**Gợi ý từ VLM:** `{vlm_pred if pd.notna(vlm_pred) else 'Chưa chạy / Không chắc chắn'}`")
                    st.markdown(
                        f"**Điểm bất thường tổng hợp:** "
                        f"`{round(float(final_score_val), 4) if pd.notna(final_score_val) else 'N/A'}`"
                    )
                    vlm_reason = row.get("reason", "")
                    if pd.notna(vlm_reason) and str(vlm_reason).strip():
                        st.info(f"**Nhận xét VLM:** {vlm_reason}")

                decision_map = {
                    "Giữ nguyên nhãn gốc": "Keep original label",
                    "Đổi sang nhãn đúng": "Change label",
                    "Loại bỏ ảnh lỗi / ngoài phạm vi khỏi kho chuẩn": "Exclude image",
                    "Chưa chắc chắn - Chờ chuyên gia": "Uncertain - Expert review",
                }
                chosen_decision_vi = st.radio("Quyết định rà soát", list(decision_map.keys()))
                decision_code = decision_map[chosen_decision_vi]

                new_label = current_label
                if decision_code == "Change label":
                    default_idx = class_names.index(current_label) if current_label in class_names else 0
                    new_label = st.selectbox(
                        "Chọn nhãn mới",
                        class_names,
                        index=default_idx,
                        format_func=lambda x: f"{lookup.get(x, {}).get('name_vi', x)} ({x})",
                    )

                review_note = st.text_area("Ghi chú rà soát (tùy chọn)")
                if st.button("💾 Lưu quyết định duyệt"):
                    save_review(
                        history_file=history_file,
                        image_name=chosen_img,
                        old_label=current_label,
                        new_label=new_label,
                        decision=decision_code,
                        reason=review_note,
                    )
                    st.success("Đã lưu kết quả rà soát và cập nhật trực tiếp vào kho tham chiếu sạch!")
                    st.rerun()
            else:
                st.success("Tất cả ảnh trong danh sách kiểm chuẩn đã được rà soát!")
        else:
            st.info("Chưa có kết quả kiểm chuẩn nhãn. Hãy nhấn 'Chạy Pipeline Kiểm chuẩn' ở trên.")

    with tab3:
        st.subheader("Đánh giá chéo Leave-One-Out (LOOCV) trên kho Embedding")
        if st.button("📊 Chạy đánh giá độ chính xác nhận diện 10 lớp"):
            try:
                with st.spinner("Đang tính toán LOOCV trước và sau khi làm sạch nhãn..."):
                    eval_report = run_evaluation(config=cfg)
                st.success("Đã cập nhật kết quả đánh giá!")
            except Exception as exc:
                st.error(f"Không thể chạy đánh giá: {exc}")

        eval_json_path = res_dir / "evaluation" / "metrics_summary.json"
        eval_csv_path = res_dir / "evaluation" / "per_class_metrics.csv"
        if eval_json_path.is_file():
            with open(eval_json_path, encoding="utf-8") as f:
                metrics_data = json.load(f)
            raw_m = metrics_data.get("raw", {})
            clean_m = metrics_data.get("cleaned", {})

            acc_delta = round((clean_m.get("accuracy", 0) - raw_m.get("accuracy", 0)) * 100, 2)
            f1_delta = round((clean_m.get("macro_f1", 0) - raw_m.get("macro_f1", 0)) * 100, 2)

            ec1, ec2, ec3 = st.columns(3)
            ec1.metric("Số mẫu kho sạch", clean_m.get("total_samples", 0))
            ec2.metric(
                "Accuracy (Kho sạch)",
                f"{round(clean_m.get('accuracy', 0) * 100, 2)}%",
                delta=f"{acc_delta}% so với gốc",
            )
            ec3.metric(
                "Macro-F1 (Kho sạch)",
                f"{round(clean_m.get('macro_f1', 0) * 100, 2)}%",
                delta=f"{f1_delta}% so với gốc",
            )

            if eval_csv_path.is_file():
                per_cls = safe_read_csv(eval_csv_path)
                st.dataframe(per_cls, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Xuất bộ dữ liệu đã làm sạch")
        source_df = safe_read_csv(label_file)
        history_df = safe_read_csv(history_file, columns=HISTORY_COLUMNS)

        if not history_df.empty:
            with st.expander(f"Xem lịch sử duyệt nhãn ({len(history_df)} bản ghi)"):
                st.dataframe(history_df, width="stretch", hide_index=True)

        if not source_df.empty:
            export_df = build_export_dataframe(source_df, history_df)
            st.write(f"Tổng số ảnh hợp lệ khi xuất: **{len(export_df)}**")
            csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ Tải xuống bộ dữ liệu sạch (riceleaf_cleaned.csv)",
                data=csv_bytes,
                file_name="riceleaf_cleaned.csv",
                mime="text/csv",
            )
        else:
            st.info("Chưa có dữ liệu nguồn trong labels.csv để xuất.")


def render_app() -> None:
    st.set_page_config(
        page_title="Nhận diện Bệnh Cây Lúa & Kiểm chuẩn Dữ liệu",
        page_icon="🌾",
        layout="wide",
    )

    cfg = load_config()
    dataset_cfg = cfg.get("dataset", {})
    classes_meta = load_classes_meta(dataset_cfg.get("class_file", "dataset/metadata/classes.json"))
    image_dir = resolve_path(dataset_cfg.get("image_dir", "dataset/images"))

    st.sidebar.title("🌾 Hệ thống Bệnh Cây Lúa")
    st.sidebar.caption("Vision Embedding (OpenCLIP) + Local VLM")

    mode = st.sidebar.radio(
        "Chế độ sử dụng",
        [
            "🌾 Chẩn đoán bệnh (Người dân)",
            "🛠️ Quản trị & Kiểm chuẩn dữ liệu",
        ],
    )

    if mode == "🌾 Chẩn đoán bệnh (Người dân)":
        render_farmer_mode(cfg, classes_meta, image_dir)
    else:
        render_admin_mode(cfg, classes_meta, image_dir)


if st.runtime.exists():
    render_app()
