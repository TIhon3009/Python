import io
import zipfile
import os
import time
import json

import pandas as pd
import streamlit as st
from PIL import Image

from modules.trash_detector import TrashDetector
from modules.trash_evaluator import TrashEvaluator


# =====================================================
# CẤU HÌNH STREAMLIT
# =====================================================

st.set_page_config(
    page_title="EcoVision AI | Nhận diện rác thải",
    page_icon="♻️",
    layout="wide",
)


# =====================================================
# CSS
# =====================================================

st.markdown("""
<style>
.stApp, header[data-testid="stHeader"] {
    background-color: #f7faf8 !important;
    color: #1a382b !important;
}

[data-testid="stSidebar"] {
    background-color: #ebf5ee !important;
}

.hero {
    padding: 1.8rem 2rem;
    border: 1px solid #cce8dc;
    border-radius: 20px;
    background: linear-gradient(135deg, #eaf6f0, #d9efe3);
    margin-bottom: 1.5rem;
}

.eyebrow {
    color: #2b7a55 !important;
    text-transform: uppercase;
    letter-spacing: .15em;
    font-size: .8rem;
    font-weight: 700;
}

.hero h1 {
    margin: .35rem 0;
    color: #0f3d2e !important;
    font-size: 2.5rem;
    font-weight: 800;
}

.hero p {
    color: #285441 !important;
    margin: 0;
    font-size: 1.05rem;
}

.metric {
    background: white;
    border: 1px solid #d1e7dd;
    border-radius: 14px;
    padding: 1.1rem;
    min-height: 100px;
}

.metric-label {
    color: #4b7a63;
    font-size: .8rem;
    font-weight: 600;
}

.metric-value {
    color: #0f3d2e !important;
    font-size: 1.6rem;
    font-weight: 750;
    margin-top: .3rem;
}

[data-testid="stFileUploadDropzone"] {
    background-color: white !important;
    border: 1.5px dashed #68b684 !important;
    border-radius: 14px !important;
}

[data-testid="stFileUploadDropzone"] * {
    color: #264e36 !important;
}

div.stButton > button[kind="primary"] {
    background: #1b5e3f !important;
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 700;
}

h1, h2, h3, h4, p, span, label {
    color: #153826;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# API KEY
# =====================================================

if not os.environ.get("ROBOFLOW_API_KEY"):
    try:
        os.environ["ROBOFLOW_API_KEY"] = st.secrets["ROBOFLOW_API_KEY"]
    except Exception:
        pass

KEY_OK = bool(os.environ.get("ROBOFLOW_API_KEY"))


# =====================================================
# LOAD MODEL
# =====================================================

@st.cache_resource
def load_detector(confidence, image_size):
    return TrashDetector(
        confidence_threshold=confidence,
        image_size=image_size,
        load_yolo=True,
    )


# =====================================================
# HÀM HỖ TRỢ
# =====================================================

def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_bbox(bbox):
    if not bbox:
        return "—"

    return ", ".join(str(round(float(x), 1)) for x in bbox)


def format_sources(sources):
    if isinstance(sources, list):
        return ", ".join(sources)

    return str(sources or "Không rõ")

def split_roboflow_sources(detections):
    """
    Phân chia các dự đoán Roboflow theo module.
    Dữ liệu được lấy từ source_detail.
    """

    modules = {
        "SAM3": [],
        "Model output": [],
        "Garbage": [],
        "Khác": [],
    }

    for detection in detections:
        source_detail = detection.get("source_detail", "Khác")

        if source_detail not in modules:
            source_detail = "Khác"

        modules[source_detail].append(detection)

    return modules

def detection_to_row(image_name, stage, detection):
    """
    Chuyển một detection thành dòng CSV.
    """

    return {
        "image": image_name,
        "stage": stage,
        "class_name": detection.get("class_name"),
        "vat_the": detection.get("vat_the"),
        "confidence": detection.get("confidence"),
        "bbox": format_bbox(detection.get("bbox")),
        "source": detection.get("source"),
        "source_detail": detection.get("source_detail"),
        "sources": format_sources(detection.get("sources")),
        "agreement_count": detection.get("agreement_count"),
        "disagreement": detection.get("disagreement"),
        "candidate_labels": ", ".join(
            detection.get("candidate_labels", [])
        ),
        "confidence_by_source": json.dumps(
            detection.get("confidence_by_source", {}),
            ensure_ascii=False,
        ),
        "evidence_by_label": json.dumps(
            detection.get("evidence_by_label", {}),
            ensure_ascii=False,
        ),
        "spatial_similarity": detection.get("spatial_similarity"),
        "needs_review": detection.get("needs_review"),
        "resolution_reason": detection.get("resolution_reason"),
    }


def make_dataframe(results):
    rows = []

    for result in results:
        name = result["name"]
        detail = result["detail"]

        for det in detail.get("roboflow", []):
            rows.append(
                detection_to_row(name, "Roboflow", det)
            )

        for det in detail.get("yolo", []):
            rows.append(
                detection_to_row(name, "YOLO", det)
            )

        for det in detail.get("fused", []):
            rows.append(
                detection_to_row(name, "Fusion", det)
            )

    return pd.DataFrame(rows)


def evaluate_safely(evaluator, detections):
    """
    Giữ tương thích với TrashEvaluator hiện tại.
    """

    try:
        return evaluator.evaluate(detections)

    except Exception as e:
        return {
            "tong_so": len(detections),
            "theo_nhom": {},
            "nhom_chinh": "Không xác định",
            "do_tin_cay_tb": 0,
            "muc_tin_cay": "Không xác định",
            "so_vat_can_kiem_tra": sum(
                1 for d in detections
                if d.get("needs_review", False)
            ),
            "nhan_xet": [
                f"Không thể đánh giá kết quả: {e}"
            ],
            "huong_dan": {},
        }


def process_images(uploaded_files, confidence, image_size):
    """
    Xử lý toàn bộ ảnh bằng Roboflow + YOLO + Smart Fusion.
    """

    detector = load_detector(confidence, image_size)
    evaluator = TrashEvaluator()

    results = []
    errors = []

    progress = st.progress(0)
    status = st.empty()

    total = len(uploaded_files)
    start_all = time.perf_counter()

    for index, uploaded in enumerate(uploaded_files):

        status.info(
            f"Đang phân tích ảnh {index + 1}/{total}: "
            f"{uploaded.name}"
        )

        progress.progress(index / total)

        try:
            uploaded.seek(0)

            image = Image.open(uploaded).convert("RGB")

            start = time.perf_counter()

            # Lấy kết quả riêng của từng nguồn và Fusion.
            detail = detector.detect_detailed(image)

            # Kết quả tổng hợp cuối cùng.
            detections = detail["fused"]

            annotated = detector.ve_ket_qua(
                image,
                detections,
            )

            evaluation = evaluate_safely(
                evaluator,
                detections,
            )

            elapsed = time.perf_counter() - start

            results.append({
                "name": uploaded.name,
                "image": image,
                "annotated": annotated,
                "detections": detections,
                "roboflow": detail.get("roboflow", []),
                "yolo": detail.get("yolo", []),
                "detail": detail,
                "stats": detail.get("stats", {}),
                "errors": detail.get("errors", {}),
                "evaluation": evaluation,
                "elapsed": elapsed,
            })

        except Exception as e:
            errors.append({
                "name": uploaded.name,
                "error": str(e),
            })

    progress.progress(1.0)
    status.success("Đã hoàn tất phân tích.")

    elapsed_all = time.perf_counter() - start_all

    return results, errors, elapsed_all


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## ♻️ EcoVision AI")
    st.caption("PHÒNG LAB NHẬN DIỆN RÁC THẢI")

    st.divider()

    confidence = st.slider(
        "Ngưỡng độ tin cậy Roboflow",
        min_value=0.05,
        max_value=0.95,
        value=0.30,
        step=0.05,
    )

    image_size = st.select_slider(
        "Kích thước ảnh xử lý",
        options=[320, 416, 512, 640, 800, 960, 1024],
        value=640,
    )

    st.caption(
        "YOLO sử dụng ngưỡng riêng được cấu hình trong "
        "trash_detector.py."
    )

    st.divider()

    if KEY_OK:
        st.success("Đã cấu hình API key Roboflow")
    else:
        st.warning(
            "Chưa có ROBOFLOW_API_KEY. "
            "Hệ thống vẫn có thể thử nhận diện bằng YOLO."
        )


# =====================================================
# HERO
# =====================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">
        Thị giác máy tính vì môi trường
    </div>

    <h1>EcoVision AI</h1>

    <p>
        Hệ thống nhận diện rác thải kết hợp Roboflow và YOLO,
        sử dụng Smart Fusion để tổng hợp kết quả trên cùng một ảnh.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# UPLOAD
# =====================================================

upload_col, info_col = st.columns([1.3, 1], gap="large")

with upload_col:

    st.subheader("01 · Tải ảnh lên")

    uploaded_files = st.file_uploader(
        "Chọn một hoặc nhiều ảnh",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="eco_upload",
    )

with info_col:

    st.subheader("02 · Các nhóm rác được hỗ trợ")

    st.markdown("""
    <div class="metric">
        <div class="metric-label">DANH MỤC NHẬN DIỆN</div>
        <div class="metric-value" style="font-size:1.2rem">
            Thủy tinh · Kim loại
        </div>
        <div class="metric-value" style="font-size:1.2rem">
            Giấy · Nhựa · Khác
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# PREVIEW
# =====================================================

if uploaded_files:

    st.markdown(f"### Đã chọn {len(uploaded_files)} ảnh")

    with st.expander("Xem trước ảnh đã chọn"):

        preview_cols = st.columns(
            min(3, len(uploaded_files))
        )

        for index, uploaded in enumerate(uploaded_files):

            with preview_cols[index % len(preview_cols)]:
                uploaded.seek(0)

                st.image(
                    uploaded,
                    caption=uploaded.name,
                    use_container_width=True,
                )

    if st.button(
        "✨ Phân tích tất cả ảnh",
        type="primary",
        use_container_width=True,
    ):

        results, errors, elapsed_all = process_images(
            uploaded_files,
            confidence,
            image_size,
        )

        st.session_state["eco_results"] = results
        st.session_state["eco_errors"] = errors
        st.session_state["eco_elapsed"] = elapsed_all


# =====================================================
# DISPLAY RESULTS
# =====================================================

results = st.session_state.get("eco_results", [])
errors = st.session_state.get("eco_errors", [])
elapsed_all = st.session_state.get("eco_elapsed", 0)


if results:

    # -------------------------------------------------
    # TỔNG QUAN
    # -------------------------------------------------

    st.divider()
    st.markdown("## Tổng quan kết quả")

    total_objects = sum(
        len(r["detections"]) for r in results
    )

    total_rf = sum(
        len(r["roboflow"]) for r in results
    )

    total_yolo = sum(
        len(r["yolo"]) for r in results
    )

    total_agreement = sum(
        r["stats"].get("agreement_count", 0)
        for r in results
    )

    total_disagreement = sum(
        r["stats"].get("disagreement_count", 0)
        for r in results
    )

    total_review = sum(
        r["stats"].get("review_count", 0)
        for r in results
    )

    metric_cols = st.columns(4)

    overview = [
        ("ẢNH ĐÃ XỬ LÝ", len(results)),
        ("TỔNG VẬT THỂ", total_objects),
        ("ROBOFLOW DỰ ĐOÁN", total_rf),
        ("YOLO DỰ ĐOÁN", total_yolo),
    ]

    for col, (label, value) in zip(metric_cols, overview):
        with col:
            metric_card(label, value)

    metric_cols = st.columns(3)

    for col, (label, value) in zip(
        metric_cols,
        [
            ("HAI NGUỒN ĐỒNG THUẬN", total_agreement),
            ("HAI NGUỒN BẤT ĐỒNG", total_disagreement),
            ("CẦN KIỂM TRA", total_review),
        ],
    ):
        with col:
            metric_card(label, value)

    st.caption(
        f"Tổng thời gian: {elapsed_all:.2f} giây · "
        f"Trung bình: {elapsed_all / len(results):.2f} giây/ảnh"
    )

    # -------------------------------------------------
    # KẾT QUẢ TỪNG ẢNH
    # -------------------------------------------------

    st.divider()
    st.markdown("## Kết quả nhận diện từng ảnh")

    for index, result in enumerate(results, 1):

        detections = result["detections"]
        detail = result["detail"]
        stats = result["stats"]
        evaluation = result["evaluation"]

        with st.expander(
            f'Ảnh {index}: {result["name"]} '
            f'— {len(detections)} vật thể',
            expanded=(index == 1),
        ):

            # Ảnh gốc và ảnh hợp nhất.
            col1, col2 = st.columns(2, gap="large")

            with col1:
                st.markdown("#### Ảnh gốc")
                st.image(
                    result["image"],
                    use_container_width=True,
                )

            with col2:
                st.markdown("#### Kết quả Hybrid Fusion")
                st.image(
                    result["annotated"],
                    use_container_width=True,
                )

            st.caption(
                f'Thời gian xử lý: {result["elapsed"]:.2f} giây'
            )

            # Thống kê riêng từng nguồn.
            st.markdown("#### So sánh các nguồn nhận diện")

            rf_modules = split_roboflow_sources(result["roboflow"])

            source_data = [
                ("SAM3", len(rf_modules["SAM3"])),
                ("Model output", len(rf_modules["Model output"])),
                ("Garbage", len(rf_modules["Garbage"])),
                ("YOLO", len(result["yolo"])),
                ("Smart Fusion", len(detections)),
            ]

            source_cols = st.columns(5)

            for col, (label, value) in zip(source_cols, source_data):
                with col:
                    metric_card(label, value)

            st.caption(
                "Các số liệu Roboflow là số dự đoán được giữ lại sau bước loại trùng "
                "giữa các module."
            )

            for col, (label, value) in zip(
                source_cols,
                source_data,
            ):
                with col:
                    metric_card(label, value)

            # Trạng thái Fusion.
            st.markdown("#### Trạng thái hợp nhất")

            fusion_cols = st.columns(3)

            fusion_data = [
                ("Đồng thuận", stats.get("agreement_count", 0)),
                ("Bất đồng", stats.get("disagreement_count", 0)),
                ("Cần kiểm tra", stats.get("review_count", 0)),
            ]

            for col, (label, value) in zip(
                fusion_cols,
                fusion_data,
            ):
                with col:
                    metric_card(label, value)

            # Các lỗi từ nguồn.
            source_errors = result["errors"]

            if source_errors:
                st.warning("Một hoặc nhiều nguồn nhận diện gặp lỗi.")

                for source, message in source_errors.items():
                    st.error(f"{source}: {message}")

            # Kết quả riêng Roboflow và YOLO.
            # Chi tiết từng module Roboflow.
            st.markdown("#### Chi tiết dự đoán Roboflow")

            rf_modules = split_roboflow_sources(result["roboflow"])

            module_names = [
                ("SAM3", "SAM3"),
                ("Model output", "Mô hình cũ - Model output"),
                ("Garbage", "Garbage - Mô hình phân loại"),
            ]

            for module_key, module_title in module_names:

                module_detections = rf_modules[module_key]

                with st.expander(
                    f"{module_title} ({len(module_detections)} vật thể)"
                ):

                    if module_detections:

                        module_df = pd.DataFrame([
                            {
                                "Nhóm": d.get("class_name"),
                                "Vật thể": d.get("vat_the"),
                                "Confidence": d.get("confidence"),
                                "Bounding box": format_bbox(d.get("bbox")),
                                "Module": d.get("source_detail"),
                            }
                            for d in module_detections
                        ])

                        st.dataframe(
                            module_df,
                            use_container_width=True,
                            hide_index=True,
                        )

                    else:
                        st.info(
                            f"{module_title} không có dự đoán nào được giữ lại."
                        )

            with st.expander("Chi tiết dự đoán YOLO"):

                if result["yolo"]:
                    yolo_df = pd.DataFrame([
                        {
                            "Nhóm": d.get("class_name"),
                            "Vật thể": d.get("vat_the"),
                            "Confidence": d.get("confidence"),
                            "Bounding box": format_bbox(d.get("bbox")),
                        }
                        for d in result["yolo"]
                    ])

                    st.dataframe(
                        yolo_df,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("YOLO không phát hiện vật thể.")

            # Bảng kết quả Fusion.
            st.markdown("#### Danh sách vật thể sau hợp nhất")

            if detections:

                fusion_rows = []

                for det in detections:
                    fusion_rows.append({
                        "Nhóm": det.get("class_name"),
                        "Vật thể": det.get("vat_the"),
                        "Confidence": det.get("confidence"),
                        "Nguồn": format_sources(
                            det.get("sources", det.get("source"))
                        ),
                        "Đồng thuận": det.get("agreement_count", 1),
                        "Bất đồng": (
                            "Có" if det.get("disagreement") else "Không"
                        ),
                        "Cần kiểm tra": (
                            "Có" if det.get("needs_review") else "Không"
                        ),
                        "Nhãn ứng viên": ", ".join(
                            det.get("candidate_labels", [])
                        ),
                        "Bounding box": format_bbox(
                            det.get("bbox")
                        ),
                        "Lý do": det.get("resolution_reason", ""),
                    })

                fusion_df = pd.DataFrame(fusion_rows)

                st.dataframe(
                    fusion_df,
                    use_container_width=True,
                    hide_index=True,
                )

                # Hiển thị riêng các vật thể bất đồng.
                review_items = [
                    d for d in detections
                    if d.get("needs_review", False)
                ]

                if review_items:

                    st.warning(
                        f"Có {len(review_items)} vật thể cần kiểm tra thủ công."
                    )

                    for det in review_items:

                        candidate_labels = ", ".join(
                            det.get("candidate_labels", [])
                        )

                        evidence = det.get("evidence_by_label", {})

                        st.markdown(
                            f"""
                            - **{det.get("vat_the")}**
                            - Nhãn ứng viên: {candidate_labels}
                            - Điểm bằng chứng: `{evidence}`
                            - Nguồn: {format_sources(det.get("sources", []))}
                            - Lý do: {det.get("resolution_reason", "Không rõ")}
                            """
                        )

                else:
                    st.success(
                        "Không có vật thể nào được đánh dấu cần kiểm tra."
                    )

                # Thống kê nhóm.
                st.markdown("#### Thống kê theo nhóm rác")

                class_counts = pd.Series(
                    [d["class_name"] for d in detections]
                ).value_counts()

                chart_col, table_col = st.columns([0.8, 1.2])

                with chart_col:
                    st.bar_chart(class_counts)

                with table_col:
                    st.dataframe(
                        class_counts.rename_axis("Nhóm").reset_index(
                            name="Số lượng"
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                # Đánh giá.
                st.markdown("#### Đánh giá kết quả")

                ev_cols = st.columns(3)

                ev_data = [
                    ("NHÓM CHÍNH", evaluation.get("nhom_chinh", "—")),
                    (
                        "CONFIDENCE TRUNG BÌNH",
                        f'{evaluation.get("do_tin_cay_tb", 0):.1%}',
                    ),
                    (
                        "VẬT CẦN KIỂM TRA",
                        evaluation.get("so_vat_can_kiem_tra", 0),
                    ),
                ]

                for col, (label, value) in zip(ev_cols, ev_data):
                    with col:
                        metric_card(label, value)

                comments = evaluation.get("nhan_xet") or []

                if comments:
                    st.markdown("#### Nhận xét")

                    for line in comments:
                        st.markdown(f"- {line}")

                groups = evaluation.get("theo_nhom") or {}

                if groups:
                    group_rows = []

                    for name, value in groups.items():
                        group_rows.append({
                            "Nhóm": name,
                            "Số lượng": value.get("so_luong", 0),
                            "Tỉ lệ": f'{value.get("ty_le", 0):.1%}',
                            "Confidence TB": (
                                f'{value.get("do_tin_cay_tb", 0):.1%}'
                            ),
                            "Confidence thấp nhất": (
                                f'{value.get("do_tin_cay_thap_nhat", 0):.1%}'
                            ),
                        })

                    st.dataframe(
                        pd.DataFrame(group_rows),
                        use_container_width=True,
                        hide_index=True,
                    )

                guides = evaluation.get("huong_dan") or {}

                if guides:
                    with st.expander("♻️ Gợi ý xử lý rác thải"):

                        for group, guide in guides.items():
                            st.markdown(f"**{group}:** {guide}")

            else:
                st.info("Không phát hiện vật thể nào trong ảnh này.")

    # -------------------------------------------------
    # TẢI KẾT QUẢ
    # -------------------------------------------------

    st.divider()
    st.markdown("## Tải kết quả")

    csv_df = make_dataframe(results)

    if not csv_df.empty:

        st.download_button(
            "⬇️ Tải CSV chi tiết Roboflow + YOLO + Fusion",
            data=csv_df.to_csv(
                index=False,
                encoding="utf-8-sig",
            ).encode("utf-8-sig"),
            file_name="ecovision_hybrid_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # CSV tổng hợp theo ảnh.
    summary_rows = []

    for result in results:
        stats = result["stats"]

        summary_rows.append({
            "image": result["name"],
            "roboflow_count": len(result["roboflow"]),
            "yolo_count": len(result["yolo"]),
            "fused_count": len(result["detections"]),
            "agreement_count": stats.get("agreement_count", 0),
            "disagreement_count": stats.get("disagreement_count", 0),
            "review_count": stats.get("review_count", 0),
            "elapsed_seconds": round(result["elapsed"], 3),
        })

    summary_df = pd.DataFrame(summary_rows)

    st.download_button(
        "⬇️ Tải CSV tổng kết theo ảnh",
        data=summary_df.to_csv(
            index=False,
            encoding="utf-8-sig",
        ),
        file_name="ecovision_summary.csv",
        mime="text/csv",
        use_container_width=True,
    )

    # ZIP ảnh kết quả.
    archive_buffer = io.BytesIO()

    with zipfile.ZipFile(
        archive_buffer,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:

        for index, result in enumerate(results, 1):

            image_buffer = io.BytesIO()

            result["annotated"].save(
                image_buffer,
                format="PNG",
            )

            archive.writestr(
                f'{index:03d}_{result["name"]}.png',
                image_buffer.getvalue(),
            )

    st.download_button(
        "⬇️ Tải tất cả ảnh đã nhận diện (ZIP)",
        data=archive_buffer.getvalue(),
        file_name="ecovision_annotated_images.zip",
        mime="application/zip",
        use_container_width=True,
    )


# =====================================================
# ERRORS
# =====================================================

if errors:

    st.divider()
    st.warning(
        f"Có {len(errors)} ảnh không xử lý được."
    )

    for error in errors:
        st.error(
            f'{error["name"]}: {error["error"]}'
        )


# =====================================================
# EMPTY STATE
# =====================================================

if not uploaded_files and not results:

    st.info(
        "Hãy tải một hoặc nhiều ảnh lên để bắt đầu nhận diện."
    )

    st.markdown("""
    <div class="metric">
        <div class="metric-label">BẮT ĐẦU NHANH</div>
        <p>1. Chọn một hoặc nhiều ảnh JPG, PNG hoặc WEBP.</p>
        <p>2. Điều chỉnh ngưỡng confidence và kích thước ảnh.</p>
        <p>3. Nhấn Phân tích tất cả ảnh.</p>
        <p>4. Xem kết quả tổng hợp từ Roboflow và YOLO.</p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "EcoVision AI · Hybrid Roboflow + YOLO · "
    "Kết quả dự đoán có thể chưa chính xác tuyệt đối."
)