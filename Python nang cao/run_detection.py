
"""
Chạy nhận diện rác hàng loạt bằng Hybrid Roboflow + YOLO.

Kết quả được lưu:
    results/automatic_run/<timestamp>/
        detection_summary.csv
        detection_details.csv
        annotated_images/

Trong đó:
    detection_summary.csv: tổng kết từng ảnh.
    detection_details.csv: từng vật thể theo Roboflow, YOLO và Fusion.
    annotated_images/: ảnh được vẽ kết quả Fusion.

Ví dụ:
    python run_detection.py --all
    python run_detection.py --limit 5 --conf 0.25
    python run_detection.py --limit 10 --seed 42 --save-images
    python run_detection.py --reference
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time

from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from modules.data_streamer import DataStreamer
from modules.trash_detector import TrashDetector
from modules.trash_evaluator import TrashEvaluator


ROOT = Path(__file__).resolve().parent


# ============================================================
# CẤU HÌNH THƯ MỤC ẢNH
# ============================================================

def _find_image_dir() -> Path:
    """Tìm thư mục ảnh thử nghiệm, hỗ trợ cả data và Data."""

    for name in ("data", "Data"):
        candidate = ROOT / name / "test_images"

        if candidate.is_dir():
            return candidate

    return ROOT / "data" / "test_images"


IMAGE_DIR = _find_image_dir()


# ============================================================
# NHÃN CHUẨN
# ============================================================

REFERENCE_LABELS = {
    "image_0001.jpg": "Thủy tinh",
    "image_0363.jpg": "Thủy tinh",
    "image_0726.jpg": "Nhựa",
    "image_1089.jpg": "Kim loại",
    "image_1452.jpg": "Giấy",
    "image_1814.jpg": "Giấy",
    "image_2177.jpeg": "Giấy",
    "image_2540.jpg": "Nhựa",
    "image_2903.jpg": "Nhựa",
    "image_3266.jpg": "Nhựa",
}


# ============================================================
# ĐỌC THAM SỐ
# ============================================================

def parse_args(
    argv: Sequence[str] | None = None
) -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Nhận diện rác hàng loạt bằng Roboflow + YOLO."
    )

    selection = parser.add_mutually_exclusive_group()

    selection.add_argument(
        "--all",
        action="store_true",
        help="Xử lý toàn bộ ảnh trong thư mục test_images.",
    )

    selection.add_argument(
        "--reference",
        action="store_true",
        help="Chỉ xử lý ảnh có nhãn chuẩn.",
    )

    selection.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Số ảnh lấy ngẫu nhiên (mặc định: 10).",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Hạt giống để lấy mẫu lặp lại được.",
    )

    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Lưu ảnh kết quả.",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.30,
        help="Ngưỡng confidence của Roboflow (mặc định: 0.30).",
    )

    parser.add_argument(
        "--yolo-conf",
        type=float,
        default=0.10,
        help="Ngưỡng confidence của YOLO (mặc định: 0.10).",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=800,
        help="Kích thước ảnh đầu vào (mặc định: 800).",
    )

    args = parser.parse_args(argv)

    if not 0 <= args.conf <= 1:
        parser.error("--conf phải nằm trong khoảng 0 đến 1.")

    if not 0 <= args.yolo_conf <= 1:
        parser.error("--yolo-conf phải nằm trong khoảng 0 đến 1.")

    if args.imgsz <= 0:
        parser.error("--imgsz phải lớn hơn 0.")

    return args


# ============================================================
# CHỌN ẢNH
# ============================================================

def select_images(
    args: argparse.Namespace
) -> tuple[list[Path], bool]:

    image_paths = list(
        DataStreamer(str(IMAGE_DIR)).stream()
    )

    if args.reference:

        by_name = {
            path.name.lower(): path
            for path in image_paths
        }

        found = [
            name
            for name in REFERENCE_LABELS
            if name.lower() in by_name
        ]

        missing = [
            name
            for name in REFERENCE_LABELS
            if name.lower() not in by_name
        ]

        if not found:
            raise FileNotFoundError(
                "Không tìm thấy ảnh có nhãn chuẩn trong: "
                f"{IMAGE_DIR}"
            )

        if missing:
            print(
                "Cảnh báo: bỏ qua các ảnh chưa có trong thư mục: "
                + ", ".join(missing),
                file=sys.stderr,
            )

        return [
            by_name[name.lower()]
            for name in found
        ], True

    if args.all:
        return image_paths, args.save_images

    if args.limit <= 0:
        raise ValueError("--limit phải lớn hơn 0.")

    selected = random.Random(args.seed).sample(
        image_paths,
        min(args.limit, len(image_paths)),
    )

    return selected, True


# ============================================================
# VẼ KẾT QUẢ
# ============================================================

def draw_detections(
    image: Any,
    detections: list[dict[str, Any]]
) -> Any:

    """
    Vẽ kết quả Fusion lên ảnh.

    Đầu vào và đầu ra đều là ảnh BGR của OpenCV.
    """

    ve = TrashDetector.ve_ket_qua(
        image,
        detections,
    )

    return np.ascontiguousarray(
        np.array(ve)[..., ::-1]
    )


# ============================================================
# HỖ TRỢ CSV
# ============================================================

def json_text(value: Any) -> str:
    """Chuyển dữ liệu phức tạp thành chuỗi JSON để lưu CSV."""

    return json.dumps(
        value,
        ensure_ascii=False,
        default=str,
    )


def detection_to_row(
    image_name: str,
    stage: str,
    detection: dict[str, Any],
) -> dict[str, Any]:

    """Chuyển một detection thành một dòng CSV."""

    return {
        "image": image_name,
        "stage": stage,
        "class_name": detection.get("class_name", ""),
        "vat_the": detection.get("vat_the", ""),
        "confidence": detection.get("confidence", ""),
        "bbox": json_text(detection.get("bbox")),
        "source": detection.get("source", ""),
        "sources": json_text(detection.get("sources", [])),
        "agreement_count": detection.get("agreement_count", ""),
        "disagreement": detection.get("disagreement", False),
        "candidate_labels": json_text(
            detection.get("candidate_labels", [])
        ),
        "confidence_by_source": json_text(
            detection.get("confidence_by_source", {})
        ),
        "evidence_by_label": json_text(
            detection.get("evidence_by_label", {})
        ),
        "needs_review": detection.get("needs_review", False),
        "resolution_reason": detection.get("resolution_reason", ""),
    }


DETAIL_FIELDS = [
    "image",
    "stage",
    "class_name",
    "vat_the",
    "confidence",
    "bbox",
    "source",
    "sources",
    "agreement_count",
    "disagreement",
    "candidate_labels",
    "confidence_by_source",
    "evidence_by_label",
    "needs_review",
    "resolution_reason",
]


SUMMARY_FIELDS = [
    "image",
    "expected_class",
    "predicted_classes",
    "expected_class_detected",
    "detection_count",
    "roboflow_count",
    "yolo_count",
    "fused_count",
    "agreement_count",
    "disagreement_count",
    "review_count",
    "average_confidence",
    "main_class",
    "confidence_level",
    "low_confidence_count",
    "roboflow_error",
    "yolo_error",
    "processing_seconds",
    "annotated_image",
]


# ============================================================
# CHẠY NHẬN DIỆN HÀNG LOẠT
# ============================================================

def run(args: argparse.Namespace) -> Path:

    if (
        not args.all
        and not args.reference
        and args.seed is None
    ):
        args.seed = random.SystemRandom().randrange(
            0,
            2**32,
        )

    image_paths, save_images = select_images(args)

    if not image_paths:
        raise ValueError(
            f"Không có ảnh trong thư mục: {IMAGE_DIR}"
        )

    output_dir = (
        ROOT
        / "results"
        / "automatic_run"
        / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    annotated_dir = output_dir / "annotated_images"

    if save_images:
        annotated_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # --------------------------------------------------------
    # KHỞI TẠO MODEL VÀ EVALUATOR
    # --------------------------------------------------------

    print("\n========== KHỞI TẠO HYBRID DETECTOR ==========")

    detector = TrashDetector(
        confidence_threshold=args.conf,
        image_size=args.imgsz,
        yolo_min_confidence=args.yolo_conf,
    )

    evaluator = TrashEvaluator()

    print(f"Roboflow confidence: {args.conf}")
    print(f"YOLO confidence: {args.yolo_conf}")
    print(f"Image size: {args.imgsz}")

    # --------------------------------------------------------
    # KHỞI TẠO BIẾN THỐNG KÊ
    # --------------------------------------------------------

    total_seconds = 0.0

    total_roboflow = 0
    total_yolo = 0
    total_fused = 0

    total_agreement = 0
    total_disagreement = 0
    total_review = 0

    reference_hits = 0
    reference_exact = 0
    reference_total = 0

    total_classes = Counter()

    summary_path = output_dir / "detection_summary.csv"
    details_path = output_dir / "detection_details.csv"

    # --------------------------------------------------------
    # MỞ CSV
    # --------------------------------------------------------

    with (
        summary_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as summary_file,
        details_path.open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as details_file,
    ):

        summary_writer = csv.DictWriter(
            summary_file,
            fieldnames=SUMMARY_FIELDS,
        )

        details_writer = csv.DictWriter(
            details_file,
            fieldnames=DETAIL_FIELDS,
        )

        summary_writer.writeheader()
        details_writer.writeheader()

        # ====================================================
        # DUYỆT TỪNG ẢNH
        # ====================================================

        for index, image_path in enumerate(
            image_paths,
            start=1,
        ):

            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(
                    f"Không đọc được ảnh: {image_path}"
                )

            print(
                f"\n[{index}/{len(image_paths)}] "
                f"Đang xử lý {image_path.name}"
            )

            # ------------------------------------------------
            # NHẬN DIỆN HYBRID
            # ------------------------------------------------

            started = time.perf_counter()

            result = detector.detect_detailed(
                image,
                confidence_threshold=args.conf,
            )

            elapsed = time.perf_counter() - started
            total_seconds += elapsed

            # ------------------------------------------------
            # LẤY KẾT QUẢ TỪNG NGUỒN
            # ------------------------------------------------

            roboflow_detections = result.get(
                "roboflow",
                [],
            )

            yolo_detections = result.get(
                "yolo",
                [],
            )

            fused_detections = result.get(
                "fused",
                [],
            )

            stats = result.get(
                "stats",
                {},
            )

            errors = result.get(
                "errors",
                {},
            )

            # ------------------------------------------------
            # ĐÁNH GIÁ KẾT QUẢ FUSION
            # ------------------------------------------------

            evaluation = evaluator.evaluate(
                fused_detections
            )

            # ------------------------------------------------
            # THỐNG KÊ NHÃN
            # ------------------------------------------------

            classes = [
                str(item.get("class_name", "Khác"))
                for item in fused_detections
            ]

            class_counts = Counter(classes)

            total_classes.update(class_counts)

            expected = REFERENCE_LABELS.get(
                image_path.name.lower()
            )

            expected_detected = (
                expected in classes
                if expected is not None
                else None
            )

            if expected is not None:

                reference_total += 1

                reference_hits += int(
                    bool(expected_detected)
                )

                reference_exact += int(
                    bool(classes)
                    and all(c == expected for c in classes)
                )

            # ------------------------------------------------
            # THỐNG KÊ HYBRID
            # ------------------------------------------------

            roboflow_count = len(
                roboflow_detections
            )

            yolo_count = len(
                yolo_detections
            )

            fused_count = len(
                fused_detections
            )

            agreement_count = stats.get(
                "agreement_count",
                evaluation["so_vat_dong_thuan"],
            )

            disagreement_count = stats.get(
                "disagreement_count",
                evaluation["so_vat_bat_dong"],
            )

            review_count = stats.get(
                "review_count",
                evaluation["so_vat_can_kiem_tra"],
            )

            total_roboflow += roboflow_count
            total_yolo += yolo_count
            total_fused += fused_count

            total_agreement += agreement_count
            total_disagreement += disagreement_count
            total_review += review_count

            # ------------------------------------------------
            # LƯU CHI TIẾT TỪNG NGUỒN VÀ FUSION
            # ------------------------------------------------

            stages = [
                ("Roboflow", roboflow_detections),
                ("YOLO", yolo_detections),
                ("Fusion", fused_detections),
            ]

            for stage_name, stage_detections in stages:

                for detection in stage_detections:

                    details_writer.writerow(
                        detection_to_row(
                            image_path.name,
                            stage_name,
                            detection,
                        )
                    )

            # ------------------------------------------------
            # LƯU ẢNH FUSION
            # ------------------------------------------------

            annotated_name = ""

            if save_images:

                annotated_name = (
                    f"annotated_{image_path.name}"
                )

                annotated = draw_detections(
                    image.copy(),
                    fused_detections,
                )

                annotated_path = (
                    annotated_dir / annotated_name
                )

                if not cv2.imwrite(
                    str(annotated_path),
                    annotated,
                ):
                    raise OSError(
                        "Không lưu được ảnh: "
                        f"{annotated_path}"
                    )

            # ------------------------------------------------
            # LƯU TỔNG KẾT TỪNG ẢNH
            # ------------------------------------------------

            summary_writer.writerow({

                "image": image_path.name,

                "expected_class": expected or "",

                "predicted_classes": "; ".join(classes),

                "expected_class_detected": (
                    expected_detected
                    if expected_detected is not None
                    else ""
                ),

                "detection_count": fused_count,

                "roboflow_count": roboflow_count,

                "yolo_count": yolo_count,

                "fused_count": fused_count,

                "agreement_count": agreement_count,

                "disagreement_count": disagreement_count,

                "review_count": review_count,

                "average_confidence": evaluation[
                    "do_tin_cay_tb"
                ],

                "main_class": evaluation[
                    "nhom_chinh"
                ] or "",

                "confidence_level": evaluation[
                    "muc_tin_cay"
                ],

                "low_confidence_count": evaluation[
                    "so_vat_can_kiem_tra"
                ],

                "roboflow_error": str(
                    errors.get("roboflow", "")
                ),

                "yolo_error": str(
                    errors.get("yolo", "")
                ),

                "processing_seconds": f"{elapsed:.4f}",

                "annotated_image": annotated_name,
            })

            # ------------------------------------------------
            # HIỂN THỊ TIẾN TRÌNH
            # ------------------------------------------------

            class_summary = (
                ", ".join(
                    f"{name}: {count}"
                    for name, count in sorted(
                        class_counts.items()
                    )
                )
                if class_counts
                else "Không phát hiện vật nào"
            )

            print(
                f"  Roboflow : {roboflow_count} vật"
            )

            print(
                f"  YOLO     : {yolo_count} vật"
            )

            print(
                f"  Fusion   : {fused_count} vật"
            )

            print(
                f"  Đồng thuận: {agreement_count} | "
                f"Bất đồng: {disagreement_count} | "
                f"Cần kiểm tra: {review_count}"
            )

            print(
                f"  Kết quả  : {class_summary}"
            )

            print(
                f"  Confidence trung bình: "
                f"{evaluation['do_tin_cay_tb']:.2%}"
            )

            print(
                f"  Thời gian: {elapsed:.3f}s"
            )

            if errors:
                for source, error in errors.items():
                    if error:
                        print(
                            f"  Cảnh báo {source}: {error}"
                        )

    # ========================================================
    # TỔNG KẾT TOÀN BỘ LẦN CHẠY
    # ========================================================

    print("\n========== TỔNG KẾT HYBRID ==========")

    print(f"Số ảnh đã xử lý: {len(image_paths)}")

    print(f"Tổng Roboflow: {total_roboflow}")

    print(f"Tổng YOLO: {total_yolo}")

    print(f"Tổng Fusion: {total_fused}")

    print(f"Tổng đồng thuận: {total_agreement}")

    print(f"Tổng bất đồng: {total_disagreement}")

    print(f"Tổng cần kiểm tra: {total_review}")

    print("\nPhân bố vật thể sau Fusion:")

    if total_classes:

        for name, count in total_classes.most_common():

            print(f"  {name}: {count}")

    else:
        print("  Không phát hiện vật thể.")

    print("\n========== THỜI GIAN ==========")

    print(
        f"Tổng thời gian nhận diện: "
        f"{total_seconds:.2f}s"
    )

    print(
        f"Thời gian trung bình mỗi ảnh: "
        f"{total_seconds / len(image_paths):.2f}s"
    )

    # ========================================================
    # KẾT QUẢ NHÃN CHUẨN
    # ========================================================

    if reference_total:

        print("\n========== ĐÁNH GIÁ THEO NHÃN CHUẨN ==========")

        print(
            f"Phát hiện có nhóm đúng: "
            f"{reference_hits}/{reference_total}"
        )

        print(
            f"Chỉ phát hiện đúng nhóm: "
            f"{reference_exact}/{reference_total}"
        )

        print(
            "Lưu ý: Đây là phép so sánh nhãn ở mức ảnh, "
            "không phải Accuracy/Precision/Recall đầy đủ "
            "của Object Detection."
        )

    # ========================================================
    # ĐƯỜNG DẪN KẾT QUẢ
    # ========================================================

    print("\n========== FILE KẾT QUẢ ==========")

    print(f"Thư mục: {output_dir}")

    print(f"CSV tổng kết: {summary_path}")

    print(f"CSV chi tiết: {details_path}")

    if save_images:
        print(f"Ảnh Fusion: {annotated_dir}")

    if not args.all and not args.reference:
        print(f"Hạt giống lấy mẫu: {args.seed}")

    return output_dir


# ============================================================
# MAIN
# ============================================================

def main() -> int:

    try:

        args = parse_args()

        run(args)

    except (
        FileNotFoundError,
        NotADirectoryError,
        OSError,
        ValueError,
        RuntimeError,
    ) as error:

        print(
            f"Lỗi: {error}",
            file=sys.stderr,
        )

        return 1

    except KeyboardInterrupt:

        print(
            "\nĐã dừng chương trình.",
            file=sys.stderr,
        )

        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
