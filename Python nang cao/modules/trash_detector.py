
import math
import os
import sys
import tempfile
import unicodedata
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.decorators import measure_time

try:
    from modules.image_processor import ImageProcessor
except ImportError:
    try:
        from image_processor import ImageProcessor
    except ImportError:
        ImageProcessor = None


# =========================
# CẤU HÌNH
# =========================

WORKSPACE = "thanh-phuong-tf1ig"
WORKFLOW_ID = "general-segmentation-api-2"
GARBAGE_MODEL_ID = "garbage-classification-3/2"

YOLO_MODEL_PATH = PROJECT_ROOT / "Models" / "best_model.pt"

VAT_THE = {
    "plastic bottle": ("Nhựa", "Chai nhựa"),
    "crushed plastic bottle": ("Nhựa", "Chai nhựa bẹp"),
    "glass bottle": ("Thủy tinh", "Chai thủy tinh"),
    "aluminum can": ("Kim loại", "Lon nhôm"),
    "tin can": ("Kim loại", "Lon thiếc"),
    "metal can": ("Kim loại", "Lon kim loại"),
    "cardboard": ("Giấy", "Bìa cứng"),
    "paper": ("Giấy", "Giấy"),
    "stack of paper": ("Giấy", "Giấy"),
}

YOLO_CLASS_MAP = {
    "glass": ("Thủy tinh", "Chai thủy tinh"),
    "metal": ("Kim loại", "Kim loại"),
    "paper": ("Giấy", "Giấy"),
    "plastic": ("Nhựa", "Nhựa"),
    "waste": ("Khác", "Rác khác"),
}

MAU_NHOM = {
    "Nhựa": (33, 150, 243),
    "Thủy tinh": (0, 200, 150),
    "Kim loại": (255, 160, 0),
    "Giấy": (200, 90, 220),
    "Khác": (150, 150, 150),
}


# =========================
# HÀM HỖ TRỢ
# =========================

def _gop_nhom(ten_anh):
    t = str(ten_anh).strip().lower()

    if t == "plastic":
        return "Nhựa"
    if t == "paper":
        return "Giấy"
    if t == "metal":
        return "Kim loại"
    if t == "glass":
        return "Thủy tinh"

    if "glass_like_plastic" in t:
        return "Khác"
    if "glass" in t:
        return "Thủy tinh"
    if "plastic" in t:
        return "Nhựa"
    if "metal" in t or "can" in t:
        return "Kim loại"
    if "paper" in t or "cardboard" in t or "document" in t:
        return "Giấy"

    return "Khác"


def _sang_rgb(image):
    if isinstance(image, (str, os.PathLike)):
        image = Image.open(Path(image))

    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))

    if isinstance(image, np.ndarray):
        arr = image

        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)

        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(
                "Ảnh NumPy phải có dạng (cao, rộng, 3) hoặc (cao, rộng, 4)."
            )

        # Ảnh NumPy đầu vào được hiểu là BGR (OpenCV).
        arr = arr[..., :3][..., ::-1]
        return np.ascontiguousarray(arr.astype(np.uint8, copy=False))

    raise TypeError(
        "image phải là PIL.Image, numpy.ndarray hoặc đường dẫn ảnh."
    )


def _iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _overlap_min(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    giao = max(0, ix2 - ix1) * max(0, iy2 - iy1)

    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))

    return giao / min(area_a, area_b)


def _bo_dau(s):
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )


def _tai_font(size):
    for ten in (
        "arial.ttf",
        "segoeui.ttf",
        "DejaVuSans.ttf",
        "NotoSans-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(ten, size), True
        except OSError:
            continue

    return ImageFont.load_default(), False


def _lay_ten_yolo(names, class_id):
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))

    if isinstance(names, (list, tuple)):
        if 0 <= class_id < len(names):
            return str(names[class_id])

    return str(class_id)


# =========================
# TRASH DETECTOR
# =========================

class TrashDetector:

    def __init__(
        self,
        model_path=None,
        confidence_threshold=0.3,
        image_size=640,
        iou_threshold=0.5,
        dung_tien_xu_ly=True,
        api_key=None,
        api_url=None,
        load_yolo=True,
        yolo_min_confidence=0.10,
        fusion_iou_threshold=0.30,
        review_margin=0.15,
        source_weights=None,
    ):
        if not 0 <= confidence_threshold <= 1:
            raise ValueError(
                "confidence_threshold phải nằm trong khoảng 0 đến 1."
            )

        if not 0 <= yolo_min_confidence <= 1:
            raise ValueError(
                "yolo_min_confidence phải nằm trong khoảng 0 đến 1."
            )

        if image_size <= 0:
            raise ValueError("image_size phải lớn hơn 0.")

        if not 0 <= iou_threshold <= 1:
            raise ValueError("iou_threshold phải nằm trong khoảng 0 đến 1.")

        if not 0 <= fusion_iou_threshold <= 1:
            raise ValueError(
                "fusion_iou_threshold phải nằm trong khoảng 0 đến 1."
            )

        if review_margin < 0:
            raise ValueError("review_margin không được nhỏ hơn 0.")

        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.iou_threshold = iou_threshold

        # Ngưỡng YOLO riêng để hạn chế bỏ sót vật thể.
        self.yolo_min_confidence = yolo_min_confidence

        # Ngưỡng đối chiếu bounding box giữa hai nguồn.
        self.fusion_iou_threshold = fusion_iou_threshold

        # Nếu điểm bằng chứng hai nhãn quá gần nhau,
        # đánh dấu cần kiểm tra thủ công.
        self.review_margin = review_margin

        # Evidence weights rank predictions; they do not calibrate probabilities.
        self.source_weights = (
            {"Roboflow": 1.0, "YOLO": 1.0}
            if source_weights is None
            else dict(source_weights)
        )
        if any(
            name not in ("Roboflow", "YOLO")
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0
            for name, weight in self.source_weights.items()
        ):
            raise ValueError(
                "source_weights chỉ nhận trọng số không âm cho Roboflow/YOLO."
            )
        if not any(self.source_weights.values()):
            raise ValueError("Ít nhất một source weight phải lớn hơn 0.")

        self.processor = (
            ImageProcessor(target_size=image_size)
            if dung_tien_xu_ly and ImageProcessor is not None
            else None
        )

        # -------------------------
        # Khởi tạo Roboflow
        # -------------------------

        self.api_key = api_key or os.environ.get("ROBOFLOW_API_KEY")

        self.client = None
        self.roboflow_error = None

        if self.api_key:
            try:
                from inference_sdk import (
                    InferenceConfiguration,
                    InferenceHTTPClient,
                )

                self.client = InferenceHTTPClient(
                    api_url=(
                        api_url
                        or os.environ.get(
                            "ROBOFLOW_API_URL",
                            "https://serverless.roboflow.com",
                        )
                    ),
                    api_key=self.api_key,
                ).configure(
                    InferenceConfiguration(api_key_transport="header")
                )

            except Exception as e:
                self.roboflow_error = str(e)
        else:
            self.roboflow_error = "Chưa đặt ROBOFLOW_API_KEY."

        # -------------------------
        # Khởi tạo YOLO
        # -------------------------

        self.yolo_model = None
        self.yolo_error = None

        self.yolo_path = Path(model_path) if model_path else YOLO_MODEL_PATH

        if load_yolo:
            try:
                if not self.yolo_path.is_absolute():
                    self.yolo_path = PROJECT_ROOT / self.yolo_path

                if not self.yolo_path.is_file():
                    raise FileNotFoundError(
                        f"Không tìm thấy YOLO weights: {self.yolo_path}"
                    )

                from ultralytics import YOLO

                self.yolo_model = YOLO(str(self.yolo_path))

                print(f"[YOLO] Đã tải model: {self.yolo_path}")

            except Exception as e:
                self.yolo_error = str(e)
                print(f"[YOLO] Model could not be loaded: {e}")

    # =========================
    # TIỀN XỬ LÝ VÀ TỌA ĐỘ
    # =========================

    def _hinh_hoc(self, cao, rong):
        if self.processor is None:
            return 1.0, 0, 0

        t = self.processor.target_size
        scale = min(t / cao, t / rong)

        rh = max(1, round(cao * scale))
        rw = max(1, round(rong * scale))

        return scale, (t - rw) // 2, (t - rh) // 2

    def _chuan_hoa_bbox(self, bbox, rong, cao):
        x1, y1, x2, y2 = bbox

        return [
            int(max(0, min(rong, round(x1)))),
            int(max(0, min(cao, round(y1)))),
            int(max(0, min(rong, round(x2)))),
            int(max(0, min(cao, round(y2)))),
        ]

    # =========================
    # NHẬN DIỆN ROBOFLOW
    # =========================

    def _roboflow_detect(self, anh_gui, cao, rong, nguong, scale, le_trai, le_tren):
        if self.client is None:
            raise RuntimeError(self.roboflow_error or "Roboflow chưa sẵn sàng.")

        detections = []

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".jpg",
        ) as tmp:
            duong_dan = tmp.name

        try:
            Image.fromarray(anh_gui).save(
                duong_dan,
                format="JPEG",
                quality=95,
            )

            workflow_result = self.client.run_workflow(
                workspace_name=WORKSPACE,
                workflow_id=WORKFLOW_ID,
                images={"image": duong_dan},
                parameters={
                    "classes": (
                        "plastic, paper, stack of paper, "
                        "documents, metal, glass"
                    )
                },
            )

            ket_qua = (
                workflow_result[0]
                if isinstance(workflow_result, list)
                else workflow_result
            )

            # Tách ba luồng Roboflow.
            prediction_block = ket_qua.get("predictions", {})
            sam3 = (
                prediction_block.get("predictions", [])
                if isinstance(prediction_block, dict)
                else []
            )

            model_block = ket_qua.get("model_output", {})
            universe = (
                model_block.get("predictions", [])
                if isinstance(model_block, dict)
                else []
            )

            garbage = []

            try:
                garbage_result = self.client.infer(
                    duong_dan,
                    model_id=GARBAGE_MODEL_ID,
                )
                garbage = garbage_result.get("predictions", [])

            except Exception as e:
                print(f"[Roboflow Garbage] Lỗi: {e}")

            print(f"[Roboflow] SAM3: {len(sam3)}")
            print(f"[Roboflow] Model output: {len(universe)}")
            print(f"[Roboflow] Garbage: {len(garbage)}")

            cac_nguon = [
                ("SAM3", sam3),
                ("Model output", universe),
                ("Garbage", garbage),
            ]

            for ten_nguon, predictions in cac_nguon:
                for p in predictions:
                    try:
                        confidence = float(p.get("confidence", 0))

                        if confidence < nguong:
                            continue

                        x = p.get("x")
                        y = p.get("y")
                        w = p.get("width")
                        h = p.get("height")

                        if None in (x, y, w, h):
                            continue

                        x, y, w, h = map(float, (x, y, w, h))

                        if w <= 0 or h <= 0:
                            continue

                        if w * h < 0.001 * anh_gui.shape[1] * anh_gui.shape[0]:
                            continue

                        # Roboflow trả về tâm và kích thước bbox.
                        x1 = (x - w / 2 - le_trai) / scale
                        y1 = (y - h / 2 - le_tren) / scale
                        x2 = (x + w / 2 - le_trai) / scale
                        y2 = (y + h / 2 - le_tren) / scale

                        bbox = self._chuan_hoa_bbox(
                            [x1, y1, x2, y2],
                            rong,
                            cao,
                        )

                        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                            continue

                        ten_lop = str(p.get("class", "unknown")).strip().lower()
                        nhom = _gop_nhom(ten_lop)
                        ten_vn = VAT_THE.get(ten_lop, (nhom, nhom))[1]

                        detections.append({
                            "class_name": nhom,
                            "vat_the": ten_vn,
                            "confidence": confidence,
                            "bbox": bbox,
                            "source": "Roboflow",
                            "source_detail": ten_nguon,
                            "raw_class": ten_lop,
                        })

                    except (TypeError, ValueError, KeyError):
                        continue

        finally:
            if os.path.exists(duong_dan):
                os.remove(duong_dan)

        return self._loc_trung_cung_nguon(detections)

    # =========================
    # NHẬN DIỆN YOLO
    # =========================

    def _yolo_detect(self, rgb, nguong):
        if self.yolo_model is None:
            raise RuntimeError(self.yolo_error or "YOLO chưa được khởi tạo.")

        # Chuyển NumPy RGB thành PIL Image để Ultralytics
        # nhận đúng thứ tự kênh màu RGB.
        image_pil = Image.fromarray(np.ascontiguousarray(rgb))

        results = self.yolo_model.predict(
            source=image_pil,
            imgsz=self.image_size,
            conf=nguong,
            verbose=False,
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            names = result.names

            for box in result.boxes:
                try:
                    class_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())

                    if confidence < nguong:
                        continue

                    raw_class = _lay_ten_yolo(names, class_id)
                    raw_key = raw_class.strip().lower()

                    nhom, ten_vn = YOLO_CLASS_MAP.get(
                        raw_key,
                        (_gop_nhom(raw_key), raw_class),
                    )

                    xyxy = box.xyxy[0].cpu().numpy().tolist()
                    bbox = self._chuan_hoa_bbox(
                        xyxy,
                        rgb.shape[1],
                        rgb.shape[0],
                    )

                    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                        continue

                    detections.append({
                        "class_name": nhom,
                        "vat_the": ten_vn,
                        "confidence": confidence,
                        "bbox": bbox,
                        "source": "YOLO",
                        "source_detail": "YOLO local",
                        "raw_class": raw_class,
                    })

                except (TypeError, ValueError, IndexError):
                    continue

        return self._loc_trung_cung_nguon(detections)

    # =========================
    # LOẠI TRÙNG TRONG MỘT NGUỒN
    # =========================

    def _loc_trung_cung_nguon(self, vat):
        giu = []

        for v in sorted(
            vat,
            key=lambda d: d["confidence"],
            reverse=True,
        ):
            bi_loai = False
            can_thay_the = []

            for i, g in enumerate(giu):

                if v["class_name"] != g["class_name"]:
                    continue

                a = v["bbox"]
                b = g["bbox"]

                iou = _iou(a, b)
                overlap = _overlap_min(a, b)
                area_v = max(1, (a[2] - a[0]) * (a[3] - a[1]))
                area_g = max(1, (b[2] - b[0]) * (b[3] - b[1]))
                area_ratio = min(area_v, area_g) / max(area_v, area_g)

                center_v = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
                center_g = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                larger = a if area_v >= area_g else b
                width = max(1, larger[2] - larger[0])
                height = max(1, larger[3] - larger[1])
                center_distance = max(
                    abs(center_v[0] - center_g[0]) / width,
                    abs(center_v[1] - center_g[1]) / height,
                )

                if iou >= self.iou_threshold:
                    bi_loai = True
                    break

                if overlap < 0.65 or center_distance > 0.35:
                    continue

                if area_ratio < 0.15:
                    small = v if area_v < area_g else g
                    large = g if small is v else v
                    if (
                        overlap >= 0.90
                        and center_distance <= 0.25
                        and small["confidence"] <= large["confidence"] + 0.15
                    ):
                        if small is v:
                            bi_loai = True
                        else:
                            can_thay_the.append(i)
                        break
                    continue

                bi_loai = True
                break

            if not bi_loai:
                for i in reversed(can_thay_the):
                    giu.pop(i)

                giu.append(v)

        return giu

    
    # =========================
    # HYBRID SMART FUSION
    # =========================

    def _do_tuong_dong(self, a, b):
        """
        Đo mức độ tương đồng vị trí giữa hai bounding box.
        """
        iou = _iou(a["bbox"], b["bbox"])
        overlap = _overlap_min(a["bbox"], b["bbox"])

        return max(iou, overlap * 0.8)

    def _co_the_ghep(self, a, b):
        box_a = a["bbox"]
        box_b = b["bbox"]
        iou = _iou(box_a, box_b)
        if iou >= self.fusion_iou_threshold:
            return True

        overlap = _overlap_min(box_a, box_b)
        area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
        area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
        area_ratio = min(area_a, area_b) / max(area_a, area_b)
        larger = box_a if area_a >= area_b else box_b
        width = max(1, larger[2] - larger[0])
        height = max(1, larger[3] - larger[1])
        center_a = ((box_a[0] + box_a[2]) / 2, (box_a[1] + box_a[3]) / 2)
        center_b = ((box_b[0] + box_b[2]) / 2, (box_b[1] + box_b[3]) / 2)
        center_distance = max(
            abs(center_a[0] - center_b[0]) / width,
            abs(center_a[1] - center_b[1]) / height,
        )

        return (
            overlap >= 0.65
            and area_ratio >= 0.15
            and center_distance <= 0.35
        )

    def _cham_diem_nguon(self, item):
        """
        Điểm bằng chứng ban đầu của mỗi nguồn.

        Lưu ý: confidence của Roboflow và YOLO chưa được
        hiệu chuẩn chung, vì vậy điểm này chỉ là quy tắc
        lựa chọn tạm thời.
        """
        nguon = item["source"]

        trong_so = self.source_weights.get(nguon, 1.0)

        return float(item["confidence"]) * trong_so

    def _hop_nhat(self, roboflow, yolo):

        ket_qua = []
        roboflow_da_dung = set()
        yolo_da_dung = set()
        pairs = []

        for rf_index, rf in enumerate(roboflow):
            for yolo_index, yl in enumerate(yolo):
                if self._co_the_ghep(rf, yl):
                    pairs.append(
                        (self._do_tuong_dong(rf, yl), rf_index, yolo_index)
                    )

        for similarity, rf_index, yolo_index in sorted(
            pairs, key=lambda pair: pair[0], reverse=True
        ):
            if (
                rf_index in roboflow_da_dung
                or yolo_index in yolo_da_dung
            ):
                continue
            roboflow_da_dung.add(rf_index)
            yolo_da_dung.add(yolo_index)
            ket_qua.append(
                self._tao_ket_qua_fusion(
                    [roboflow[rf_index], yolo[yolo_index]],
                    similarity,
                )
            )

        for index, detection in enumerate(roboflow):
            if index not in roboflow_da_dung:
                ket_qua.append(self._tao_ket_qua_fusion([detection], 0.0))

        for index, detection in enumerate(yolo):
            if index not in yolo_da_dung:
                ket_qua.append(self._tao_ket_qua_fusion([detection], 0.0))

        return ket_qua

    def _tao_ket_qua_fusion(self, nhom, similarity=0.0):

        # Mỗi nguồn chỉ có một dự đoán trong nhóm.
        theo_nguon = {}

        for item in nhom:
            nguon = item["source"]

            if (
                nguon not in theo_nguon
                or item["confidence"] >
                theo_nguon[nguon]["confidence"]
            ):
                theo_nguon[nguon] = item

        dai_dien = list(theo_nguon.values())

        # Evidence weights rank predictions; they do not calibrate probabilities.
        diem_nhan = {}

        for item in dai_dien:
            nhan = item["class_name"]

            diem_nhan[nhan] = (
                diem_nhan.get(nhan, 0.0)
                + self._cham_diem_nguon(item)
            )

        # Pick a deterministic label using the configured evidence weights.
        xep_hang = sorted(
            diem_nhan.items(),
            key=lambda x: (-x[1], x[0]),
        )

        nhan_chon, diem_cao_nhat = xep_hang[0]

        diem_thu_hai = (
            xep_hang[1][1]
            if len(xep_hang) > 1
            else 0.0
        )

        bat_dong = len(diem_nhan) > 1

        can_kiem_tra = bat_dong

        ung_vien = [
            item for item in dai_dien
            if item["class_name"] == nhan_chon
        ]

        chon = max(
            ung_vien,
            key=self._cham_diem_nguon,
        )

        if len(dai_dien) == 2 and not bat_dong:
            ly_do = "Hai nguồn đồng thuận"
        elif bat_dong:
            if diem_cao_nhat - diem_thu_hai < self.review_margin:
                ly_do = (
                    "Hai nguồn bất đồng; điểm bằng chứng gần nhau, "
                    "cần kiểm tra thủ công"
                )
            else:
                ly_do = (
                    "Hai nguồn bất đồng; chọn theo trọng số bằng chứng "
                    "đã cấu hình, cần kiểm tra thủ công"
                )
        else:
            ly_do = "Chỉ có một nguồn phát hiện"

        return {
            "class_name": chon["class_name"],
            "vat_the": chon["vat_the"],
            "confidence": round(
                float(chon["confidence"]), 4
            ),
            "bbox": chon["bbox"],

            "source": " + ".join(
                sorted(theo_nguon.keys())
            ),
            "sources": sorted(theo_nguon.keys()),

            "agreement_count": sum(
                1 for item in dai_dien if item["class_name"] == nhan_chon
            ),
            "disagreement": bat_dong,
            "candidate_labels": sorted(diem_nhan.keys()),

            "confidence_by_source": {
                nguon: round(
                    float(item["confidence"]), 4
                )
                for nguon, item in theo_nguon.items()
            },

            "evidence_by_label": {
                nhan: round(float(diem), 4)
                for nhan, diem in diem_nhan.items()
            },

            "spatial_similarity": round(
                float(similarity), 4
            ),

            "needs_review": can_kiem_tra,
            "resolution_reason": ly_do,
        }


    # =========================
    # HÀM NHẬN DIỆN CHÍNH
    # =========================

    @measure_time
    def detect_detailed(self, image, confidence_threshold=None):

        nguong = (
            self.confidence_threshold
            if confidence_threshold is None
            else confidence_threshold
        )

        if not 0 <= nguong <= 1:
            raise ValueError(
                "Ngưỡng confidence phải từ 0 đến 1."
            )

        rgb = _sang_rgb(image)
        cao, rong = rgb.shape[:2]

        anh_gui = (
            self.processor.process(rgb)
            if self.processor is not None
            else rgb
        )

        scale, le_trai, le_tren = self._hinh_hoc(cao, rong)

        roboflow = []
        yolo = []
        errors = {}

        # Roboflow giữ ngưỡng theo cấu hình chung.
        try:
            roboflow = self._roboflow_detect(
                anh_gui,
                cao,
                rong,
                nguong,
                scale,
                le_trai,
                le_tren,
            )

        except Exception as e:
            errors["Roboflow"] = str(e)
            print(f"[Roboflow] Lỗi nhận diện: {e}")

        # YOLO có ngưỡng riêng để hạn chế bỏ sót.
        yolo_nguong = self.yolo_min_confidence

        try:
            yolo = self._yolo_detect(
                rgb,
                yolo_nguong,
            )

        except Exception as e:
            errors["YOLO"] = str(e)
            print(f"[YOLO] Lỗi nhận diện: {e}")

        fused = self._hop_nhat(
            roboflow,
            yolo,
        )

        so_dong_thuan = sum(
            1 for item in fused
            if item["agreement_count"] >= 2
            and not item["disagreement"]
        )

        so_bat_dong = sum(
            1 for item in fused
            if item["disagreement"]
        )

        so_can_kiem_tra = sum(
            1 for item in fused
            if item.get("needs_review", False)
        )

        return {
            "roboflow": roboflow,
            "yolo": yolo,
            "fused": fused,

            "stats": {
                "roboflow_count": len(roboflow),
                "yolo_count": len(yolo),
                "fused_count": len(fused),
                "agreement_count": so_dong_thuan,
                "disagreement_count": so_bat_dong,
                "review_count": so_can_kiem_tra,
                "yolo_threshold": yolo_nguong,
            },

            "errors": errors,
        }
    def detect(self, image, confidence_threshold=None):
        """
        Giữ tương thích với code cũ.
        Trả về danh sách vật thể sau Smart Fusion.
        """
        result = self.detect_detailed(
            image,
            confidence_threshold=confidence_threshold,
        )
        return result["fused"]

    # =========================
    # VẼ KẾT QUẢ
    # =========================

    @staticmethod
    def ve_ket_qua(image, detections):
        anh = Image.fromarray(_sang_rgb(image))
        d = ImageDraw.Draw(anh)

        w_anh = anh.width
        font, co_dau = _tai_font(max(14, w_anh // 40))
        day = max(2, w_anh // 300)

        for det in detections:
            if not det.get("bbox"):
                continue

            x1, y1, x2, y2 = det["bbox"]

            mau = MAU_NHOM.get(
                det["class_name"],
                MAU_NHOM["Khác"],
            )

            d.rectangle(
                [x1, y1, x2, y2],
                outline=mau,
                width=day,
            )

            nhan = (
                f'{det["vat_the"]} '
                f'{det["confidence"]:.0%}'
            )

            if det.get("disagreement"):
                nhan += " (?)"

            if not co_dau:
                nhan = _bo_dau(nhan)

            hop = d.textbbox(
                (x1, y1),
                nhan,
                font=font,
            )

            cao_nhan = hop[3] - hop[1] + 6
            rong_nhan = hop[2] - hop[0] + 8

            y_nhan = (
                y1 - cao_nhan
                if y1 - cao_nhan >= 0
                else y1
            )

            x_nhan = max(
                0,
                min(x1, w_anh - rong_nhan),
            )

            d.rectangle(
                [
                    x_nhan,
                    y_nhan,
                    x_nhan + rong_nhan,
                    y_nhan + cao_nhan,
                ],
                fill=mau,
            )

            d.text(
                (x_nhan + 4, y_nhan + 2),
                nhan,
                fill="white",
                font=font,
            )

        return anh
