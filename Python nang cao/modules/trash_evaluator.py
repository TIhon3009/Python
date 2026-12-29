
"""
TrashEvaluator: đánh giá kết quả của TrashDetector.

Hỗ trợ kết quả Hybrid Roboflow + YOLO.
Không phụ thuộc Streamlit hoặc Roboflow.

Đầu vào:
    {
        "class_name": "Nhựa",
        "confidence": 0.84,
        "sources": ["Roboflow", "YOLO"],
        "disagreement": False,
        "needs_review": False
    }

Các trường Hybrid là tùy chọn để tương thích code cũ.
"""


from collections import defaultdict
from typing import Any, Dict, List, Optional


class TrashEvaluator:

    NGUONG_CAO = 0.70
    NGUONG_TRUNG_BINH = 0.50

    HUONG_DAN = {
        "Nhựa": (
            "Kiểm tra ký hiệu vật liệu, làm sạch nếu cần và phân loại "
            "theo quy định thu gom tại địa phương."
        ),
        "Thủy tinh": (
            "Thu gom riêng. Nếu bị vỡ, cần đóng gói an toàn để tránh "
            "gây thương tích."
        ),
        "Kim loại": (
            "Phân loại riêng, kiểm tra vật sắc nhọn và làm sạch nếu cần "
            "trước khi đưa đi thu gom."
        ),
        "Giấy": (
            "Giữ giấy khô, phân loại riêng. Giấy dính nhiều dầu mỡ "
            "hoặc bị nhiễm bẩn có thể không phù hợp để tái chế."
        ),
        "Khác": (
            "Chưa có hướng dẫn phân loại cụ thể. Cần kiểm tra vật thể "
            "trước khi quyết định cách xử lý."
        )
    }

    def __init__(
        self,
        nguong_cao: float = NGUONG_CAO,
        nguong_trung_binh: float = NGUONG_TRUNG_BINH,
    ) -> None:

        if not 0.0 <= nguong_trung_binh <= nguong_cao <= 1.0:
            raise ValueError(
                "Cần 0 <= nguong_trung_binh <= nguong_cao <= 1."
            )

        self.nguong_cao = nguong_cao
        self.nguong_trung_binh = nguong_trung_binh

    # ==================================================
    # MỨC ĐỘ TIN CẬY
    # ==================================================

    def muc_tin_cay(self, diem: float) -> str:

        if diem >= self.nguong_cao:
            return "Cao"

        if diem >= self.nguong_trung_binh:
            return "Trung bình"

        return "Thấp"

    # ==================================================
    # ĐÁNH GIÁ KẾT QUẢ
    # ==================================================

    def evaluate(
        self,
        detections: List[Dict[str, Any]]
    ) -> Dict[str, Any]:

        tong = len(detections)

        if tong == 0:
            return {
                "tong_so": 0,
                "theo_nhom": {},
                "nhom_chinh": None,
                "do_tin_cay_tb": 0.0,
                "muc_tin_cay": "Không có dữ liệu",
                "so_vat_can_kiem_tra": 0,
                "so_vat_bat_dong": 0,
                "so_vat_dong_thuan": 0,
                "nhan_xet": [
                    "Không phát hiện vật thể nào. "
                    "Hãy thử ảnh rõ hơn hoặc giảm ngưỡng độ tin cậy."
                ],
                "huong_dan": {},
            }

        diem_theo_nhom = defaultdict(list)

        # Thống kê từng nhóm
        for d in detections:

            nhom = d.get("class_name", "Khác")
            confidence = float(d.get("confidence", 0.0))

            diem_theo_nhom[nhom].append(confidence)

        theo_nhom = {}

        for nhom, ds in diem_theo_nhom.items():

            theo_nhom[nhom] = {
                "so_luong": len(ds),
                "ty_le": round(len(ds) / tong, 4),
                "do_tin_cay_tb": round(sum(ds) / len(ds), 4),
                "do_tin_cay_thap_nhat": round(min(ds), 4),
            }

        # Nhóm xuất hiện nhiều nhất
        nhom_chinh = max(
            theo_nhom,
            key=lambda n: (
                theo_nhom[n]["so_luong"],
                theo_nhom[n]["do_tin_cay_tb"]
            ),
        )

        tat_ca = [
            float(d.get("confidence", 0.0))
            for d in detections
        ]

        tb = sum(tat_ca) / tong

        # Confidence thấp cần kiểm tra
        so_confidence_thap = sum(
            1 for x in tat_ca
            if x < self.nguong_trung_binh
        )

        # Thống kê thông tin Hybrid
        so_bat_dong = sum(
            1 for d in detections
            if d.get("disagreement", False)
        )

        so_dong_thuan = sum(
            1 for d in detections
            if (
                len(d.get("sources", [])) >= 2
                and not d.get("disagreement", False)
            )
        )

        # Một vật thể chỉ được đếm một lần dù vừa
        # confidence thấp vừa bất đồng giữa hai nguồn.
        so_can_kiem_tra = sum(
            1 for d in detections
            if (
                float(d.get("confidence", 0.0))
                < self.nguong_trung_binh
                or d.get("needs_review", False)
                or d.get("disagreement", False)
            )
        )

        nhan_xet = self._nhan_xet(
            tong,
            theo_nhom,
            nhom_chinh,
            tb,
            so_can_kiem_tra,
        )

        if so_dong_thuan:
            nhan_xet.append(
                f"Có {so_dong_thuan} vật thể được cả hai nguồn nhận diện đồng thuận."
            )

        if so_bat_dong:
            nhan_xet.append(
                f"Có {so_bat_dong} vật thể mà Roboflow và YOLO đưa ra nhãn khác nhau."
            )

        if so_can_kiem_tra:
            nhan_xet.append(
                f"Tổng cộng {so_can_kiem_tra} vật thể cần kiểm tra lại."
            )

        return {
            "tong_so": tong,
            "theo_nhom": theo_nhom,
            "nhom_chinh": nhom_chinh,
            "do_tin_cay_tb": round(tb, 4),
            "muc_tin_cay": self.muc_tin_cay(tb),
            "so_vat_can_kiem_tra": so_can_kiem_tra,

            # Thông tin bổ sung cho Hybrid
            "so_vat_bat_dong": so_bat_dong,
            "so_vat_dong_thuan": so_dong_thuan,

            "nhan_xet": nhan_xet,

            "huong_dan": {
                n: self.HUONG_DAN[n]
                for n in theo_nhom
                if n in self.HUONG_DAN
            },
        }

    # ==================================================
    # NHẬN XÉT
    # ==================================================

    def _nhan_xet(
        self,
        tong,
        theo_nhom,
        nhom_chinh,
        tb,
        can_kiem_tra
    ) -> List[str]:

        ds = [
            f"Phát hiện {tong} vật thể thuộc {len(theo_nhom)} nhóm."
        ]

        if len(theo_nhom) == 1:

            ds.append(
                f"Tất cả đều thuộc nhóm {nhom_chinh}."
            )

        else:

            chi_tiet = ", ".join(
                f"{n}: {v['so_luong']}"
                for n, v in sorted(
                    theo_nhom.items(),
                    key=lambda kv: -kv[1]["so_luong"]
                )
            )

            ds.append(
                f"Nhóm xuất hiện nhiều nhất là {nhom_chinh} "
                f"({theo_nhom[nhom_chinh]['so_luong']}/{tong}). "
                f"Chi tiết: {chi_tiet}."
            )

        muc = self.muc_tin_cay(tb)

        ds.append(
            f"Độ tin cậy trung bình {tb:.0%} "
            f"(mức {muc.lower()})."
        )

        if can_kiem_tra:
            ds.append(
                "Có vật thể cần kiểm tra lại do độ tin cậy thấp "
                "hoặc hai nguồn nhận diện bất đồng."
            )

        if "Khác" in theo_nhom:
            ds.append(
                "Có vật chưa xếp được vào 4 nhóm chính (nhóm Khác)."
            )

        return ds

    # ==================================================
    # SO SÁNH VỚI NHÃN CHUẨN
    # ==================================================

    @staticmethod
    def so_voi_nhan_chuan(
        detections: List[Dict[str, Any]],
        nhan_dung: Optional[str]
    ) -> Optional[Dict[str, Any]]:

        """
        So kết quả với nhãn đúng do người dùng cung cấp.

        Lưu ý:
        Đây là phép kiểm tra sự xuất hiện của nhãn,
        không phải accuracy đầy đủ của object detection.
        """

        if not nhan_dung:
            return None

        cac_nhom = [
            d.get("class_name", "Khác")
            for d in detections
        ]

        return {
            "nhan_dung": nhan_dung,
            "co_phat_hien_dung": nhan_dung in cac_nhom,
            "chi_phat_hien_dung": (
                bool(cac_nhom)
                and all(n == nhan_dung for n in cac_nhom)
            ),
        }
