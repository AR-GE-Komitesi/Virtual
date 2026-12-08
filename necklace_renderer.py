"""
Vibranium Nano-Protocol — Pençe Kolye Renderer
═══════════════════════════════════════════════
MCU Black Panther vibranium pençe kolyesi.
7 krom fang (diş) — V-formasyoney, gradient shading, düzensiz aralıklar.
Omuz mesafesiyle orantılı ölçekleme, landmark smoothing ile stabilite.
"""

import cv2
import numpy as np
import config as cfg


class NecklaceRenderer:
    """MCU Black Panther pençe kolye render motoru — 7 krom fang."""

    def __init__(self):
        self._smooth_buffer = []
        self._smooth_count = 4

    def render(self, layer: np.ndarray, landmarks_px: np.ndarray,
               h: int, w: int):
        """
        Pençe kolyeyi layer üzerine çizer.
        7 fang: merkez 3 yakın, kenarlar giderek açılır.
        Gradient shading: üst kenar highlight, alt gövde koyu.
        """
        if landmarks_px is None:
            return

        lm = self._smooth_landmarks(landmarks_px)

        ls = cfg.LM_LEFT_SHOULDER
        rs = cfg.LM_RIGHT_SHOULDER
        ml = cfg.LM_MOUTH_LEFT
        mr = cfg.LM_MOUTH_RIGHT

        if not all(lm[i, 3] > 0.4 for i in [ls, rs, ml, mr]):
            return

        l_sh = np.array([lm[ls, 0], lm[ls, 1]])
        r_sh = np.array([lm[rs, 0], lm[rs, 1]])
        shoulder_mid = (l_sh + r_sh) * 0.5

        mouth_mid = np.array([
            (lm[ml, 0] + lm[mr, 0]) * 0.5,
            (lm[ml, 1] + lm[mr, 1]) * 0.5
        ])

        necklace_center = shoulder_mid * 0.65 + mouth_mid * 0.35

        shoulder_dist = max(30.0, np.linalg.norm(l_sh - r_sh))
        scale = shoulder_dist / 120.0

        necklace_width = shoulder_dist * 0.50

        n_teeth = cfg.NECKLACE_TOOTH_COUNT
        tooth_h_base = cfg.NECKLACE_TOOTH_HEIGHT * scale
        tooth_w_base = cfg.NECKLACE_TOOTH_WIDTH * scale

        dir_vec = r_sh - l_sh
        dir_norm = dir_vec / max(1.0, np.linalg.norm(dir_vec))

        perp_vec = np.array([-dir_norm[1], dir_norm[0]])
        if perp_vec[1] < 0:
            perp_vec = -perp_vec

        center_idx = n_teeth // 2

        # Düzensiz aralıklar: merkez 3 yakın, kenarlar açık
        # normalized positions [-0.5 ... 0.5] — non-uniform
        positions_t = []
        for i in range(n_teeth):
            raw_t = (i / max(1, n_teeth - 1)) - 0.5
            # Merkeze yakın olanları sıkıştır
            dist_from_center = abs(i - center_idx) / max(1, center_idx)
            # Kübik sıkıştırma
            sign = 1 if raw_t >= 0 else -1
            compressed = sign * (abs(raw_t) ** 0.75) * 0.5 / (0.5 ** 0.75)
            positions_t.append(compressed)

        for i, t in enumerate(positions_t):
            base_pos = necklace_center + dir_norm * t * necklace_width

            dist_from_center = abs(i - center_idx) / max(1, center_idx)
            size_factor = 1.0 - dist_from_center * 0.55

            tooth_h = max(3, int(tooth_h_base * size_factor))
            tooth_w = max(2, int(tooth_w_base * size_factor))

            # 5-noktalı fang (trapezoid üst + sivri alt)
            top_l = base_pos - dir_norm * (tooth_w * 0.5) - perp_vec * 1
            top_r = base_pos + dir_norm * (tooth_w * 0.5) - perp_vec * 1
            mid_l = base_pos - dir_norm * (tooth_w * 0.35) + perp_vec * (tooth_h * 0.5)
            mid_r = base_pos + dir_norm * (tooth_w * 0.35) + perp_vec * (tooth_h * 0.5)
            tip = base_pos + perp_vec * tooth_h

            pts = np.array([
                [int(top_l[0]), int(top_l[1])],
                [int(top_r[0]), int(top_r[1])],
                [int(mid_r[0]), int(mid_r[1])],
                [int(tip[0]), int(tip[1])],
                [int(mid_l[0]), int(mid_l[1])],
            ], dtype=np.int32)

            # Sınır kontrolü
            if (np.any(pts[:, 0] < 0) or np.any(pts[:, 0] >= w) or
                    np.any(pts[:, 1] < 0) or np.any(pts[:, 1] >= h)):
                continue

            # Gradient shading: alt gövde koyu
            cv2.fillPoly(layer, [pts], cfg.NECKLACE_BODY_COLOR, cv2.LINE_AA)

            # Üst yarı highlight trapezoid overlay
            highlight_pts = np.array([
                [int(top_l[0]), int(top_l[1])],
                [int(top_r[0]), int(top_r[1])],
                [int(mid_r[0]), int(mid_r[1])],
                [int(mid_l[0]), int(mid_l[1])],
            ], dtype=np.int32)
            cv2.fillPoly(layer, [highlight_pts], cfg.NECKLACE_INNER_COLOR, cv2.LINE_AA)

            # Kenar çizgisi
            cv2.polylines(layer, [pts], isClosed=True,
                          color=cfg.NECKLACE_COLOR,
                          thickness=1, lineType=cv2.LINE_AA)

        # Kolye üst bant — hafif kavisli (3 noktalı polyline)
        line_start = necklace_center - dir_norm * necklace_width * 0.52
        line_end = necklace_center + dir_norm * necklace_width * 0.52
        line_mid = necklace_center + perp_vec * (-2)  # hafif yukarı kavis
        band_pts = np.array([
            [int(line_start[0]), int(line_start[1])],
            [int(line_mid[0]), int(line_mid[1])],
            [int(line_end[0]), int(line_end[1])],
        ], dtype=np.int32)
        cv2.polylines(layer, [band_pts], isClosed=False,
                      color=cfg.NECKLACE_EDGE_COLOR, thickness=1,
                      lineType=cv2.LINE_AA)

    def _smooth_landmarks(self, landmarks_px: np.ndarray) -> np.ndarray:
        """4-frame hareketli ortalama ile landmark stabilize."""
        self._smooth_buffer.append(landmarks_px.copy())
        if len(self._smooth_buffer) > self._smooth_count:
            self._smooth_buffer.pop(0)

        if len(self._smooth_buffer) == 1:
            return landmarks_px

        stacked = np.stack(self._smooth_buffer, axis=0)
        avg = np.mean(stacked[:, :, :2], axis=0)
        result = landmarks_px.copy()
        result[:, :2] = avg
        return result

    def reset(self):
        """Durumu sıfırla."""
        self._smooth_buffer = []
