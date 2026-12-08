"""
Vibranium Nano-Protocol — Panther Kask Renderer
════════════════════════════════════════════════
MCU Black Panther kask/maske efektleri:
  - Kedi kulakları (küçük, incelikli — baş yüksekliğinin %8'i)
  - Dar çekik göz yarıkları (10:1 oran, 2 katmanlı — socket + slit)
  - Burun sırtı çizgisi
  - Alın panel çizgileri (hafif kavisli)
  - Çene hattı konturu

Tüm çizimler ROI-bazlı — tam frame kopyası yok.
"""

import math
import cv2
import numpy as np
import config as cfg


class HelmetRenderer:
    """MCU Black Panther kask görsel efekt motoru."""

    def __init__(self):
        self._smooth_buffer = []
        self._smooth_count = 3

    def render(self, layer: np.ndarray, landmarks_px: np.ndarray,
               h: int, w: int, coverage: float):
        """Kask efektlerini layer üzerine çizer."""
        if landmarks_px is None:
            return

        lm = self._smooth_landmarks(landmarks_px)

        if not self._vis_ok(lm, cfg.LM_LEFT_SHOULDER, cfg.LM_RIGHT_SHOULDER):
            return
        scale = self._shoulder_dist(lm)
        if scale < 20:
            return

        if coverage > 0.50:
            self._draw_nose_ridge(layer, lm, scale, h, w)
            self._draw_forehead_lines(layer, lm, scale, h, w)

        if coverage > 0.65:
            self._draw_eye_slits(layer, lm, scale, h, w, coverage)
            self._draw_chin_line(layer, lm, scale, h, w)

        if coverage > 0.80:
            self._draw_cat_ears(layer, lm, scale, h, w)

    # ─────────────────────────────────────────────────────────
    #  Kedi Kulakları — küçük, incelikli
    # ─────────────────────────────────────────────────────────

    def _draw_cat_ears(self, layer: np.ndarray, lm: np.ndarray,
                       scale: float, h: int, w: int):
        """Baş üstünde küçük kedi kulak çıkıntıları — %8 baş yüksekliği."""
        for ear_idx, is_left in [(cfg.LM_LEFT_EAR, True),
                                  (cfg.LM_RIGHT_EAR, False)]:
            if lm[ear_idx, 3] < 0.4:
                continue

            ex, ey = int(lm[ear_idx, 0]), int(lm[ear_idx, 1])

            # Kulak boyutu — ölçeğe bağlı, küçük
            ear_h = int(cfg.HELMET_EAR_HEIGHT * scale / 120)
            ear_w = int(cfg.HELMET_EAR_WIDTH * scale / 120)
            ear_h = max(5, min(ear_h, 16))
            ear_w = max(3, min(ear_w, 10))

            inward = 4 if is_left else -4
            base_x = ex + inward

            # 5-noktalı polygon (hafif konkav yanlar, yumuşak tepe)
            tip = (base_x + (3 if is_left else -3), ey - ear_h)
            upper_l = (base_x - ear_w // 2, ey - int(ear_h * 0.3))
            upper_r = (base_x + ear_w // 2, ey - int(ear_h * 0.3))
            base_l = (base_x - ear_w // 2 - 1, ey)
            base_r = (base_x + ear_w // 2 + 1, ey)

            pts = np.array([base_l, upper_l, tip, upper_r, base_r], dtype=np.int32)

            # Dolgu — çevreleyen suit yüzeyinin ortalama renginden al
            # Güvenli ROI sampling
            sy = max(0, ey - 5)
            sx = max(0, ex - 5)
            roi = layer[sy:sy + 10, sx:sx + 10]
            if roi.size > 0:
                avg_color = tuple(int(c) for c in roi.mean(axis=(0, 1)))
            else:
                avg_color = (14, 12, 16)

            cv2.fillPoly(layer, [pts], avg_color, cv2.LINE_AA)
            # Kenar çizgisi YOK — MCU'da görünmez

    # ─────────────────────────────────────────────────────────
    #  Göz Yarıkları — dar, çekik, 2 katman
    # ─────────────────────────────────────────────────────────

    def _draw_eye_slits(self, layer: np.ndarray, lm: np.ndarray,
                        scale: float, h: int, w: int, coverage: float):
        """Dar, çekik panther göz yarıkları — 10:1 oran, 2 katman."""
        pulse = 0.85 + 0.15 * abs(math.sin(coverage * 10))

        for eye_idx, is_left in [(cfg.LM_LEFT_EYE, True),
                                  (cfg.LM_RIGHT_EYE, False)]:
            if lm[eye_idx, 3] < 0.45:
                continue

            ex, ey = int(lm[eye_idx, 0]), int(lm[eye_idx, 1])

            # Boyut — 10:1 oran, dar yarıklar
            slit_w = int(cfg.EYE_SLIT_WIDTH * scale / 120)
            slit_h = int(cfg.EYE_SLIT_HEIGHT * scale / 120)
            slit_w = max(8, min(slit_w, 32))
            slit_h = max(1, min(slit_h, 4))

            angle = cfg.EYE_SLIT_ANGLE if is_left else -cfg.EYE_SLIT_ANGLE

            # ROI sınırları
            pad = max(slit_w, slit_h) + 8
            y1, y2 = max(0, ey - pad), min(h, ey + pad)
            x1, x2 = max(0, ex - pad), min(w, ex + pad)
            if y2 <= y1 or x2 <= x1:
                continue

            lx, ly = ex - x1, ey - y1

            # 1. Karanlık göz çukuru (büyük elips)
            cv2.ellipse(layer[y1:y2, x1:x2],
                        (lx, ly), (slit_w + 3, slit_h + 3),
                        angle, 0, 360,
                        (6, 5, 8), -1, cv2.LINE_AA)

            # 2. Ana göz yarığı — gümüşi beyaz dar çizgi
            slit_color = tuple(int(c * pulse) for c in cfg.EYE_SLIT_COLOR)
            cv2.ellipse(layer[y1:y2, x1:x2],
                        (lx, ly), (slit_w, slit_h),
                        angle, 0, 360,
                        slit_color, -1, cv2.LINE_AA)

            # 3. Hafif glow — blur ile yumuşak ışıma
            glow_roi = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
            cv2.ellipse(glow_roi,
                        (lx, ly), (slit_w, slit_h),
                        angle, 0, 360,
                        slit_color, -1, cv2.LINE_AA)
            glow_blur = cv2.GaussianBlur(glow_roi, cfg.EYE_SLIT_GLOW_BLUR, 0)
            glow_scaled = (glow_blur.astype(np.float32) *
                           cfg.EYE_SLIT_GLOW_INTENSITY).clip(0, 255).astype(np.uint8)
            cv2.add(layer[y1:y2, x1:x2], glow_scaled,
                    dst=layer[y1:y2, x1:x2])

    # ─────────────────────────────────────────────────────────
    #  Burun Sırtı
    # ─────────────────────────────────────────────────────────

    def _draw_nose_ridge(self, layer: np.ndarray, lm: np.ndarray,
                         scale: float, h: int, w: int):
        """Burun üzerinde ince dikey sırt çizgisi."""
        nose = cfg.LM_NOSE
        if lm[nose, 3] < 0.4:
            return

        nx, ny = int(lm[nose, 0]), int(lm[nose, 1])

        if self._vis_ok(lm, cfg.LM_LEFT_EYE, cfg.LM_RIGHT_EYE):
            eye_mid_y = int((lm[cfg.LM_LEFT_EYE, 1] + lm[cfg.LM_RIGHT_EYE, 1]) * 0.5)
            ridge_top_y = eye_mid_y + 2
        else:
            ridge_top_y = ny - int(scale * 0.12)

        cv2.line(layer, (nx, ridge_top_y), (nx, ny),
                 cfg.NOSE_RIDGE_COLOR, cfg.NOSE_RIDGE_WIDTH, cv2.LINE_AA)

    # ─────────────────────────────────────────────────────────
    #  Alın Panel Çizgileri — hafif kavisli
    # ─────────────────────────────────────────────────────────

    def _draw_forehead_lines(self, layer: np.ndarray, lm: np.ndarray,
                             scale: float, h: int, w: int):
        """Alın üzerinde simetrik panel çizgileri — hafif kavisli."""
        if not self._vis_ok(lm, cfg.LM_NOSE, cfg.LM_LEFT_EYE, cfg.LM_RIGHT_EYE):
            return

        nx, ny = int(lm[cfg.LM_NOSE, 0]), int(lm[cfg.LM_NOSE, 1])
        ley = int(lm[cfg.LM_LEFT_EYE, 1])
        rey = int(lm[cfg.LM_RIGHT_EYE, 1])
        lex = int(lm[cfg.LM_LEFT_EYE, 0])
        rex = int(lm[cfg.LM_RIGHT_EYE, 0])

        eye_mid_y = (ley + rey) // 2
        forehead_y = eye_mid_y - int(scale * 0.06)

        start = (nx, forehead_y)

        # Sol alın çizgisi: burun üstünden sol kulağa — 3 noktalı kavisli
        if lm[cfg.LM_LEFT_EAR, 3] > 0.3:
            end_l = (int(lm[cfg.LM_LEFT_EAR, 0]),
                     int(lm[cfg.LM_LEFT_EAR, 1]) - int(scale * 0.04))
            mid_l = ((start[0] + end_l[0]) // 2,
                     min(start[1], end_l[1]) - int(scale * 0.02))
            pts = np.array([start, mid_l, end_l], dtype=np.int32)
            cv2.polylines(layer, [pts], isClosed=False,
                          color=cfg.FOREHEAD_LINE_COLOR,
                          thickness=1, lineType=cv2.LINE_AA)

        # Sağ alın çizgisi
        if lm[cfg.LM_RIGHT_EAR, 3] > 0.3:
            end_r = (int(lm[cfg.LM_RIGHT_EAR, 0]),
                     int(lm[cfg.LM_RIGHT_EAR, 1]) - int(scale * 0.04))
            mid_r = ((start[0] + end_r[0]) // 2,
                     min(start[1], end_r[1]) - int(scale * 0.02))
            pts = np.array([start, mid_r, end_r], dtype=np.int32)
            cv2.polylines(layer, [pts], isClosed=False,
                          color=cfg.FOREHEAD_LINE_COLOR,
                          thickness=1, lineType=cv2.LINE_AA)

        # Alt göz çizgileri (göz altı → şakak)
        for ex_pos, ear_idx in [(lex, cfg.LM_LEFT_EAR), (rex, cfg.LM_RIGHT_EAR)]:
            if lm[ear_idx, 3] > 0.3:
                eye_bottom = (ex_pos, eye_mid_y + int(scale * 0.05))
                ear_pt = (int(lm[ear_idx, 0]), int(lm[ear_idx, 1]))
                cv2.line(layer, eye_bottom, ear_pt,
                         cfg.FOREHEAD_LINE_COLOR, 1, cv2.LINE_AA)

    # ─────────────────────────────────────────────────────────
    #  Çene Hattı
    # ─────────────────────────────────────────────────────────

    def _draw_chin_line(self, layer: np.ndarray, lm: np.ndarray,
                        scale: float, h: int, w: int):
        """Alt yüz konturu — ağız köşelerinden kulaklara."""
        ml = cfg.LM_MOUTH_LEFT
        mr = cfg.LM_MOUTH_RIGHT

        if not self._vis_ok(lm, ml, mr):
            return

        mouth_mid_y = int((lm[ml, 1] + lm[mr, 1]) * 0.5) + int(scale * 0.08)
        mouth_mid_x = int((lm[ml, 0] + lm[mr, 0]) * 0.5)
        chin = (mouth_mid_x, mouth_mid_y)

        if lm[cfg.LM_LEFT_EAR, 3] > 0.3:
            ear_pt = (int(lm[cfg.LM_LEFT_EAR, 0]), int(lm[cfg.LM_LEFT_EAR, 1]))
            jaw_l = ((chin[0] + ear_pt[0]) // 2,
                     (chin[1] + ear_pt[1]) // 2 + int(scale * 0.02))
            pts = np.array([ear_pt, jaw_l, chin], dtype=np.int32)
            cv2.polylines(layer, [pts], isClosed=False,
                          color=cfg.CHIN_LINE_COLOR,
                          thickness=1, lineType=cv2.LINE_AA)

        if lm[cfg.LM_RIGHT_EAR, 3] > 0.3:
            ear_pt = (int(lm[cfg.LM_RIGHT_EAR, 0]), int(lm[cfg.LM_RIGHT_EAR, 1]))
            jaw_r = ((chin[0] + ear_pt[0]) // 2,
                     (chin[1] + ear_pt[1]) // 2 + int(scale * 0.02))
            pts = np.array([chin, jaw_r, ear_pt], dtype=np.int32)
            cv2.polylines(layer, [pts], isClosed=False,
                          color=cfg.CHIN_LINE_COLOR,
                          thickness=1, lineType=cv2.LINE_AA)

    # ─────────────────────────────────────────────────────────
    #  Yardımcılar
    # ─────────────────────────────────────────────────────────

    def _smooth_landmarks(self, landmarks_px: np.ndarray) -> np.ndarray:
        """3-frame hareketli ortalama ile landmark stabilize."""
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

    def _shoulder_dist(self, lm: np.ndarray) -> float:
        dx = lm[cfg.LM_LEFT_SHOULDER, 0] - lm[cfg.LM_RIGHT_SHOULDER, 0]
        dy = lm[cfg.LM_LEFT_SHOULDER, 1] - lm[cfg.LM_RIGHT_SHOULDER, 1]
        return max(1.0, (dx**2 + dy**2)**0.5)

    @staticmethod
    def _vis_ok(lm: np.ndarray, *indices) -> bool:
        return all(lm[i, 3] > 0.45 for i in indices)

    def reset(self):
        """Durumu sıfırla."""
        self._smooth_buffer = []
