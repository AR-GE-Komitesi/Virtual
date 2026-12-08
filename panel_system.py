"""
Vibranium Nano-Protocol — Anatomik Panel Sistemi
═════════════════════════════════════════════════
MCU Black Panther zırh panel çizgileri.
Kas anatomisine dayalı Bézier eğrileri — iskelet değil, kas hatlarını takip eder:
  - Pektoral yaylar (göğüste kavisli, ikonik MCU V detayı)
  - Yaka hattı
  - Oblik (çapraz) torso çizgileri
  - Yan paneller (deltoid sınırı)
  - Ön kol çift çizgi
  - Bacak çizgileri
"""

import cv2
import numpy as np
import config as cfg


def _pt(landmarks: np.ndarray, idx: int):
    """Landmark → (x, y) int tuple."""
    return (int(landmarks[idx, 0]), int(landmarks[idx, 1]))


def _mid(landmarks: np.ndarray, a: int, b: int):
    """İki landmark ortası → (x, y) int tuple."""
    mx = int((landmarks[a, 0] + landmarks[b, 0]) * 0.5)
    my = int((landmarks[a, 1] + landmarks[b, 1]) * 0.5)
    return (mx, my)


def _lerp(p1: tuple, p2: tuple, t: float) -> tuple:
    """İki nokta arası doğrusal interpolasyon."""
    return (int(p1[0] + (p2[0] - p1[0]) * t),
            int(p1[1] + (p2[1] - p1[1]) * t))


def _vis_ok(landmarks: np.ndarray, *indices) -> bool:
    """Tüm landmark'ların görünürlüğü OK mi?"""
    return all(landmarks[i, 3] > 0.45 for i in indices)


def _bezier_pts(p0, p1, p2, n_seg=10):
    """3-noktalı (quadratic) Bézier eğrisinden polyline noktaları üretir."""
    p0 = np.array(p0, dtype=np.float64)
    p1 = np.array(p1, dtype=np.float64)
    p2 = np.array(p2, dtype=np.float64)
    pts = []
    for i in range(n_seg + 1):
        t = i / n_seg
        pt = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        pts.append((int(pt[0]), int(pt[1])))
    return pts


class PanelSystem:
    """
    MCU Black Panther vücut panel çizgi sistemi.
    Kas anatomisine dayalı Bézier eğrileri hesaplar ve çizer.
    """

    def __init__(self):
        self._lines_cache = []
        self._last_landmarks = None
        self._cache_valid = False

    def update(self, landmarks_px: np.ndarray, h: int, w: int):
        """Panel çizgi geometrisini güncelle."""
        if landmarks_px is None:
            self._cache_valid = False
            return

        if self._last_landmarks is not None and self._cache_valid:
            diff = np.abs(landmarks_px[:, :2] - self._last_landmarks[:, :2])
            max_move = np.max(diff)
            if max_move < cfg.PANEL_CACHE_THRESHOLD:
                return

        self._last_landmarks = landmarks_px.copy()
        self._compute_lines(landmarks_px, h, w)
        self._cache_valid = True

    def render_passive(self, layer: np.ndarray):
        """Koyu oluk panel çizgileri (normal mod)."""
        if not self._cache_valid or not self._lines_cache:
            return
        for pts in self._lines_cache:
            if len(pts) >= 2:
                arr = np.array(pts, dtype=np.int32)
                cv2.polylines(layer, [arr], isClosed=False,
                              color=cfg.PANEL_LINE_COLOR,
                              thickness=cfg.PANEL_LINE_WIDTH,
                              lineType=cv2.LINE_AA)

    def render_active(self, layer: np.ndarray, pulse: float = 1.0):
        """Mor enerji glow panel çizgileri (kinetik mod)."""
        if not self._cache_valid or not self._lines_cache:
            return

        glow = np.zeros_like(layer, dtype=np.uint8)
        color_glow = tuple(int(c * pulse * cfg.KINETIC_GLOW_INTENSITY)
                           for c in cfg.PANEL_LINE_ACTIVE)
        color_line = tuple(int(min(255, c * pulse * 0.7))
                           for c in cfg.PANEL_LINE_ACTIVE)

        for pts in self._lines_cache:
            if len(pts) >= 2:
                arr = np.array(pts, dtype=np.int32)
                cv2.polylines(glow, [arr], isClosed=False,
                              color=color_glow,
                              thickness=cfg.PANEL_GLOW_WIDTH,
                              lineType=cv2.LINE_AA)
                cv2.polylines(layer, [arr], isClosed=False,
                              color=color_line,
                              thickness=cfg.PANEL_LINE_WIDTH,
                              lineType=cv2.LINE_AA)

        if np.any(glow):
            glow_blur = cv2.GaussianBlur(glow, cfg.PANEL_GLOW_BLUR, 0)
            cv2.add(layer, glow_blur, dst=layer)

    # ─────────────────────────────────────────────────────────
    #  Geometri Hesaplama — Kas Anatomisi Bézier Eğrileri
    # ─────────────────────────────────────────────────────────

    def _compute_lines(self, lm: np.ndarray, h: int, w: int):
        """Tüm panel çizgi noktalarını hesapla — kas anatomisine dayalı."""
        lines = []

        ls = cfg.LM_LEFT_SHOULDER
        rs = cfg.LM_RIGHT_SHOULDER
        le = cfg.LM_LEFT_ELBOW
        re = cfg.LM_RIGHT_ELBOW
        lw = cfg.LM_LEFT_WRIST
        rw = cfg.LM_RIGHT_WRIST
        lh = cfg.LM_LEFT_HIP
        rh = cfg.LM_RIGHT_HIP
        lk = cfg.LM_LEFT_KNEE
        rk = cfg.LM_RIGHT_KNEE
        la = cfg.LM_LEFT_ANKLE
        ra = cfg.LM_RIGHT_ANKLE

        # ── Pektoral yaylar (kavisli göğüs V paneli) ─────────
        if _vis_ok(lm, ls, rs, lh, rh):
            shoulder_mid = _mid(lm, ls, rs)
            hip_mid = _mid(lm, lh, rh)
            l_shoulder = _pt(lm, ls)
            r_shoulder = _pt(lm, rs)

            # Sternum: omuz ortasından göğüs aşağısına
            sternum = _lerp(shoulder_mid, hip_mid, 0.25)

            # Omuz mesafesi (kontrol noktası ofseti için)
            sh_dist = max(1, ((l_shoulder[0] - r_shoulder[0]) ** 2 +
                              (l_shoulder[1] - r_shoulder[1]) ** 2) ** 0.5)

            # Sol pektoral yay: omuz iç → sternum, kontrol noktası dışa kavisli
            v_left_start = _lerp(l_shoulder, shoulder_mid, 0.15)
            ctrl_left = (v_left_start[0] + int(sh_dist * 0.08),
                         (v_left_start[1] + sternum[1]) // 2 - int(sh_dist * 0.04))
            lines.append(_bezier_pts(v_left_start, ctrl_left, sternum, 10))

            # Sağ pektoral yay
            v_right_start = _lerp(r_shoulder, shoulder_mid, 0.15)
            ctrl_right = (v_right_start[0] - int(sh_dist * 0.08),
                          (v_right_start[1] + sternum[1]) // 2 - int(sh_dist * 0.04))
            lines.append(_bezier_pts(v_right_start, ctrl_right, sternum, 10))

            # ── Yaka hattı (omuzlar arası kavisli yay) ────────
            yaka_ctrl = _lerp(shoulder_mid, sternum, -0.18)
            lines.append(_bezier_pts(l_shoulder, yaka_ctrl, r_shoulder, 12))

            # ── Oblik (çapraz) torso çizgileri — ~30° açı ─────
            # Alt kaburga → kalça crestiline çapraz
            lower_rib_l = _lerp(l_shoulder, _pt(lm, lh), 0.55)
            lower_rib_r = _lerp(r_shoulder, _pt(lm, rh), 0.55)
            hip_inner_l = _lerp(_pt(lm, lh), hip_mid, 0.3)
            hip_inner_r = _lerp(_pt(lm, rh), hip_mid, 0.3)
            lines.append([lower_rib_l, hip_inner_l])
            lines.append([lower_rib_r, hip_inner_r])

            # ── Üst göğüs yatay bölme (tek, sternum seviyesinde) ──
            chest_l = _lerp(l_shoulder, _pt(lm, lh), 0.35)
            chest_r = _lerp(r_shoulder, _pt(lm, rh), 0.35)
            chest_mid = _lerp(shoulder_mid, hip_mid, 0.35)
            lines.append([chest_l, chest_mid, chest_r])

        # ── Yan paneller (deltoid sınırı — kavisli) ──────────
        if _vis_ok(lm, ls, lh):
            sh_pt = _pt(lm, ls)
            hp_pt = _pt(lm, lh)
            # Deltoid dışa kavis kontrol noktası
            ctrl = (sh_pt[0] - int(abs(sh_pt[0] - hp_pt[0]) * 0.15),
                    (sh_pt[1] + hp_pt[1]) // 2)
            lines.append(_bezier_pts(sh_pt, ctrl, hp_pt, 8))
        if _vis_ok(lm, rs, rh):
            sh_pt = _pt(lm, rs)
            hp_pt = _pt(lm, rh)
            ctrl = (sh_pt[0] + int(abs(sh_pt[0] - hp_pt[0]) * 0.15),
                    (sh_pt[1] + hp_pt[1]) // 2)
            lines.append(_bezier_pts(sh_pt, ctrl, hp_pt, 8))

        # ── Üst kol çizgisi (omuz → dirsek, tek hat) ─────────
        for s_idx, e_idx in [(ls, le), (rs, re)]:
            if _vis_ok(lm, s_idx, e_idx):
                lines.append([_pt(lm, s_idx), _pt(lm, e_idx)])

        # ── Ön kol çift çizgi (dirsek → bilek, 3px aralıklı) ─
        for e_idx, w_idx in [(le, lw), (re, rw)]:
            if _vis_ok(lm, e_idx, w_idx):
                p1 = np.array(_pt(lm, e_idx), dtype=np.float64)
                p2 = np.array(_pt(lm, w_idx), dtype=np.float64)
                d = p2 - p1
                length = max(1, np.linalg.norm(d))
                n_vec = np.array([-d[1], d[0]]) / length * 1.5  # ±1.5px offset
                off1_start = (int(p1[0] + n_vec[0]), int(p1[1] + n_vec[1]))
                off1_end = (int(p2[0] + n_vec[0]), int(p2[1] + n_vec[1]))
                off2_start = (int(p1[0] - n_vec[0]), int(p1[1] - n_vec[1]))
                off2_end = (int(p2[0] - n_vec[0]), int(p2[1] - n_vec[1]))
                lines.append([off1_start, off1_end])
                lines.append([off2_start, off2_end])

        # ── Bacak çizgileri ───────────────────────────────────
        for h_idx, k_idx, a_idx in [(lh, lk, la), (rh, rk, ra)]:
            if _vis_ok(lm, h_idx, k_idx):
                lines.append([_pt(lm, h_idx), _pt(lm, k_idx)])
            if _vis_ok(lm, k_idx, a_idx):
                lines.append([_pt(lm, k_idx), _pt(lm, a_idx)])

        self._lines_cache = lines

    def reset(self):
        """Cache'i temizle."""
        self._lines_cache = []
        self._cache_valid = False
        self._last_landmarks = None
