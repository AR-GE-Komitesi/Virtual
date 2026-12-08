"""
Vibranium Nano-Protocol — Son Compositing / Renderer
Tüm katmanları (kamera, parçacıklar, zırh, panel) birleştirir.
"""

import time
import cv2
import numpy as np
import config as cfg


class Renderer:
    """
    Son frame'i oluşturur:
    - Sol: kamera + parçacıklar + zırh overlay
    - Sağ: reservoir paneli
    - Status bar
    """

    def __init__(self):
        self.fps = 0.0
        self._frame_times = []
        self._show_debug = cfg.DEBUG_DEFAULT

    def toggle_debug(self):
        self._show_debug = not self._show_debug

    def update_fps(self):
        """FPS hesapla."""
        now = time.time()
        self._frame_times.append(now)
        # Son 30 frame'i tut
        self._frame_times = [t for t in self._frame_times if now - t < 1.0]
        self.fps = len(self._frame_times)

    def compose(self, camera_frame: np.ndarray,
                panel_frame: np.ndarray,
                particle_data: tuple = None,
                armor_active: bool = False,
                cooldown_remaining: float = 0.0,
                gesture_detected: bool = False,
                particle_count: int = 0,
                settled_count: int = 0,
                coverage: float = 0.0) -> np.ndarray:
        """
        Son canvas'ı oluşturur.
        camera_frame : (H, W, 3) sol panel — zırh uygulanmış kamera
        panel_frame  : (H, PANEL_WIDTH, 3) sağ panel — reservoir
        particle_data: (positions, colors, sizes, alphas) parçacık verisi
        """
        cam_h, cam_w = camera_frame.shape[:2]

        # ── Parçacıkları kamera frame'e çiz ─────────────────
        if particle_data is not None:
            positions, colors, sizes, alphas = particle_data
            if positions is not None and len(positions) > 0:
                camera_frame = self._draw_particles(
                    camera_frame, positions, colors, sizes, alphas,
                    cam_w, cam_h
                )

        # ── Canvas oluştur ──────────────────────────────────
        total_w = cam_w + cfg.PANEL_WIDTH
        canvas = np.zeros((cam_h, total_w, 3), dtype=np.uint8)

        # Sol: kamera
        canvas[:cam_h, :cam_w] = camera_frame

        # Sağ: panel
        p_h, p_w = panel_frame.shape[:2]
        canvas[:min(cam_h, p_h), cam_w:cam_w + min(cfg.PANEL_WIDTH, p_w)] = \
            panel_frame[:min(cam_h, p_h), :min(cfg.PANEL_WIDTH, p_w)]

        # ── Ayırıcı çizgi ──────────────────────────────────
        cv2.line(canvas, (cam_w, 0), (cam_w, cam_h),
                 cfg.COLOR_VIBRANIUM_PURPLE, 2, cv2.LINE_AA)

        # ── Status bar ──────────────────────────────────────
        self._draw_status_bar(canvas, total_w, cam_h,
                              armor_active, cooldown_remaining,
                              gesture_detected, particle_count,
                              settled_count, coverage)

        # ── Debug overlay ───────────────────────────────────
        if self._show_debug:
            self._draw_debug_info(canvas, cam_h, particle_count,
                                  settled_count, coverage)

        return canvas

    def _draw_particles(self, frame: np.ndarray,
                        positions: np.ndarray,
                        colors: np.ndarray,
                        sizes: np.ndarray,
                        alphas: np.ndarray,
                        w: int, h: int) -> np.ndarray:
        """
        Parçacıkları frame üzerine çizer.
        Küçük parçacıklar (r<=2) NumPy scatter ile, büyükler cv2.circle ile.
        """
        particle_layer = np.zeros_like(frame, dtype=np.uint8)

        # Ekran sınırları içindeki VE görünür parçacıkları filtrele
        valid = (
            (positions[:, 0] >= 1) & (positions[:, 0] < w - 1) &
            (positions[:, 1] >= 1) & (positions[:, 1] < h - 1) &
            (alphas > 0.02)  # görünmez parçacıkları atla
        )
        vpos = positions[valid].astype(np.int32)
        vcol = colors[valid]
        vsiz = sizes[valid]
        valp = alphas[valid]

        if len(vpos) == 0:
            return frame

        # Alpha uygulanmış renkler (vektörize hesapla)
        acol = (vcol.astype(np.float32) * valp[:, np.newaxis]).astype(np.uint8)

        # Küçük parçacıklar (r<=2): Merkez piksel + yarı-alpha komşular
        small = vsiz <= 2.0
        if np.any(small):
            sx = vpos[small, 0]
            sy = vpos[small, 1]
            sc = acol[small]
            # Merkez piksel — tam parlaklık
            particle_layer[sy, sx] = np.maximum(particle_layer[sy, sx], sc)
            # 4 komşu piksel — yarı parlaklık (yumuşak kenar)
            half_sc = (sc.astype(np.uint16) >> 1).astype(np.uint8)
            particle_layer[sy - 1, sx] = np.maximum(particle_layer[sy - 1, sx], half_sc)
            particle_layer[sy + 1, sx] = np.maximum(particle_layer[sy + 1, sx], half_sc)
            particle_layer[sy, sx - 1] = np.maximum(particle_layer[sy, sx - 1], half_sc)
            particle_layer[sy, sx + 1] = np.maximum(particle_layer[sy, sx + 1], half_sc)

        # Büyük parçacıklar (r>2): cv2.circle
        big = ~small
        if np.any(big):
            bpos = vpos[big]
            bcol = acol[big]
            bsiz = vsiz[big]
            for i in range(len(bpos)):
                cx, cy = bpos[i, 0], bpos[i, 1]
                r = max(2, int(bsiz[i]))
                color = tuple(int(c) for c in bcol[i].tolist())
                cv2.circle(particle_layer, (cx, cy), r, color, -1, cv2.LINE_AA)

        # Seçici bloom — sadece parlak parçacıklar için
        if len(vpos) > 30:
            # Parlak pikselleri izole et (düşük değerleri sıfırla)
            bright_mask = np.max(particle_layer, axis=2) > 40
            bloom_src = particle_layer.copy()
            bloom_src[~bright_mask] = 0
            bloom = cv2.GaussianBlur(bloom_src, (7, 7), 0)
            particle_layer = cv2.addWeighted(particle_layer, 1.0, bloom, 0.15, 0)

        # Additive blend
        return cv2.add(frame, particle_layer)

    def _draw_status_bar(self, canvas: np.ndarray, total_w: int, h: int,
                         armor_active: bool, cooldown_remaining: float,
                         gesture_detected: bool, particle_count: int,
                         settled_count: int, coverage: float):
        """Alt durum çubuğu — ROI-bazlı blend (tam kopya yok)."""
        bar_h = 32
        y = h - bar_h

        # ROI-bazlı yarı saydam arka plan (canvas.copy() yerine)
        roi = canvas[y:h, 0:total_w]
        bar_bg = np.full_like(roi, (15, 12, 15), dtype=np.uint8)
        cv2.addWeighted(bar_bg, 0.85, roi, 0.15, 0, canvas[y:h, 0:total_w])

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.4
        ty = y + 20

        # FPS
        fps_color = (0, 200, 0) if self.fps >= 20 else (0, 100, 255)
        cv2.putText(canvas, f"FPS: {int(self.fps)}", (8, ty),
                    font, scale, fps_color, 1, cv2.LINE_AA)

        # Durum
        if armor_active:
            status = "PROTOCOL ACTIVE"
            status_color = cfg.COLOR_VIBRANIUM_PURPLE
        elif gesture_detected:
            status = "GESTURE DETECTED"
            status_color = (0, 255, 255)
        else:
            status = "STANDBY"
            status_color = cfg.COLOR_TEXT

        cv2.putText(canvas, status, (120, ty),
                    font, scale, status_color, 1, cv2.LINE_AA)

        # Kaplama
        cov_text = f"Coverage: {int(coverage * 100)}%"
        cv2.putText(canvas, cov_text, (310, ty),
                    font, scale, cfg.COLOR_TEXT, 1, cv2.LINE_AA)

        # Cooldown
        if cooldown_remaining > 0:
            cd_text = f"CD: {cooldown_remaining:.1f}s"
            cv2.putText(canvas, cd_text, (460, ty),
                        font, scale, (0, 200, 255), 1, cv2.LINE_AA)

        # Kontroller
        cv2.putText(canvas, "[F]ull [D]ebug [R]eset [Q]uit", (total_w - 260, ty),
                    font, 0.35, (100, 100, 100), 1, cv2.LINE_AA)

    def _draw_debug_info(self, canvas: np.ndarray, h: int,
                         particle_count: int, settled_count: int,
                         coverage: float):
        """Debug bilgisi overlay."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        lines = [
            f"Particles: {particle_count}/{cfg.MAX_PARTICLES}",
            f"Settled: {settled_count}",
            f"Coverage: {coverage:.2f}",
            f"Debug: ON",
        ]
        for i, line in enumerate(lines):
            y = 20 + i * 18
            cv2.putText(canvas, line, (8, y),
                        font, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
