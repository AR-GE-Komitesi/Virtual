"""
Vibranium Nano-Protocol — Zırh Render Motoru
T'Challa Black Panther nano-zırhının görsel oluşumu.
- Karartılmış metalik vücut
- Vibranium moru enerji hatları (landmark'lar arası)
- Gözlerde beyaz parıltı
- Kademeli kaplama animasyonu (yukarıdan aşağıya)
- Derinlik tabanlı parlaklık
"""

import math
import cv2
import numpy as np
import config as cfg


class ArmorRenderer:
    """
    Black Panther nano-zırh görsel efekt motoru.
    Vücut maskesi üzerine T'Challa'nın zırh estetiğini uygular.
    """

    def __init__(self):
        # Kaplama animasyonu ilerlemesi: 0.0 → 1.0
        self.coverage = 0.0
        self._target_coverage = 0.0

        # Enerji hattı pulse zamanı
        self._pulse_time = 0.0

        # Nano desen — pre-computed pattern cache
        self._pattern_cache = None
        self._pattern_size = (0, 0)
        self._glow_overlay = None  # energy lines için tekrar kullanılabilir overlay

    def update(self, dt: float, armor_active: bool, settled_ratio: float = 0.0):
        """
        Her frame çağrılır.
        settled_ratio: yerleşmiş parçacık oranı (0-1).
        Zırh kaplama hızı parçacık yerleşimine bağlıdır — parçacıklar
        yerleştikçe zırh görünür hale gelir (kum tanesi etkisi).
        """
        if armor_active:
            # Kaplama oranı yerleşmiş parçacıklara doğrudan bağlı
            self._target_coverage = min(1.0, settled_ratio * 1.3)
        else:
            self._target_coverage = 0.0

        # Yumuşak geçiş
        if self.coverage < self._target_coverage:
            self.coverage = min(
                self.coverage + cfg.ARMOR_SPREAD_SPEED * dt * 2.0,
                self._target_coverage,
            )
        elif self.coverage > self._target_coverage:
            self.coverage = max(
                self.coverage - cfg.ARMOR_RETREAT_SPEED * dt,
                self._target_coverage,
            )

        self._pulse_time += dt

    def render(self, frame: np.ndarray, body_mask: np.ndarray,
               landmarks_px: np.ndarray, smooth_mask: np.ndarray) -> np.ndarray:
        """
        Zırhı frame üzerine uygular.
        frame        : orijinal BGR kamera frame'i
        body_mask    : uint8 binary mask (255=vücut)
        landmarks_px : (33, 4) piksel koordinatları [x, y, z, vis]
        smooth_mask  : float32 [0,1] yumuşak maske
        Return: zırh uygulanmış frame
        """
        if self.coverage < 0.01 or smooth_mask is None:
            return frame

        h, w = frame.shape[:2]
        result = frame.copy()

        # ── 1. Kaplama maskesi (yukarıdan aşağıya animasyon) ───
        coverage_mask = self._build_coverage_mask(smooth_mask, h, w)
        if coverage_mask is None:
            return frame

        # ── 2. Nano-zırh texture oluştur ───────────────────────
        armor_layer = self._create_armor_texture(frame, h, w)

        # ── 3. Enerji hatlarını çiz ────────────────────────────
        if landmarks_px is not None and self.coverage > 0.3:
            self._draw_energy_lines(armor_layer, landmarks_px, h, w)

        # ── 4. Göz parıltısı ──────────────────────────────────
        if landmarks_px is not None and self.coverage > 0.6:
            self._draw_eye_glow(armor_layer, landmarks_px, h, w)

        # ── 5. Maskeyle birleştir ──────────────────────────────
        mask3 = np.stack([coverage_mask] * 3, axis=-1)
        result = (armor_layer.astype(np.float32) * mask3 +
                  result.astype(np.float32) * (1.0 - mask3))
        result = np.clip(result, 0, 255).astype(np.uint8)

        # ── 6. Kenar glow ─────────────────────────────────────
        if self.coverage > 0.2:
            result = self._add_edge_glow(result, coverage_mask, body_mask)

        return result

    # ─────────────────────────────────────────────────────────────
    # İç Metodlar
    # ─────────────────────────────────────────────────────────────

    def _build_coverage_mask(self, smooth_mask: np.ndarray,
                             h: int, w: int) -> np.ndarray | None:
        """Yukarıdan aşağıya kademeli kaplama maskesi."""
        if smooth_mask is None:
            return None

        # Coverage'a göre Y-cutoff hesapla
        # coverage=0 → hiçbir yer, coverage=1 → tüm vücut
        # Ters mantık: üstten başlayıp aşağıya doğru aç
        cutoff_y = int(h * (1.0 - self.coverage))

        coverage_mask = smooth_mask.copy()
        if cutoff_y > 0:
            # Cutoff üstünü gradient ile azalt (sert kesim yerine)
            fade_band = min(60, cutoff_y)
            coverage_mask[:max(0, cutoff_y - fade_band), :] = 0
            if fade_band > 0 and cutoff_y > fade_band:
                for row in range(cutoff_y - fade_band, cutoff_y):
                    ratio = (row - (cutoff_y - fade_band)) / fade_band
                    coverage_mask[row, :] *= ratio

        return coverage_mask

    def _create_armor_texture(self, frame: np.ndarray,
                              h: int, w: int) -> np.ndarray:
        """
        T'Challa Black Panther zırh texture'ı.
        Çok karartılmış orijinal frame + hafif metalik yansıma.
        """
        # Karartma
        dark = (frame.astype(np.float32) * cfg.ARMOR_DARKEN_FACTOR)

        # Hafif mavi-mor metalik ton ekle
        tint = np.zeros_like(frame, dtype=np.float32)
        tint[:, :] = np.array(cfg.COLOR_DARK_PURPLE, dtype=np.float32) * 0.3
        dark = dark + tint

        # Kenar vurgulama — Laplacian ile kenarları bul, mor renkte ekle
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Laplacian(gray, cv2.CV_32F)
        edges = np.abs(edges)
        edges = cv2.GaussianBlur(edges, (5, 5), 0)
        edges = edges / (edges.max() + 1e-6) * 0.4  # normalize

        # Mor kenar hatları
        edge_color = np.array(cfg.COLOR_VIBRANIUM_PURPLE, dtype=np.float32)
        for c in range(3):
            dark[:, :, c] += edges * edge_color[c] * 0.5

        # Nano-hexagonal pattern overlay
        self._apply_nano_pattern(dark, h, w)

        return np.clip(dark, 0, 255).astype(np.uint8)

    def _get_nano_pattern(self, h: int, w: int) -> np.ndarray:
        """
        Nano-hexagonal desen maskesini oluştur veya cache'den döndür.
        Pattern bir kez hesaplanır, sonra tekrar kullanılır.
        """
        if self._pattern_cache is not None and self._pattern_size == (h, w):
            return self._pattern_cache

        pattern = np.zeros((h, w), dtype=np.float32)
        spacing = 12

        # Yatay çizgiler (vektörize)
        y_lines = np.arange(0, h, spacing)
        pattern[y_lines, :] = 0.3

        # Diamond pattern noktaları (vektörize)
        for yi, y_val in enumerate(y_lines):
            offset = (yi % 2) * (spacing // 2)
            x_dots = np.arange(offset, w, spacing)
            r = 2
            for cx in x_dots:
                y1, y2 = max(0, y_val - r), min(h, y_val + r)
                x1, x2 = max(0, cx - r), min(w, cx + r)
                pattern[y1:y2, x1:x2] = np.maximum(pattern[y1:y2, x1:x2], 0.15)

        self._pattern_cache = pattern
        self._pattern_size = (h, w)
        return pattern

    def _apply_nano_pattern(self, layer: np.ndarray, h: int, w: int):
        """
        Zırh yüzeyinde ince nano-hexagonal desen.
        Pre-computed pattern cache kullanarak performans dostu.
        """
        pattern = self._get_nano_pattern(h, w)
        intensity = 8.0 + 4.0 * math.sin(self._pulse_time * 0.5)
        layer += (pattern[:, :, np.newaxis] * intensity)

    def _draw_energy_lines(self, layer: np.ndarray,
                           landmarks: np.ndarray, h: int, w: int):
        """
        Landmark bağlantıları boyunca mor enerji hatları.
        Tek overlay kopyası ile optimize edilmiş — pulse animasyonlu.
        """
        pulse = 0.4 + 0.6 * abs(math.sin(self._pulse_time * cfg.ENERGY_PULSE_SPEED))
        color_base = np.array(cfg.COLOR_VIBRANIUM_PURPLE, dtype=np.float64)
        color = tuple(int(min(255, c * pulse)) for c in color_base)
        glow_color = tuple(int(min(255, c * pulse * 1.5)) for c in cfg.COLOR_ENERGY_GLOW)

        # Tek overlay kopyası — tüm glow çizgileri buraya çizilir
        glow_layer = np.zeros_like(layer, dtype=np.uint8)
        drawn_joints = set()

        for (a, b) in cfg.BODY_CONNECTIONS:
            if landmarks[a, 3] > 0.5 and landmarks[b, 3] > 0.5:
                p1 = (int(landmarks[a, 0]), int(landmarks[a, 1]))
                p2 = (int(landmarks[b, 0]), int(landmarks[b, 1]))

                # Glow çizgisi (glow_layer'a)
                cv2.line(glow_layer, p1, p2, glow_color,
                         cfg.ENERGY_LINE_THICKNESS + 4, cv2.LINE_AA)

                # Ana hat (doğrudan layer'a)
                cv2.line(layer, p1, p2, color,
                         cfg.ENERGY_LINE_THICKNESS, cv2.LINE_AA)

                # Eklem noktalarında parlak nokta (tekrar çizmemek için set)
                for p_idx, p in [(a, p1), (b, p2)]:
                    if p_idx not in drawn_joints:
                        cv2.circle(layer, p, 4, glow_color, -1, cv2.LINE_AA)
                        drawn_joints.add(p_idx)

        # Glow'u tek seferde blend et
        if len(drawn_joints) > 0:
            cv2.addWeighted(glow_layer, 0.25, layer, 1.0, 0, layer)

    def _draw_eye_glow(self, layer: np.ndarray,
                       landmarks: np.ndarray, h: int, w: int):
        """Gözlerde beyaz parıltı — Black Panther'ın ikonik göz efekti."""
        pulse = 0.7 + 0.3 * abs(math.sin(self._pulse_time * 2.0))

        for eye_idx in [cfg.LM_LEFT_EYE, cfg.LM_RIGHT_EYE]:
            if landmarks[eye_idx, 3] > 0.5:
                ex = int(landmarks[eye_idx, 0])
                ey = int(landmarks[eye_idx, 1])

                # Dış glow
                overlay = layer.copy()
                cv2.ellipse(overlay, (ex, ey), (12, 6), 0, 0, 360,
                            cfg.COLOR_VIBRANIUM_PURPLE, -1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.3 * pulse, layer, 0.7, 0, layer)

                # İç beyaz
                cv2.ellipse(layer, (ex, ey), (7, 3), 0, 0, 360,
                            cfg.COLOR_EYE_WHITE, -1, cv2.LINE_AA)

                # Parlak merkez
                cv2.circle(layer, (ex, ey), 2,
                           (255, 255, 255), -1, cv2.LINE_AA)

    def _add_edge_glow(self, frame: np.ndarray,
                       coverage_mask: np.ndarray,
                       body_mask: np.ndarray) -> np.ndarray:
        """Zırh kenarlarında mor glow efekti."""
        if body_mask is None:
            return frame

        # Maske kenarlarını bul
        mask_u8 = (coverage_mask * 255).astype(np.uint8) if coverage_mask.dtype != np.uint8 else coverage_mask
        edges = cv2.Canny(mask_u8, 50, 150)
        edges = cv2.dilate(edges, None, iterations=2)
        edges_blur = cv2.GaussianBlur(edges, (9, 9), 0)

        # Kenar glow overlay
        glow_layer = np.zeros_like(frame, dtype=np.uint8)
        pulse = 0.5 + 0.5 * abs(math.sin(self._pulse_time * 1.5))
        glow_color = np.array(cfg.COLOR_ENERGY_GLOW, dtype=np.float32) * pulse

        edges_norm = edges_blur.astype(np.float32) / 255.0
        for c in range(3):
            raw = edges_norm * glow_color[c]
            glow_layer[:, :, c] = np.clip(raw, 0, 255).astype(np.uint8)

        return cv2.add(frame, glow_layer)

    def reset(self):
        """Durumu sıfırla."""
        self.coverage = 0.0
        self._target_coverage = 0.0
        self._pulse_time = 0.0
