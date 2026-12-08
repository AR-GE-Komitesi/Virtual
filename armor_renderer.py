"""
Vibranium Nano-Protocol — MCU Black Panther Zırh Orkestratör
═══════════════════════════════════════════════════════════════
Tüm zırh alt-renderer'larını koordine eder:
  1. SuitMaterial   — luminance-remapped metalik taban + specular + karbon doku
  2. PanelSystem    — kas anatomisi Bézier panel çizgileri
  3. NecklaceRenderer — 7-fang krom kolye (gradient shading)
  4. HelmetRenderer — küçük kulaklar, dar göz yarıkları, burun/alın/çene

Render sırası kesindir — her katman öncekinin üzerine çizer.
Coverage: göğüs merkezinden radyal yayılım (MCU nano-dağılım).
"""

import math
import cv2
import numpy as np
import config as cfg

from suit_material import SuitMaterial
from panel_system import PanelSystem
from helmet_renderer import HelmetRenderer
from necklace_renderer import NecklaceRenderer


class ArmorRenderer:
    """MCU Black Panther nano-zırh orkestrasyon motoru."""

    def __init__(self):
        self.coverage = 0.0
        self._target_coverage = 0.0
        self._pulse_time = 0.0
        self._chest_center = None  # radyal yayılım merkezi

        self.material = SuitMaterial()
        self.panels = PanelSystem()
        self.helmet = HelmetRenderer()
        self.necklace = NecklaceRenderer()

    def update(self, dt: float, armor_active: bool, settled_ratio: float = 0.0):
        """Her frame çağrılır."""
        if armor_active:
            self._target_coverage = min(1.0, settled_ratio * 1.3)
        else:
            self._target_coverage = 0.0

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
        Radyal coverage: göğüs merkezinden dışa doğru yayılır.
        """
        if self.coverage < 0.01 or smooth_mask is None:
            return frame

        h, w = frame.shape[:2]

        # Göğüs merkezi güncelle (radyal yayılım orijini)
        if landmarks_px is not None:
            ls = cfg.LM_LEFT_SHOULDER
            rs = cfg.LM_RIGHT_SHOULDER
            if landmarks_px[ls, 3] > 0.4 and landmarks_px[rs, 3] > 0.4:
                cx = (landmarks_px[ls, 0] + landmarks_px[rs, 0]) * 0.5
                cy = (landmarks_px[ls, 1] + landmarks_px[rs, 1]) * 0.5
                self._chest_center = (int(cx), int(cy))

        # ── 1. Radyal kaplama maskesi ───────────────────────
        coverage_mask = self._build_coverage_mask(smooth_mask, h, w)
        if coverage_mask is None:
            return frame

        # ── 2. Malzeme tabanı (luminance remap) ────────────
        armor_layer = self.material.create_texture(frame, body_mask)

        # ── 3. Panel çizgileri ──────────────────────────────
        if landmarks_px is not None and self.coverage > 0.15:
            self.panels.update(landmarks_px, h, w)
            if self.coverage > cfg.KINETIC_COVERAGE_THRESHOLD:
                pulse = 0.5 + 0.5 * abs(math.sin(
                    self._pulse_time * cfg.KINETIC_PULSE_SPEED))
                self.panels.render_active(armor_layer, pulse)
            else:
                self.panels.render_passive(armor_layer)

        # ── 4. Kolye ────────────────────────────────────────
        if landmarks_px is not None and self.coverage > 0.40:
            self.necklace.render(armor_layer, landmarks_px, h, w)

        # ── 5. Kask ─────────────────────────────────────────
        if landmarks_px is not None and self.coverage > 0.50:
            self.helmet.render(armor_layer, landmarks_px, h, w,
                               self.coverage)

        # ── 6. Mask blend (uint8 pipeline) ──────────────────
        mask_u8 = np.clip(coverage_mask * 255, 0, 255).astype(np.uint8)
        mask3 = cv2.merge([mask_u8, mask_u8, mask_u8])
        inv_mask3 = cv2.subtract(np.full_like(mask3, 255), mask3)
        part_armor = cv2.multiply(armor_layer, mask3, scale=1.0 / 255)
        part_frame = cv2.multiply(frame, inv_mask3, scale=1.0 / 255)
        result = cv2.add(part_armor, part_frame)

        # ── 7. Kenar glow ──────────────────────────────────
        if self.coverage > 0.15:
            result = self._add_edge_glow(result, coverage_mask, body_mask)

        return result

    # ─────────────────────────────────────────────────────────
    def _build_coverage_mask(self, smooth_mask, h, w):
        """
        Göğüs merkezinden radyal nano-kaplama.
        Mesafe haritası → coverage radius → yumuşak kenar.
        """
        if smooth_mask is None:
            return None

        # Göğüs merkezi bilinmiyorsa fallback: frame ortası
        if self._chest_center is not None:
            cx, cy = self._chest_center
        else:
            cx, cy = w // 2, h // 3

        # Mesafe haritası
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - cx).astype(np.float32) ** 2 +
                        (Y - cy).astype(np.float32) ** 2)

        # Maksimum yarıçap: çerçevenin köşegeni
        max_radius = np.sqrt(float(h ** 2 + w ** 2))

        # Coverage yarıçapı
        radius = self.coverage * max_radius

        # Yumuşak kenar falloff (40px geçiş bandı)
        fade_band = 40.0
        alpha = np.clip((radius - dist) / fade_band, 0.0, 1.0)

        # Vücut maskesiyle çarp — sadece vücut alanında zırh
        coverage_mask = smooth_mask * alpha

        return coverage_mask

    def _add_edge_glow(self, frame, coverage_mask, body_mask):
        """Zırh sınırında geniş yumuşak vibranium glow."""
        if body_mask is None:
            return frame

        mask_u8 = np.clip(coverage_mask * 255, 0, 255).astype(np.uint8) \
            if coverage_mask.dtype != np.uint8 else coverage_mask
        edges = cv2.Canny(mask_u8, 50, 150)

        # Daha geniş kenar — pürüzsüz
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=cfg.EDGE_GLOW_DILATE)

        # Geniş yumuşak blur
        ksize = cfg.EDGE_GLOW_BLUR
        edges_blur = cv2.GaussianBlur(edges, (ksize, ksize), 0)

        # Sakin nefes efekti
        pulse = cfg.EDGE_GLOW_PULSE_MIN + \
            (1.0 - cfg.EDGE_GLOW_PULSE_MIN) * abs(
                math.sin(self._pulse_time * cfg.EDGE_GLOW_PULSE_SPEED))
        intensity = cfg.EDGE_GLOW_INTENSITY * pulse

        gc = [min(255, c * pulse) / 255.0 for c in cfg.COLOR_ENERGY_GLOW]
        glow_b = cv2.convertScaleAbs(edges_blur, alpha=gc[0] * intensity)
        glow_g = cv2.convertScaleAbs(edges_blur, alpha=gc[1] * intensity)
        glow_r = cv2.convertScaleAbs(edges_blur, alpha=gc[2] * intensity)
        glow_layer = cv2.merge([glow_b, glow_g, glow_r])

        return cv2.add(frame, glow_layer)

    def reset(self):
        """Tüm durumu sıfırla."""
        self.coverage = 0.0
        self._target_coverage = 0.0
        self._pulse_time = 0.0
        self._chest_center = None
        self.material.reset()
        self.panels.reset()
        self.necklace.reset()
        self.helmet.reset()
