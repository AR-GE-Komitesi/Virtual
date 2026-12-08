"""
Vibranium Nano-Protocol — Zırh Malzeme Motoru
═══════════════════════════════════════════════
MCU Black Panther zırh yüzey malzemesi oluşturur.
Kamera feed'inden luminance remapping ile canlı, 3D hissiyatlı karbon-metalik yüzey.

Katmanlar:
  1. Luminance remapping (kamera gri→zırh parlama aralığı, CLAHE ile güçlendirme)
  2. BGR tint (soğuk mavi-mor metalik kayma)
  3. Karbon-fiber mikro doku (prosedürel noise)
  4. Specular highlight (orijinal frame parlak bölgelerinden metalik yansıma)
"""

import cv2
import numpy as np
import config as cfg


class SuitMaterial:
    """MCU Black Panther karbon-metalik zırh malzemesi — luminance remapping."""

    def __init__(self):
        # CLAHE nesnesi (tek sefer oluştur)
        self._clahe = cv2.createCLAHE(
            clipLimit=cfg.SUIT_CLAHE_CLIP,
            tileGridSize=cfg.SUIT_CLAHE_GRID,
        )
        # Karbon fiber noise tile cache
        self._noise_cache = None
        self._noise_size = (0, 0)
        self._frame_counter = 0

    def create_texture(self, frame: np.ndarray,
                       body_mask: np.ndarray) -> np.ndarray:
        """
        Kamera frame'ini MCU zırh malzemesine dönüştürür.
        Düz siyah dolgu YOK — kameranın 3D ışık bilgisi korunarak
        zırh luminance aralığına remap edilir.

        frame     : orijinal BGR kamera frame'i (uint8)
        body_mask : uint8 binary mask (255=vücut)
        Return    : uint8 (H, W, 3) zırh yüzey katmanı
        """
        h, w = frame.shape[:2]

        # 1. Luminance remapping — kamera gri → zırh parlama aralığı
        base = self._remap_luminance(frame)

        # 2. Karbon-fiber mikro doku — prosedürel noise
        base = self._add_carbon_texture(base, h, w)

        # 3. Specular highlight — metalik yansıma
        specular = self._compute_specular(frame)
        result = cv2.add(base, specular)

        return result

    def _remap_luminance(self, frame: np.ndarray) -> np.ndarray:
        """
        Kamera frame'inden luminance bilgisini alıp zırh parlama aralığına
        remap eder. CLAHE ile vücut eğrilik detayları güçlendirilir.

        Gri [0-255] → CLAHE → Gamma → [LUM_MIN, LUM_MAX] → BGR tint
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # CLAHE: adaptif kontrast — vücut eğriliklerini ortaya çıkarır
        enhanced = self._clahe.apply(gray)

        # Normalize → [0, 1]
        norm = enhanced.astype(np.float32) / 255.0

        # Gamma eğrisi: highlight detayını korur (karanlık tarafı sıkıştırır)
        gamma = np.power(norm, cfg.SUIT_LUM_GAMMA)

        # Zırh luminance aralığına remap: [LUM_MIN, LUM_MAX]
        lum_range = cfg.SUIT_LUM_MAX - cfg.SUIT_LUM_MIN
        suit_lum = (cfg.SUIT_LUM_MIN + gamma * lum_range).clip(0, 255)

        # BGR tint uygula — soğuk mavi-mor metalik kayma
        b_ch = np.clip(suit_lum * cfg.SUIT_TINT_BGR[0], 0, 255).astype(np.uint8)
        g_ch = np.clip(suit_lum * cfg.SUIT_TINT_BGR[1], 0, 255).astype(np.uint8)
        r_ch = np.clip(suit_lum * cfg.SUIT_TINT_BGR[2], 0, 255).astype(np.uint8)

        return cv2.merge([b_ch, g_ch, r_ch])

    def _add_carbon_texture(self, base: np.ndarray,
                            h: int, w: int) -> np.ndarray:
        """
        Prosedürel karbon-fiber mikro doku.
        Küçük noise tile → nearest-neighbor resize → ±NOISE_AMPLITUDE
        """
        self._frame_counter += 1

        # Noise her 4 frame'de bir yenilenir (performans)
        if self._noise_cache is None or self._noise_size != (h, w) or \
                self._frame_counter % 4 == 0:
            # 8×8 rasgele tile → tam boyuta resize (nearest neighbor → pikselimsi doku)
            tile_h, tile_w = max(4, h // 16), max(4, w // 16)
            tile = np.random.randint(
                -cfg.SUIT_NOISE_AMPLITUDE, cfg.SUIT_NOISE_AMPLITUDE + 1,
                size=(tile_h, tile_w), dtype=np.int16
            )
            noise = cv2.resize(
                tile.astype(np.float32),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )
            # 3-kanala genişlet
            self._noise_cache = np.stack([noise, noise, noise], axis=2).astype(np.int16)
            self._noise_size = (h, w)

        # Additive noise (clip ile taşma koruması)
        result = np.clip(
            base.astype(np.int16) + self._noise_cache, 0, 255
        ).astype(np.uint8)

        return result

    def _compute_specular(self, frame: np.ndarray) -> np.ndarray:
        """
        Orijinal frame'in parlak bölgelerinden metalik specular highlight.
        Grayscale → threshold → scale → blur → color tint.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Threshold: parlak alanlar (ışık kaynağı yansıması)
        _, bright = cv2.threshold(gray, cfg.SPECULAR_THRESHOLD, 255, cv2.THRESH_TOZERO)

        # Ölçekle: görünür metalik ışıma
        scaled = (bright.astype(np.float32) * cfg.SPECULAR_INTENSITY).clip(0, 255).astype(np.uint8)

        # Yumuşak metalik refleks
        scaled = cv2.GaussianBlur(scaled, cfg.SPECULAR_BLUR, 0)

        # Renk tonu uygula (soğuk gümüş-mavi)
        b = (scaled.astype(np.float32) * cfg.SPECULAR_TINT[0]).clip(0, 255).astype(np.uint8)
        g = (scaled.astype(np.float32) * cfg.SPECULAR_TINT[1]).clip(0, 255).astype(np.uint8)
        r = (scaled.astype(np.float32) * cfg.SPECULAR_TINT[2]).clip(0, 255).astype(np.uint8)

        return cv2.merge([b, g, r])

    def reset(self):
        """Cache'leri temizle."""
        self._noise_cache = None
        self._noise_size = (0, 0)
        self._frame_counter = 0
