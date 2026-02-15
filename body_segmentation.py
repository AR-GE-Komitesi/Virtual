"""
Vibranium Nano-Protocol — Vücut Segmentasyonu
MediaPipe Selfie Segmentation ile vücut maskesi çıkarma.
"""

import cv2
import numpy as np
import mediapipe as mp
import config as cfg


class BodySegmentation:
    """MediaPipe Selfie Segmentation sarmalayıcısı."""

    def __init__(self):
        self.mp_seg = mp.solutions.selfie_segmentation
        self.segmenter = self.mp_seg.SelfieSegmentation(
            model_selection=cfg.SEG_MODEL_SELECTION,
        )
        self.raw_mask = None       # float32 [0,1]  — ham olasılık maskesi
        self.binary_mask = None    # uint8 {0,255}   — ikili maske
        self.smooth_mask = None    # float32 [0,1]   — yumuşatılmış maske

    def process(self, frame: np.ndarray) -> np.ndarray | None:
        """
        BGR frame alır, vücut maskesi döndürür.
        Return: float32 [0,1] yumuşatılmış maske (H, W) veya None.
        """
        frame.flags.writeable = False
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.segmenter.process(rgb)
        frame.flags.writeable = True

        if results.segmentation_mask is None:
            self.raw_mask = None
            self.binary_mask = None
            self.smooth_mask = None
            return None

        # Ham maske: (H, W) float32 [0, 1]
        self.raw_mask = results.segmentation_mask

        # Yumuşatma — kenar titremesini azaltır
        blurred = cv2.GaussianBlur(self.raw_mask, (15, 15), 0)

        # İkili maske
        _, binary = cv2.threshold(blurred, cfg.SEG_MIN_CONFIDENCE, 1.0, cv2.THRESH_BINARY)
        self.binary_mask = (binary * 255).astype(np.uint8)

        # Morfolojik temizlik — küçük delikleri kapat
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.binary_mask = cv2.morphologyEx(self.binary_mask, cv2.MORPH_CLOSE, kernel)
        self.binary_mask = cv2.morphologyEx(self.binary_mask, cv2.MORPH_OPEN, kernel)

        # Smooth maske (blending için)
        self.smooth_mask = cv2.GaussianBlur(
            self.binary_mask.astype(np.float32) / 255.0, (21, 21), 0
        )

        return self.smooth_mask

    def get_mask_points(self, n_points: int = 200) -> np.ndarray | None:
        """
        Maske içinden rastgele n_points nokta seçer.
        Parçacık hedefleme için kullanılır.
        Return: (n_points, 2) ndarray — (x, y) piksel koordinatları.
        """
        if self.binary_mask is None:
            return None

        ys, xs = np.where(self.binary_mask > 128)
        if len(xs) < 10:
            return None

        n = min(n_points, len(xs))
        indices = np.random.choice(len(xs), size=n, replace=False)
        return np.stack([xs[indices], ys[indices]], axis=1).astype(np.float32)

    def get_coverage_by_row(self, n_bands: int = 20) -> np.ndarray | None:
        """
        Maskeyi n_bands yatay banda bölerek her banttaki kaplama oranını döndürür.
        Zırh animasyonu (yukarıdan aşağıya yayılma) için kullanılır.
        Return: (n_bands,) float32 [0,1] dizi.
        """
        if self.binary_mask is None:
            return None
        h = self.binary_mask.shape[0]
        band_h = h // n_bands
        coverage = np.zeros(n_bands, dtype=np.float32)
        for i in range(n_bands):
            y1, y2 = i * band_h, min((i + 1) * band_h, h)
            band = self.binary_mask[y1:y2, :]
            total = band.size
            if total > 0:
                coverage[i] = np.sum(band > 128) / total
        return coverage

    def apply_mask_to_frame(self, frame: np.ndarray, color_frame: np.ndarray,
                            alpha: float = 1.0) -> np.ndarray:
        """
        smooth_mask kullanarak frame ile color_frame'i birleştirir.
        Maske alanında color_frame, dışında orijinal frame görünür.
        """
        if self.smooth_mask is None:
            return frame

        mask3 = np.stack([self.smooth_mask] * 3, axis=-1) * alpha
        result = (color_frame.astype(np.float32) * mask3 +
                  frame.astype(np.float32) * (1.0 - mask3))
        return np.clip(result, 0, 255).astype(np.uint8)

    def release(self):
        self.segmenter.close()
