"""
Vibranium Nano-Protocol — Nano-Rezervuar
Sağ paneldeki dairesel segmentli nano-parçacık deposu.
Zırh aktifleştiğinde boşalır, deaktif olunca geri dolar.
"""

import math
import cv2
import numpy as np
import config as cfg


class NanoReservoir:
    """
    Dairesel segmentli görsel depo.
    Parçacıklar bu depodan doğar ve vücuda akar.
    """

    def __init__(self, center: tuple[int, int], radius: int = cfg.RESERVOIR_RADIUS):
        self.center = np.array(center, dtype=np.float32)
        self.radius = radius
        self.thickness = cfg.RESERVOIR_THICKNESS

        # Depo doluluk oranı: 1.0 = tam dolu, 0.0 = tamamen boş
        self.fill_level = 1.0
        self.target_fill = 1.0

        # Segment konfigürasyonu
        self.segments = cfg.RESERVOIR_SEGMENTS

        # Parçacık spawn noktası: dairenin sol kenarı (kameraya doğru)
        self._spawn_angle = math.pi     # 180° = sol taraf

        # Glow animasyonu
        self._glow_phase = 0.0
        self._pulse_rings = []   # (radius, alpha, age) aktif pulse halkaları

    def update(self, dt: float, armor_active: bool, armor_progress: float):
        """
        Her frame çağrılır.
        armor_active : zırh aktif mi
        armor_progress: zırh kaplama oranı [0, 1]
        """
        # Hedef doluluk: zırh aktifse boşal, değilse dol
        if armor_active:
            self.target_fill = max(0.05, 1.0 - armor_progress)
        else:
            self.target_fill = 1.0

        # Doluluk oranını yumuşak geçişle güncelle
        speed = 0.4 if armor_active else 0.6
        diff = self.target_fill - self.fill_level
        self.fill_level += diff * speed * dt
        self.fill_level = np.clip(self.fill_level, 0.0, 1.0)

        # Glow fazı
        self._glow_phase += cfg.KINETIC_PULSE_SPEED * dt

        # Pulse halkaları güncelle
        new_rings = []
        for r, a, age in self._pulse_rings:
            age += dt
            new_r = r + 30 * dt
            new_a = a - 0.5 * dt
            if new_a > 0 and new_r < self.radius + 60:
                new_rings.append((new_r, new_a, age))
        self._pulse_rings = new_rings

        # Zırh aktifken periyodik pulse
        if armor_active and np.random.random() < dt * 1.5:
            self._pulse_rings.append((float(self.radius - 5), 0.6, 0.0))

    def get_spawn_position(self) -> np.ndarray:
        """Parçacıkların doğacağı nokta — dairenin sol kenarı."""
        angle = self._spawn_angle + np.random.uniform(-0.5, 0.5)
        x = self.center[0] + self.radius * math.cos(angle)
        y = self.center[1] + self.radius * math.sin(angle)
        return np.array([x, y], dtype=np.float32)

    def draw(self, canvas: np.ndarray):
        """Reservoir'u canvas üzerine çizer."""
        cx, cy = int(self.center[0]), int(self.center[1])

        # ── Arka plan glow (ROI-bazlı, tam kopya yok) ─────
        glow_intensity = 0.3 + 0.15 * math.sin(self._glow_phase)
        glow_radius = int(self.radius + 25)
        # ROI sınırları
        ch, cw = canvas.shape[:2]
        gy1 = max(0, cy - glow_radius)
        gy2 = min(ch, cy + glow_radius)
        gx1 = max(0, cx - glow_radius)
        gx2 = min(cw, cx + glow_radius)
        if gy2 > gy1 and gx2 > gx1:
            roi = canvas[gy1:gy2, gx1:gx2].copy()
            cv2.circle(roi, (cx - gx1, cy - gy1), glow_radius,
                       cfg.COLOR_DARK_PURPLE, -1, cv2.LINE_AA)
            cv2.addWeighted(roi, glow_intensity * 0.3, canvas[gy1:gy2, gx1:gx2],
                            1.0, 0, canvas[gy1:gy2, gx1:gx2])

        # ── Pulse halkaları (tek overlay, tüm halkalar) ────
        if self._pulse_rings:
            pulse_overlay = np.zeros_like(canvas, dtype=np.uint8)
            max_a = 0.0
            for ring_r, ring_a, _ in self._pulse_rings:
                cv2.circle(pulse_overlay, (cx, cy), int(ring_r),
                           cfg.COLOR_ENERGY_GLOW, 1, cv2.LINE_AA)
                max_a = max(max_a, ring_a)
            if max_a > 0:
                cv2.addWeighted(pulse_overlay, max_a * 0.5, canvas, 1.0, 0, canvas)

        # ── Segmentler ──────────────────────────────────────
        start_angle = -90.0  # üstten başla
        total_sweep = 360.0 * self.fill_level

        for (name, ratio, color) in self.segments:
            sweep = total_sweep * ratio
            if sweep < 0.5:
                continue

            # Arc çiz
            cv2.ellipse(
                canvas,
                (cx, cy),
                (self.radius, self.radius),
                0,
                start_angle,
                start_angle + sweep,
                color,
                self.thickness,
                cv2.LINE_AA,
            )

            # İç kenar glow (ince)
            inner_r = self.radius - self.thickness // 2 - 2
            if inner_r > 5:
                glow_color = tuple(min(255, c + 40) for c in color)
                cv2.ellipse(
                    canvas, (cx, cy), (inner_r, inner_r),
                    0, start_angle, start_angle + sweep,
                    glow_color, 1, cv2.LINE_AA,
                )

            start_angle += sweep

        # ── Boş alan (dolmamış kısım) ──────────────────────
        if self.fill_level < 0.99:
            empty_start = -90 + total_sweep
            empty_sweep = 360 - total_sweep
            if empty_sweep > 0.5:
                cv2.ellipse(
                    canvas, (cx, cy), (self.radius, self.radius),
                    0, empty_start, empty_start + empty_sweep,
                    (30, 25, 28), max(2, self.thickness // 3), cv2.LINE_AA,
                )

        # ── Merkez ──────────────────────────────────────────
        # İç daire — koyu arka plan
        inner = self.radius - self.thickness // 2 - 8
        if inner > 10:
            cv2.circle(canvas, (cx, cy), inner, cfg.COLOR_PANEL_BG, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), inner, cfg.COLOR_DARK_PURPLE, 1, cv2.LINE_AA)

        # Merkez yazı
        fill_pct = int(self.fill_level * 100)
        text = f"{fill_pct}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
        cv2.putText(canvas, text, (cx - tw // 2, cy + th // 2),
                    font, scale, cfg.COLOR_VIBRANIUM_PURPLE, 1, cv2.LINE_AA)

        # "NANO RESERVOIR" etiketi
        label = "NANO RESERVOIR"
        (lw, lh), _ = cv2.getTextSize(label, font, 0.4, 1)
        cv2.putText(canvas, label,
                    (cx - lw // 2, cy + self.radius + 30),
                    font, 0.4, cfg.COLOR_TEXT, 1, cv2.LINE_AA)
