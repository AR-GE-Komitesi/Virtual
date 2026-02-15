"""
Vibranium Nano-Protocol — Hareket Algılama
Wakanda Forever pozu tespiti ve toggle state machine.
"""

import time
import numpy as np
import config as cfg


class WakandaDetector:
    """Kolların göğüste çaprazlanması (Wakanda Forever) pozunu algılar."""

    def __init__(self):
        self._consec_count = 0   # ardışık pozitif frame sayısı
        self._debug_info = {}    # son kontrol detayları (ekranda göstermek için)

    def detect(self, landmarks) -> bool:
        """
        MediaPipe landmark listesini alır, Wakanda pozu varsa True döndürür.
        Hysteresis: ardışık GESTURE_HYSTERESIS frame boyunca tutarlı olmalı.
        """
        if landmarks is None:
            self._consec_count = 0
            return False

        raw = self._check_pose(landmarks)

        if raw:
            self._consec_count += 1
        else:
            self._consec_count = 0

        return self._consec_count >= cfg.GESTURE_HYSTERESIS

    def _check_pose(self, landmarks) -> bool:
        """
        Gelişmiş Wakanda Forever poz kontrolü.
        Omuz mesafesiyle normalize edilmiş — vücut boyutundan bağımsız.
        MediaPipe etiket takasına (sol/sağ karışması) dayanıklı.

        Kontroller:
          1. Her iki bilek göğüs merkezine yakın (< 1.2× omuz genişliği)
          2. Bilekler göğüs seviyesinde (omuz–kalça arası)
          3. Bilekler birbirine yakın (< 1.0× omuz genişliği)
        """
        lm = landmarks

        # Görünürlük kontrolü — gerekli landmarklar görünür olmalı
        for idx in [cfg.LM_LEFT_WRIST, cfg.LM_RIGHT_WRIST,
                    cfg.LM_LEFT_SHOULDER, cfg.LM_RIGHT_SHOULDER,
                    cfg.LM_LEFT_HIP, cfg.LM_RIGHT_HIP]:
            if lm[idx].visibility < 0.3:
                self._debug_info = {'visible': False}
                return False

        lw = np.array([lm[cfg.LM_LEFT_WRIST].x, lm[cfg.LM_LEFT_WRIST].y])
        rw = np.array([lm[cfg.LM_RIGHT_WRIST].x, lm[cfg.LM_RIGHT_WRIST].y])
        ls = np.array([lm[cfg.LM_LEFT_SHOULDER].x, lm[cfg.LM_LEFT_SHOULDER].y])
        rs = np.array([lm[cfg.LM_RIGHT_SHOULDER].x, lm[cfg.LM_RIGHT_SHOULDER].y])

        shoulder_dist = float(np.linalg.norm(ls - rs))
        if shoulder_dist < 0.05:
            self._debug_info = {'visible': True, 'shoulder_dist': shoulder_dist}
            return False

        chest_center = (ls + rs) / 2.0
        hip_y = (lm[cfg.LM_LEFT_HIP].y + lm[cfg.LM_RIGHT_HIP].y) / 2.0

        # 1. Her iki bilek göğüs merkezine yakın mı?
        d_lw = float(np.linalg.norm(lw - chest_center)) / shoulder_dist
        d_rw = float(np.linalg.norm(rw - chest_center)) / shoulder_dist
        near_center = (d_lw < 1.2 and d_rw < 1.2)

        # 2. Bilekler göğüs seviyesinde mi? (omuzların biraz üstü ↔ kalça arası)
        at_chest = (lw[1] > ls[1] - 0.12 and lw[1] < hip_y and
                    rw[1] > rs[1] - 0.12 and rw[1] < hip_y)

        # 3. Bilekler birbirine yakın mı?
        wrist_dist = float(np.linalg.norm(lw - rw)) / shoulder_dist
        close = (wrist_dist < 1.0)

        # Debug bilgisi — ekranda gerçek zamanlı gösterilir
        self._debug_info = {
            'd_lw': round(d_lw, 2), 'd_rw': round(d_rw, 2),
            'wrist_dist': round(wrist_dist, 2),
            'near': near_center, 'chest': at_chest, 'close': close,
            'shoulder_dist': round(shoulder_dist, 3),
            'visible': True,
        }

        return near_center and at_chest and close


class GestureToggle:
    """
    Toggle state machine:
    - İlk Wakanda hareketi  → aktifleştir (zırh oluşmaya başlar)
    - İkinci hareket (10s+) → deaktifleştir (zırh geri çekilir)
    - 10s içinde tekrar      → ilk hareketin devamı, yok say
    """

    def __init__(self, cooldown: float = cfg.GESTURE_COOLDOWN):
        self.active = False
        self.last_toggle_time = -999.0
        self.cooldown = cooldown
        self.state_changed = False    # son update'te durum değişti mi?

    def update(self, gesture_detected: bool, current_time: float = None) -> bool:
        """
        Her frame çağrılır.
        Return: zırh aktif mi?
        """
        if current_time is None:
            current_time = time.time()

        self.state_changed = False

        if not gesture_detected:
            return self.active

        elapsed = current_time - self.last_toggle_time

        if not self.active:
            # Henüz aktif değil → aktifleştir
            self.active = True
            self.last_toggle_time = current_time
            self.state_changed = True
        elif elapsed >= self.cooldown:
            # Yeterince zaman geçti → deaktifleştir
            self.active = False
            self.last_toggle_time = current_time
            self.state_changed = True
        # else: cooldown içinde → yok say (devam kabul)

        return self.active

    @property
    def cooldown_remaining(self) -> float:
        """Kalan cooldown süresi (saniye)."""
        elapsed = time.time() - self.last_toggle_time
        remaining = self.cooldown - elapsed
        return max(0.0, remaining)

    def reset(self):
        """Durumu sıfırla."""
        self.active = False
        self.last_toggle_time = -999.0
        self.state_changed = False
