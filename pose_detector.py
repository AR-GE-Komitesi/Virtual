"""
Vibranium Nano-Protocol — Poz Algılama Modülü
MediaPipe Pose ile 33 landmark takibi ve yardımcı fonksiyonlar.
"""

import cv2
import numpy as np
import mediapipe as mp
import config as cfg


class PoseDetector:
    """MediaPipe Pose sarmalayıcısı."""

    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=cfg.POSE_MODEL_COMPLEXITY,
            smooth_landmarks=cfg.POSE_SMOOTH_LANDMARKS,
            min_detection_confidence=cfg.POSE_MIN_DETECTION_CONF,
            min_tracking_confidence=cfg.POSE_MIN_TRACKING_CONF,
        )
        self.landmarks = None          # son algılanan landmark listesi
        self.world_landmarks = None    # 3D dünya koordinatları
        self.visible = False           # en az bir poz algılandı mı

    # ── Ana işleme ──────────────────────────────────────────────
    def process(self, frame: np.ndarray) -> bool:
        """
        BGR frame alır, poz çıkarır.
        Return: poz algılandıysa True.
        """
        frame.flags.writeable = False
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)
        frame.flags.writeable = True

        if results.pose_landmarks:
            self.landmarks = results.pose_landmarks.landmark
            self.world_landmarks = (
                results.pose_world_landmarks.landmark
                if results.pose_world_landmarks else None
            )
            self.visible = True
        else:
            self.landmarks = None
            self.world_landmarks = None
            self.visible = False

        return self.visible

    # ── Yardımcı erişimciler ────────────────────────────────────
    def get_landmark_px(self, idx: int, w: int, h: int):
        """
        Landmark'ı piksel koordinatına çevirir.
        Return: (x, y, z, visibility) veya None.
        """
        if self.landmarks is None:
            return None
        lm = self.landmarks[idx]
        return (lm.x * w, lm.y * h, lm.z, lm.visibility)

    def get_landmark_norm(self, idx: int):
        """
        Normalize [0,1] koordinatlarını döndürür.
        Return: (x, y, z, visibility) veya None.
        """
        if self.landmarks is None:
            return None
        lm = self.landmarks[idx]
        return (lm.x, lm.y, lm.z, lm.visibility)

    def get_all_landmarks_px(self, w: int, h: int) -> np.ndarray | None:
        """
        Tüm 33 landmark'ı piksel coord olarak (33, 4) ndarray döndürür.
        Sütunlar: [x_px, y_px, z, visibility]
        """
        if self.landmarks is None:
            return None
        pts = np.array(
            [(lm.x * w, lm.y * h, lm.z, lm.visibility) for lm in self.landmarks],
            dtype=np.float32,
        )
        return pts

    def get_body_points_px(self, w: int, h: int) -> dict[int, tuple[float, float]]:
        """
        Vücuda ait anahtar landmark'ları {idx: (x_px, y_px)} dict olarak döndürür.
        Sadece visibility > 0.5 olanlar dahil.
        """
        if self.landmarks is None:
            return {}
        body_indices = [
            cfg.LM_LEFT_SHOULDER, cfg.LM_RIGHT_SHOULDER,
            cfg.LM_LEFT_ELBOW, cfg.LM_RIGHT_ELBOW,
            cfg.LM_LEFT_WRIST, cfg.LM_RIGHT_WRIST,
            cfg.LM_LEFT_HIP, cfg.LM_RIGHT_HIP,
            cfg.LM_LEFT_KNEE, cfg.LM_RIGHT_KNEE,
            cfg.LM_LEFT_ANKLE, cfg.LM_RIGHT_ANKLE,
            cfg.LM_NOSE,
        ]
        result = {}
        for idx in body_indices:
            lm = self.landmarks[idx]
            if lm.visibility > 0.5:
                result[idx] = (lm.x * w, lm.y * h)
        return result

    def get_shoulder_distance_px(self, w: int, h: int) -> float:
        """Omuzlar arası piksel mesafesi — scale referansı olarak kullanılır."""
        ls = self.get_landmark_px(cfg.LM_LEFT_SHOULDER, w, h)
        rs = self.get_landmark_px(cfg.LM_RIGHT_SHOULDER, w, h)
        if ls is None or rs is None:
            return 100.0  # fallback
        return float(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))

    # ── Debug çizimi ────────────────────────────────────────────
    def draw_debug(self, frame: np.ndarray):
        """Landmark noktalarını ve iskelet bağlantılarını frame üzerine çizer."""
        if self.landmarks is None:
            return
        h, w = frame.shape[:2]
        pts = self.get_all_landmarks_px(w, h)
        if pts is None:
            return

        # İskelet bağlantıları
        for (a, b) in cfg.BODY_CONNECTIONS:
            if pts[a, 3] > 0.5 and pts[b, 3] > 0.5:
                p1 = (int(pts[a, 0]), int(pts[a, 1]))
                p2 = (int(pts[b, 0]), int(pts[b, 1]))
                cv2.line(frame, p1, p2, (0, 255, 0), 1, cv2.LINE_AA)

        # Noktalar
        for i in range(33):
            if pts[i, 3] > 0.5:
                cx, cy = int(pts[i, 0]), int(pts[i, 1])
                cv2.circle(frame, (cx, cy), 3, (0, 255, 255), -1, cv2.LINE_AA)

    # ── Temizlik ────────────────────────────────────────────────
    def release(self):
        self.pose.close()
