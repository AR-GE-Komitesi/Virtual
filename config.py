"""
Vibranium Nano-Protocol — Merkezi Konfigürasyon
Tüm sabitler, eşik değerleri, renkler ve fizik parametreleri burada tanımlanır.
"""

# ──────────────────────────── PENCERE ────────────────────────────
CAM_WIDTH = 640
CAM_HEIGHT = 480
PANEL_WIDTH = 340          # sağ panel genişliği
WINDOW_NAME = "Vibranium Nano-Protocol"

# ──────────────────────────── MEDIAPIPE ──────────────────────────
POSE_MODEL_COMPLEXITY = 1         # 0=lite, 1=full, 2=heavy
POSE_SMOOTH_LANDMARKS = True
POSE_MIN_DETECTION_CONF = 0.5
POSE_MIN_TRACKING_CONF = 0.5

SEG_MODEL_SELECTION = 1           # 0=general, 1=landscape (daha iyi performans)
SEG_MIN_CONFIDENCE = 0.6

# ──────────────────────────── LANDMARK İNDEKSLERİ ────────────────
LM_NOSE = 0
LM_LEFT_SHOULDER = 11
LM_RIGHT_SHOULDER = 12
LM_LEFT_ELBOW = 13
LM_RIGHT_ELBOW = 14
LM_LEFT_WRIST = 15
LM_RIGHT_WRIST = 16
LM_LEFT_HIP = 23
LM_RIGHT_HIP = 24
LM_LEFT_KNEE = 25
LM_RIGHT_KNEE = 26
LM_LEFT_ANKLE = 27
LM_RIGHT_ANKLE = 28
LM_LEFT_EYE = 2
LM_RIGHT_EYE = 5
LM_LEFT_EAR = 7
LM_RIGHT_EAR = 8
LM_MOUTH_LEFT = 9
LM_MOUTH_RIGHT = 10

# Vücut "iskelet" bağlantıları — zırh enerji hatları için
BODY_CONNECTIONS = [
    (LM_LEFT_SHOULDER, LM_RIGHT_SHOULDER),
    (LM_LEFT_SHOULDER, LM_LEFT_ELBOW),
    (LM_LEFT_ELBOW, LM_LEFT_WRIST),
    (LM_RIGHT_SHOULDER, LM_RIGHT_ELBOW),
    (LM_RIGHT_ELBOW, LM_RIGHT_WRIST),
    (LM_LEFT_SHOULDER, LM_LEFT_HIP),
    (LM_RIGHT_SHOULDER, LM_RIGHT_HIP),
    (LM_LEFT_HIP, LM_RIGHT_HIP),
    (LM_LEFT_HIP, LM_LEFT_KNEE),
    (LM_LEFT_KNEE, LM_LEFT_ANKLE),
    (LM_RIGHT_HIP, LM_RIGHT_KNEE),
    (LM_RIGHT_KNEE, LM_RIGHT_ANKLE),
]

# Yüz çerçevesi — maske göz bölgesi için
FACE_LANDMARKS = [LM_NOSE, LM_LEFT_EYE, LM_RIGHT_EYE, LM_LEFT_EAR, LM_RIGHT_EAR,
                   LM_MOUTH_LEFT, LM_MOUTH_RIGHT]

# ──────────────────────────── GESTURE ────────────────────────────
WAKANDA_THRESHOLD = 0.25          # normalize mesafe eşiği (göğüs merkezine yakınlık)
GESTURE_COOLDOWN = 10.0           # saniye — iki toggle arası min süre
GESTURE_HYSTERESIS = 3            # ardışık frame onay sayısı (3 = ~100ms)

# ──────────────────────────── RENKLER (BGR) ──────────────────────
COLOR_VIBRANIUM_PURPLE = (190, 47, 123)   # #7B2FBE → BGR
COLOR_DARK_PURPLE = (100, 20, 60)
COLOR_ENERGY_GLOW = (255, 100, 200)       # parlak mor glow
COLOR_NANO_BLACK = (15, 15, 15)           # neredeyse siyah
COLOR_NANO_DARK = (30, 25, 25)
COLOR_EYE_WHITE = (255, 255, 255)
COLOR_PANEL_BG = (20, 15, 18)             # koyu mor-siyah arka plan
COLOR_RESERVOIR_BLACK = (10, 10, 10)
COLOR_RESERVOIR_PURPLE = (160, 40, 100)
COLOR_RESERVOIR_GRAY = (60, 55, 55)
COLOR_RESERVOIR_GLOW = (200, 80, 180)
COLOR_TEXT = (200, 200, 200)

# Parçacık faz renkleri (uçuş sırasında parlak, yerleşince koyu)
COLOR_PARTICLE_FLYING = (200, 80, 180)       # parlak vibranium moru — uçuş
COLOR_PARTICLE_SETTLING = (120, 40, 100)      # sönen mor — yerleşme geçişi
COLOR_PARTICLE_RETREAT = (160, 60, 140)       # geri çekilme glow

# ──────────────────────────── PARÇACIK SİSTEMİ ──────────────────
MAX_PARTICLES = 2000
SPAWN_RATE = 500                  # parçacık/saniye (aktifleşme sırasında)
ATTRACTION_STRENGTH = 280.0
DAMPING = 0.94
TURBULENCE = 40.0
PARTICLE_MIN_SIZE = 2.0
PARTICLE_MAX_SIZE = 5.0
PARTICLE_LIFE_RANGE = (2.0, 5.0)  # saniye
BEZIER_CURVE_STRENGTH = 0.4       # eğrisel yol sapma şiddeti
SETTLE_DISTANCE = 8.0             # piksel — hedefe bu kadar yakınsa "yerleşti"

# ──────────────────────────── RESERVOIR ──────────────────────────
RESERVOIR_RADIUS = 110
RESERVOIR_THICKNESS = 28
RESERVOIR_SEGMENTS = [
    ("nano_black", 0.60, COLOR_RESERVOIR_BLACK),
    ("vibranium",  0.20, COLOR_RESERVOIR_PURPLE),
    ("carbon",     0.10, COLOR_RESERVOIR_GRAY),
    ("energy",     0.10, COLOR_RESERVOIR_GLOW),
]

# ──────────────────────────── ZIRH RENDER ────────────────────────
ARMOR_DARKEN_FACTOR = 0.12        # orijinal frame'in karartma oranı
ARMOR_EDGE_GLOW_THICKNESS = 2
ENERGY_LINE_THICKNESS = 2
ENERGY_PULSE_SPEED = 3.0          # radyan/saniye
ARMOR_SPREAD_SPEED = 0.3          # coverage_progress artış hızı / saniye
ARMOR_RETREAT_SPEED = 0.5         # deaktivasyon geri çekilme hızı / saniye

# ──────────────────────────── STAND MODU ─────────────────────────
IDLE_TIMEOUT = 30.0               # saniye — hareketsizlik sonrası otomatik reset

# ──────────────────────────── DEBUG ──────────────────────────────
DEBUG_DEFAULT = False
