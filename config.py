"""
Vibranium Nano-Protocol — Merkezi Konfigürasyon
═══════════════════════════════════════════════════
MCU Black Panther zırh sistemi için tüm sabitler.
"""

# ──────────────────────────── PENCERE ────────────────────────────
CAM_WIDTH = 640
CAM_HEIGHT = 480
PANEL_WIDTH = 340
WINDOW_NAME = "Vibranium Nano-Protocol"

# ──────────────────────────── MEDIAPIPE ──────────────────────────
POSE_MODEL_COMPLEXITY = 0
POSE_SMOOTH_LANDMARKS = True
POSE_MIN_DETECTION_CONF = 0.5
POSE_MIN_TRACKING_CONF = 0.5

SEG_MODEL_SELECTION = 1
SEG_MIN_CONFIDENCE = 0.6

# ──────────────────────────── LANDMARK İNDEKSLERİ ────────────────
LM_NOSE = 0
LM_LEFT_EYE_INNER = 1
LM_LEFT_EYE = 2
LM_LEFT_EYE_OUTER = 3
LM_RIGHT_EYE_INNER = 4
LM_RIGHT_EYE = 5
LM_RIGHT_EYE_OUTER = 6
LM_LEFT_EAR = 7
LM_RIGHT_EAR = 8
LM_MOUTH_LEFT = 9
LM_MOUTH_RIGHT = 10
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

# İskelet bağlantıları — enerji hatları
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

FACE_LANDMARKS = [LM_NOSE, LM_LEFT_EYE, LM_RIGHT_EYE, LM_LEFT_EAR, LM_RIGHT_EAR,
                   LM_MOUTH_LEFT, LM_MOUTH_RIGHT]

# ──────────────────────────── GESTURE ────────────────────────────
WAKANDA_THRESHOLD = 0.25
GESTURE_COOLDOWN = 3.0
GESTURE_HYSTERESIS = 3

# ══════════════════════════════════════════════════════════════════
# RENKLER (BGR)
# ══════════════════════════════════════════════════════════════════

# ── Zırh malzeme ────────────────────────────────────────────────
SUIT_BASE_COLOR = (14, 12, 16)            # (eski) — artık luminance remap kullanılıyor
SUIT_HIGHLIGHT_COLOR = (38, 35, 42)       # hafif metalik yansıma
SUIT_LUM_MIN = 8                          # zırh yüzey minimum parlaklık
SUIT_LUM_MAX = 55                         # zırh yüzey maksimum parlaklık (specular hariç)
SUIT_LUM_GAMMA = 0.6                      # gamma eğrisi — highlight detayını korur
SUIT_TINT_BGR = (1.06, 0.94, 1.02)        # BGR renk tonu — soğuk mavi-mor metal kayması
SUIT_NOISE_AMPLITUDE = 3                  # karbon fiber mikro doku derinliği (±pixel)
SUIT_CLAHE_CLIP = 2.0                     # CLAHE kontrast sınırı
SUIT_CLAHE_GRID = (8, 8)                  # CLAHE grid boyutu
SPECULAR_THRESHOLD = 100                  # specular hesaplama eşiği (grayscale)
SPECULAR_INTENSITY = 0.35                 # specular şiddeti (0-1)
SPECULAR_TINT = (0.70, 0.65, 0.80)       # specular renk tonu (B,G,R — soğuk gümüş-mavi)
SPECULAR_BLUR = (9, 9)                    # specular blur kernel

# ── Panel çizgileri ─────────────────────────────────────────────
PANEL_LINE_COLOR = (35, 30, 42)           # pasif panel çizgi rengi — koyu oluk
PANEL_LINE_ACTIVE = (155, 25, 115)        # aktif (kinetik) panel çizgi rengi — derin mor
PANEL_LINE_WIDTH = 2                      # pasif panel çizgi kalınlığı
PANEL_GLOW_WIDTH = 3                      # aktif glow çekirdek genişliği
PANEL_GLOW_BLUR = (17, 17)               # aktif glow blur kernel — geniş yumuşak hale
PANEL_CACHE_THRESHOLD = 4.0              # px — landmark hareket eşiği (yeniden hesaplama)

# ── Vibranium enerji ────────────────────────────────────────────
COLOR_VIBRANIUM_PURPLE = (180, 40, 140)   # ana vibranium moru
COLOR_DARK_PURPLE = (60, 10, 35)          # koyu mürdüm alt ton
COLOR_ENERGY_GLOW = (140, 30, 105)        # derin mor glow — neon değil

# ── Kask ────────────────────────────────────────────────────────
HELMET_EAR_HEIGHT = 10                    # kedi kulak yüksekliği (px) — %8 baş yüksekliği
HELMET_EAR_WIDTH = 6                      # kedi kulak taban genişliği (px) — %60 yükseklik
HELMET_EAR_COLOR = None                   # None = çevreleyen yüzeyden dinamik alınır
HELMET_EAR_EDGE = None                    # None = kenar çizgisi yok (MCU'da görünmez)
EYE_SLIT_WIDTH = 20                       # göz yarığı genişliği (px)
EYE_SLIT_HEIGHT = 2                       # göz yarığı yüksekliği (px) — 10:1 oran
EYE_SLIT_ANGLE = 15                       # derece — çekik açı
EYE_SLIT_COLOR = (215, 210, 230)          # göz yarığı rengi — gümüşi beyaz
EYE_SLIT_GLOW_INTENSITY = 0.15            # göz glow yoğunluğu
EYE_SLIT_GLOW_BLUR = (5, 5)              # göz glow blur kernel
NOSE_RIDGE_WIDTH = 2                      # burun sırtı çizgi genişliği
NOSE_RIDGE_COLOR = (50, 46, 55)           # burun sırtı — koyu gümüş
FOREHEAD_LINE_COLOR = (38, 35, 42)        # alın panel çizgileri
CHIN_LINE_COLOR = (38, 35, 42)            # çene hattı

# ── Kolye ───────────────────────────────────────────────────────
NECKLACE_TOOTH_COUNT = 7                  # diş sayısı — MCU'da 5-7 görünür
NECKLACE_TOOTH_HEIGHT = 7                 # merkez diş yüksekliği (px) — omuz mesafesinin %6'sı
NECKLACE_TOOTH_WIDTH = 4                  # merkez diş taban genişliği (px)
NECKLACE_COLOR = (200, 195, 210)          # krom highlight
NECKLACE_EDGE_COLOR = (120, 115, 128)     # diş kenar çizgisi
NECKLACE_INNER_COLOR = (110, 105, 125)    # diş iç dolgu — metalik
NECKLACE_HIGHLIGHT_COLOR = (200, 195, 210) # üst kenar highlight
NECKLACE_BODY_COLOR = (70, 65, 80)        # alt gövde koyu

# ── Kinetik enerji ──────────────────────────────────────────────
KINETIC_COVERAGE_THRESHOLD = 0.85         # coverage > bu değerde kinetik aktif
KINETIC_PULSE_SPEED = 2.0                 # radyan/saniye
KINETIC_GLOW_INTENSITY = 0.25             # glow şiddeti (0-1) — yumuşak, geniş alana dağılmış

# ── Kenar glow ──────────────────────────────────────────────────
EDGE_GLOW_DILATE = 3                     # kenar genişletme iterasyonu — pürüzsüz kenar
EDGE_GLOW_BLUR = 25                      # blur kernel boyutu — geniş yumuşak hale
EDGE_GLOW_INTENSITY = 0.18               # glow şiddeti (0-1) — zarif rim ışığı
EDGE_GLOW_PULSE_SPEED = 0.5              # nabız hızı (rad/s) — sakin nefes efekti
EDGE_GLOW_PULSE_MIN = 0.6                # nabız minimum (0-1)

# ── Genel render ────────────────────────────────────────────────
ARMOR_SPREAD_SPEED = 0.4
ARMOR_RETREAT_SPEED = 0.6

# ── UI renkleri ─────────────────────────────────────────────────
COLOR_NANO_BLACK = (12, 12, 14)
COLOR_NANO_DARK = (22, 20, 24)
COLOR_NANO_SILVER = (55, 52, 58)
COLOR_EYE_WHITE = (255, 255, 255)
COLOR_PANEL_BG = (14, 10, 16)
COLOR_RESERVOIR_BLACK = (8, 8, 10)
COLOR_RESERVOIR_PURPLE = (120, 30, 80)
COLOR_RESERVOIR_GRAY = (45, 42, 48)
COLOR_RESERVOIR_GLOW = (180, 50, 160)
COLOR_TEXT = (180, 180, 180)

# ── Parçacık faz renkleri ───────────────────────────────────────
COLOR_PARTICLE_FLYING = (120, 25, 95)     # koyu mor — ışıma azaltılmış
COLOR_PARTICLE_SETTLING = (50, 18, 40)
COLOR_PARTICLE_RETREAT = (110, 30, 90)
COLOR_PARTICLE_TRAIL = (80, 22, 65)

# ──────────────────────────── PARÇACIK SİSTEMİ ──────────────────
MAX_PARTICLES = 1200
SPAWN_RATE = 500
ATTRACTION_STRENGTH = 400.0
DAMPING = 0.90
TURBULENCE = 18.0
PARTICLE_MIN_SIZE = 0.5
PARTICLE_MAX_SIZE = 4.0
PARTICLE_LIFE_RANGE = (2.5, 6.0)
BEZIER_CURVE_STRENGTH = 0.20
SETTLE_DISTANCE = 5.0

# ──────────────────────────── RESERVOIR ──────────────────────────
RESERVOIR_RADIUS = 110
RESERVOIR_THICKNESS = 28
RESERVOIR_SEGMENTS = [
    ("nano_black", 0.60, COLOR_RESERVOIR_BLACK),
    ("vibranium",  0.20, COLOR_RESERVOIR_PURPLE),
    ("carbon",     0.10, COLOR_RESERVOIR_GRAY),
    ("energy",     0.10, COLOR_RESERVOIR_GLOW),
]

# ──────────────────────────── STAND MODU ─────────────────────────
IDLE_TIMEOUT = 30.0

# ──────────────────────────── DEBUG ──────────────────────────────
DEBUG_DEFAULT = False
