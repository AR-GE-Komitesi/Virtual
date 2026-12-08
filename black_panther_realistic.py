"""
Black Panther — Gerçekçi 3D Render Motoru
==========================================
NumPy + OpenCV + SciPy tabanlı height-map rendering.
TensorFlow (varsa) post-processing için kullanılır.

MEVCUT CANVAS TASARIMININ SERT ELEŞTİRİSİ:
─────────────────────────────────────────────
1. DÜZ SİLUET: Sıfır 3D derinlik. Karton kesme gibi. Gerçek kostümde kas yapısı
   (pectoral, deltoid, trapezius, bicep) net şekilde belli — mevcut: düz siyah gölge.
2. PANEL ÇİZGİLERİ YANLIŞ: Referanslarda oluklar yüzeyin İÇİNE kazınmış —
   mevcut: üzerine çizilmiş parlak mor çizgiler. Tamamen ters yaklaşım.
3. GÖZ YARIKLARI AMATÖRCE: Referanslarda çok dar (10:1 en-boy), keskin açılı,
   yukarı eğimli — mevcut: oval beyaz lekeler.
4. KASK GEOMETRİSİ YOK: Referanslarda geometrik faset yapısı belirgin —
   mevcut: düz yumurta şekli, hiçbir açısal detay yok.
5. KOLYE GÖRÜNMÜYOR: Referanslarda krom/gümüş parlak 7 diş çok belirgin —
   mevcut: ya görünmüyor ya çok küçük/flu.
6. MOR PARILTISI AŞIRI: Gerçek kostümde mor enerji çok subtle, sadece aksiyon
   sahnelerinde belirgin — mevcut: her yer mor yanıyor.
7. YÜZEY DOKUSU YOK: Gerçek kostümde altıgen/üçgen micro-weave var —
   mevcut: saf düz renk, hiç doku yok.
8. VÜCUT ORANLARI ANATOMİK DEĞİL: Omuzlar dar, gövde silindirik, kol belirsiz.
9. IŞIKLANDIRMA DÜZ: Tek yönlü düz aydınlatma. Gerçek kostümde multi-light
   setup belirgin (key+fill+rim). Kenar ışığı 3D form veriyor.
10. MALZEME MODELİ YOK: Phong/PBR shading yok, fresnel yok, roughness yok.

YENİ YAKLAŞIM:
─────────────────────────────────────────────
- Height map tabanlı 3D body modeling (her uzuv elipsoid/silindir)
- Kas tanımları depth map'e ekleniyor
- Panel çizgileri height map'ten ÇIKARILIYOR (oluk olarak)
- Hex micro-texture bump map olarak ekleniyor
- Normal vektörler Sobel gradient ile hesaplanıyor
- 3-ışık Phong shading (key + fill + rim)
- Chrome material necklace (ayrı malzeme)
- Emissive eye slits
- Post-processing: color grade, vignette
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, uniform_filter
import os
import sys
import time
import json
import base64

try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False

# ═══════════════════════════════════════════════════════════════════
# SAYISAL PARAMETRELER — 3 MCU Referans Görselinden Çıkarılan
# ═══════════════════════════════════════════════════════════════════

P = {}  # Master parameter dict (for JSON export)

# ─── Canvas ───
W, H = 1000, 1400
P['canvas'] = {'width': W, 'height': H}

# ─── Renk Paleti (BGR — OpenCV formatı) ───
COLORS = {
    'suit_base':        np.array([32, 24, 25]),      # Çok koyu siyah-mor
    'suit_mid':         np.array([42, 32, 35]),      # Orta ton
    'suit_light':       np.array([58, 45, 48]),      # Yükseltilmiş yüzey
    'suit_highlight':   np.array([82, 65, 70]),      # Speküler vurgu
    'panel_groove':     np.array([20, 14, 16]),      # Oluk gölge
    'panel_edge':       np.array([55, 42, 48]),      # Oluk kenarı
    'chrome_bright':    np.array([218, 200, 205]),   # Parlak krom
    'chrome_mid':       np.array([158, 140, 148]),   # Orta krom
    'chrome_dark':      np.array([88, 70, 78]),      # Koyu krom
    'chrome_shadow':    np.array([48, 38, 42]),      # Krom gölge
    'eye_core':         np.array([235, 218, 222]),   # Göz merkezi
    'eye_glow':         np.array([210, 175, 185]),   # Göz parıltısı
    'eye_socket':       np.array([14, 8, 10]),       # Göz çukuru
    'energy_purple':    np.array([168, 42, 135]),    # Vibranium moru
    'bg_dark':          np.array([8, 4, 6]),         # Arka plan
}
P['colors'] = {k: v.tolist() for k, v in COLORS.items()}

# ─── Vücut Oranları (canvas oranı olarak) ───
BODY = {
    'head_cx':          0.500,
    'head_top_y':       0.040,
    'head_bot_y':       0.235,
    'head_rx':          0.118,    # Yarı genişlik (şakak)
    'head_ry':          0.098,    # Yarı yükseklik
    'head_depth':       0.82,     # Derinlik haritası maks

    'jaw_rx':           0.100,
    'jaw_angle_y':      0.210,
    'jaw_taper':        0.85,

    'neck_top_y':       0.235,
    'neck_bot_y':       0.300,
    'neck_rx':          0.058,
    'neck_depth':       0.55,

    'shoulder_y':       0.320,
    'shoulder_span':    0.740,
    'shoulder_depth':   0.58,
    'deltoid_y':        0.375,
    'deltoid_rx':       0.088,
    'deltoid_ry':       0.048,
    'deltoid_depth':    0.52,

    'trapezius_y':      0.290,
    'trapezius_rx':     0.135,
    'trapezius_ry':     0.040,
    'trapezius_depth':  0.48,

    'chest_y':          0.395,
    'chest_rx':         0.190,
    'chest_ry':         0.085,
    'chest_depth':      0.72,

    'pec_offset_x':     0.080,
    'pec_rx':           0.072,
    'pec_ry':           0.042,
    'pec_depth':        0.14,
    'pec_y':            0.380,

    'sternum_width':    0.008,
    'sternum_depth':    0.06,

    'torso_mid_y':      0.520,
    'torso_mid_rx':     0.160,
    'torso_mid_ry':     0.080,
    'torso_mid_depth':  0.62,

    'torso_bot_y':      0.660,
    'torso_bot_rx':     0.140,
    'torso_bot_ry':     0.100,
    'torso_bot_depth':  0.52,

    'abs_row_count':    3,
    'abs_spacing':      0.050,
    'abs_start_y':      0.440,
    'abs_depth':        0.04,

    'arm_l_cx':         0.198,
    'arm_r_cx':         0.802,
    'arm_top_y':        0.360,
    'arm_bot_y':        0.750,
    'arm_rx':           0.042,
    'arm_depth':        0.42,

    'bicep_y':          0.420,
    'bicep_rx':         0.048,
    'bicep_ry':         0.045,
    'bicep_depth_add':  0.10,
    'forearm_y':        0.580,
    'forearm_rx':       0.038,

    'lower_body_y':     0.750,
    'lower_body_rx':    0.180,
    'lower_body_ry':    0.200,
    'lower_body_depth': 0.48,
}
P['body'] = BODY

# ─── Kask Geometrisi ───
HELMET = {
    'ear_height_ratio':     0.068,
    'ear_base_width_ratio': 0.072,
    'ear_tip_width_ratio':  0.012,
    'ear_tilt_deg':         13,
    'ear_x_offset_ratio':   0.30,
    'ear_inner_curve':      0.28,

    'eye_slit_width_ratio':  0.185,
    'eye_slit_height_ratio': 0.016,
    'eye_y_ratio':           0.465,
    'eye_tilt_deg':          14,
    'eye_spacing_ratio':     0.155,
    'eye_glow_blur_px':      8,
    'eye_glow_intensity':    0.55,

    'forehead_v_angle_deg':  27,
    'forehead_v_start_y':    0.170,
    'forehead_v_length':     0.155,
    'forehead_line_width':   1.8,
    'forehead_side_count':   2,

    'nose_ridge_len_ratio':  0.120,
    'nose_ridge_start_y':    0.515,
    'nose_ridge_width_px':   2.0,

    'brow_ridge_y_ratio':    0.385,
    'brow_ridge_width':      0.52,
    'brow_ridge_thickness':  2.8,

    'cheek_line_count':      2,
    'jaw_line_width':        1.5,
    'chin_curve_ratio':      0.075,
}
P['helmet'] = HELMET

# ─── Kolye ───
NECKLACE = {
    'tooth_count':           7,
    'center_height_px':      24,
    'width_height_ratio':    0.38,
    'v_angle_deg':           130,
    'band_width_px':         3.0,
    'band_curve':            0.055,
    'span_ratio':            0.45,
    'y_position_ratio':      0.302,
    'spacing_power':         1.7,
    'height_falloff':        0.52,
    'tip_radius':            0.8,
}
P['necklace'] = NECKLACE

# ─── Panel Çizgileri ───
PANELS = {
    'groove_width_px':       2.2,
    'groove_depth':          0.12,
    'groove_blur':           1.5,

    'chest_v_angle_deg':     28,
    'chest_v_origin_y':      0.350,
    'chest_panel_pairs':     3,
    'chest_cross_angle_deg': 52,
    'chest_cross_pairs':     3,

    'shoulder_curve_count':  3,
    'shoulder_curve_spacing': 0.022,

    'torso_angle_deg':       30,
    'torso_pairs':           3,

    'arm_chevron_angle_deg': 36,
    'arm_chevron_count':     5,
    'arm_chevron_spacing':   0.040,
    'forearm_lines':         2,

    'hex_size_px':           10,
    'hex_bump_depth':        0.018,
    'hex_line_width':        0.5,
}
P['panels'] = PANELS

# ─── Yüzey Malzemesi (PBR-like) ───
MATERIAL = {
    'ambient':              0.07,
    'diffuse':              0.48,
    'specular':             0.28,
    'specular_power':       32,
    'roughness':            0.72,
    'metallic':             0.12,
    'fresnel_power':        3.2,
    'fresnel_intensity':    0.14,
}
P['material'] = MATERIAL

# ─── Aydınlatma (Yön vektörleri) ───
def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

LIGHTS = [
    {
        'name': 'key_light',
        'direction': normalize(np.array([0.35, -0.55, 0.75])),
        'color': np.array([1.00, 0.97, 0.95]),
        'intensity': 1.0,
    },
    {
        'name': 'fill_light',
        'direction': normalize(np.array([-0.30, -0.25, 0.65])),
        'color': np.array([0.82, 0.80, 0.88]),
        'intensity': 0.38,
    },
    {
        'name': 'rim_light',
        'direction': normalize(np.array([0.0, -0.15, -0.85])),
        'color': np.array([0.65, 0.55, 0.80]),
        'intensity': 0.55,
    },
]
P['lights'] = [{'name': l['name'], 'direction': l['direction'].tolist(),
                'color': l['color'].tolist(), 'intensity': l['intensity']} for l in LIGHTS]

# ─── Post-processing ───
POST = {
    'edge_glow_width_px':   6,
    'edge_glow_intensity':  0.12,
    'vignette_strength':    0.45,
    'color_grade_purple':   0.04,
    'gamma':                0.92,
}
P['post_processing'] = POST


# ═══════════════════════════════════════════════════════════════════
# YARDIMCI FONKSİYONLAR
# ═══════════════════════════════════════════════════════════════════

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


def add_ellipsoid(hmap, cx_r, cy_r, rx_r, ry_r, max_d, y_range=None):
    """Elipsoid derinlik profili ekle (height map'e)"""
    cx = cx_r * W
    cy = cy_r * H
    rx = max(rx_r * W, 1)
    ry = max(ry_r * H, 1)
    dx = (XX - cx) / rx
    dy = (YY - cy) / ry
    r2 = dx * dx + dy * dy
    z = np.where(r2 < 1.0, np.sqrt(np.maximum(0, 1.0 - r2)) * max_d, 0)
    if y_range:
        y_mask = (YY >= y_range[0] * H) & (YY <= y_range[1] * H)
        z = z * y_mask
    np.maximum(hmap, z, out=hmap)
    return hmap


def add_cylinder(hmap, cx_r, y_top_r, y_bot_r, rx_r, max_d, taper_top=1.0, taper_bot=1.0):
    """Silindir derinlik profili (boyun, kollar)"""
    cx = cx_r * W
    y_top = y_top_r * H
    y_bot = y_bot_r * H
    rx = max(rx_r * W, 1)

    y_frac = np.clip((YY - y_top) / max(y_bot - y_top, 1), 0, 1)
    rx_local = rx * (taper_top + (taper_bot - taper_top) * y_frac)

    dx = (XX - cx) / np.maximum(rx_local, 1)
    r2 = dx * dx
    y_mask = (YY >= y_top) & (YY <= y_bot)
    z = np.where((r2 < 1.0) & y_mask, np.sqrt(np.maximum(0, 1.0 - r2)) * max_d, 0)
    np.maximum(hmap, z, out=hmap)
    return hmap


def subtract_groove(hmap, points, width_px, depth, blur_sigma=1.0):
    """Panel oluk çizgisini height map'ten çıkar"""
    groove = np.zeros((H, W), dtype=np.float32)
    pts = np.array(points, dtype=np.int32)
    cv2.polylines(groove, [pts], False, 1.0, thickness=max(1, int(width_px)))
    if blur_sigma > 0:
        groove = gaussian_filter(groove, sigma=blur_sigma)
    groove = np.clip(groove, 0, 1)
    hmap -= groove * depth
    np.maximum(hmap, 0, out=hmap)
    return hmap


def compute_normals(hmap, scale=2.0):
    """Height map'ten normal vektörler hesapla (Sobel gradient)"""
    dx = cv2.Sobel(hmap, cv2.CV_32F, 1, 0, ksize=3) * scale
    dy = cv2.Sobel(hmap, cv2.CV_32F, 0, 1, ksize=3) * scale
    nz = np.ones_like(hmap)
    length = np.sqrt(dx*dx + dy*dy + nz*nz)
    normals = np.stack([-dx/length, -dy/length, nz/length], axis=-1)
    return normals


def phong_shade(normals, mask, lights, mat, base_color_bgr):
    """Multi-light Phong shading"""
    h, w = normals.shape[:2]
    result = np.zeros((h, w, 3), dtype=np.float32)
    base = base_color_bgr.astype(np.float32) / 255.0

    # View direction (toward camera)
    view = np.array([0, 0, 1], dtype=np.float32)

    # Ambient
    ambient = mat['ambient'] * base
    result += ambient[np.newaxis, np.newaxis, :]

    for light in lights:
        L = light['direction'].astype(np.float32)
        lcol = light['color'].astype(np.float32)[::-1]  # RGB to BGR
        lint = light['intensity']

        # Diffuse: max(0, N·L)
        NdotL = np.sum(normals * L[np.newaxis, np.newaxis, :], axis=-1)
        NdotL = np.maximum(NdotL, 0)

        diff = mat['diffuse'] * NdotL[:, :, np.newaxis] * base[np.newaxis, np.newaxis, :] * lcol[np.newaxis, np.newaxis, :] * lint
        result += diff

        # Specular: max(0, R·V)^n
        # R = 2*(N·L)*N - L
        NdotL_3d = NdotL[:, :, np.newaxis]
        R = 2 * NdotL_3d * normals - L[np.newaxis, np.newaxis, :]
        RdotV = np.sum(R * view[np.newaxis, np.newaxis, :], axis=-1)
        RdotV = np.maximum(RdotV, 0)
        spec_factor = np.power(RdotV, mat['specular_power'])
        spec = mat['specular'] * spec_factor[:, :, np.newaxis] * lcol[np.newaxis, np.newaxis, :] * lint
        result += spec

    # Fresnel edge brightening
    NdotV = np.sum(normals * view[np.newaxis, np.newaxis, :], axis=-1)
    NdotV = np.clip(NdotV, 0, 1)
    fresnel = mat['fresnel_intensity'] * np.power(1.0 - NdotV, mat['fresnel_power'])
    fresnel_color = np.array([0.80, 0.65, 0.70], dtype=np.float32)  # Slight purple
    result += fresnel[:, :, np.newaxis] * fresnel_color[np.newaxis, np.newaxis, :]

    # Apply mask
    result *= mask[:, :, np.newaxis]

    return np.clip(result, 0, 1)


# ═══════════════════════════════════════════════════════════════════
# ANA RENDER PIPELINE
# ═══════════════════════════════════════════════════════════════════

def render():
    t0 = time.time()
    print("[1/10] Vücut height map oluşturuluyor...")

    hmap = np.zeros((H, W), dtype=np.float32)
    B = BODY

    # ── HEAD (elipsoid) ──
    head_cy = (B['head_top_y'] + B['head_bot_y']) / 2
    add_ellipsoid(hmap, B['head_cx'], head_cy, B['head_rx'], B['head_ry'], B['head_depth'])

    # ── NECK (silindir, hafif daralan) ──
    add_cylinder(hmap, B['head_cx'], B['neck_top_y'], B['neck_bot_y'],
                 B['neck_rx'], B['neck_depth'], taper_top=0.85, taper_bot=1.15)

    # ── TRAPEZIUS (boyun-omuz bağlantısı) ──
    add_ellipsoid(hmap, B['head_cx'], B['trapezius_y'],
                  B['trapezius_rx'], B['trapezius_ry'], B['trapezius_depth'])

    # ── SHOULDERS (sol + sağ deltoid) ──
    sh_l_cx = B['head_cx'] - B['shoulder_span'] / 2 + 0.06
    sh_r_cx = B['head_cx'] + B['shoulder_span'] / 2 - 0.06
    add_ellipsoid(hmap, sh_l_cx, B['shoulder_y'],
                  B['deltoid_rx'], B['deltoid_ry'], B['deltoid_depth'])
    add_ellipsoid(hmap, sh_r_cx, B['shoulder_y'],
                  B['deltoid_rx'], B['deltoid_ry'], B['deltoid_depth'])

    # ── CHEST (ana göğüs) ──
    add_ellipsoid(hmap, B['head_cx'], B['chest_y'],
                  B['chest_rx'], B['chest_ry'], B['chest_depth'])

    # ── PECTORAL kasları (sol + sağ) ──
    add_ellipsoid(hmap, B['head_cx'] - B['pec_offset_x'], B['pec_y'],
                  B['pec_rx'], B['pec_ry'], B['pec_depth'] + hmap[
                      int(B['pec_y']*H), int((B['head_cx']-B['pec_offset_x'])*W)])
    add_ellipsoid(hmap, B['head_cx'] + B['pec_offset_x'], B['pec_y'],
                  B['pec_rx'], B['pec_ry'], B['pec_depth'] + hmap[
                      int(B['pec_y']*H), int((B['head_cx']+B['pec_offset_x'])*W)])

    # ── TORSO (orta ve alt gövde) ──
    add_ellipsoid(hmap, B['head_cx'], B['torso_mid_y'],
                  B['torso_mid_rx'], B['torso_mid_ry'], B['torso_mid_depth'])
    add_ellipsoid(hmap, B['head_cx'], B['torso_bot_y'],
                  B['torso_bot_rx'], B['torso_bot_ry'], B['torso_bot_depth'])

    # ── LOWER BODY filler ──
    add_ellipsoid(hmap, B['head_cx'], B['lower_body_y'],
                  B['lower_body_rx'], B['lower_body_ry'], B['lower_body_depth'])

    # ── ARMS (silindir) ──
    for arm_cx in [B['arm_l_cx'], B['arm_r_cx']]:
        add_cylinder(hmap, arm_cx, B['arm_top_y'], B['arm_bot_y'],
                     B['arm_rx'], B['arm_depth'], taper_top=1.15, taper_bot=0.82)
        # Bicep kabarıklığı
        add_ellipsoid(hmap, arm_cx, B['bicep_y'],
                      B['bicep_rx'], B['bicep_ry'], B['bicep_depth_add'] +
                      hmap[int(B['bicep_y']*H), int(arm_cx*W)])

    # ── Sternum oluğu (göğüs merkez çizgisi) ──
    sternum_w = B['sternum_width'] * W
    sternum_mask = np.abs(XX - B['head_cx'] * W) < sternum_w
    chest_region = (YY > B['chest_y'] * H - 40) & (YY < B['torso_mid_y'] * H + 20)
    hmap -= sternum_mask * chest_region * B['sternum_depth']
    hmap = np.maximum(hmap, 0)

    # ── Abdominal kas ayrımları ──
    for i in range(B['abs_row_count']):
        y = int((B['abs_start_y'] + i * B['abs_spacing']) * H)
        if 0 < y < H:
            cx_px = int(B['head_cx'] * W)
            half_w = int(B['torso_mid_rx'] * W * 0.6)
            pts = np.array([[cx_px - half_w, y], [cx_px + half_w, y]], dtype=np.int32)
            subtract_groove(hmap, pts, 2.0, B['abs_depth'], blur_sigma=2.0)

    # Smooth the height map
    hmap = gaussian_filter(hmap, sigma=3.0)

    print(f"    Height map: min={hmap.min():.3f}, max={hmap.max():.3f}")

    # ── BODY MASK ──
    print("[2/10] Vücut maskesi oluşturuluyor...")
    body_mask = (hmap > 0.01).astype(np.float32)
    body_mask = gaussian_filter(body_mask, sigma=2.0)
    body_mask = np.clip(body_mask * 2.0, 0, 1)

    # ═══ HEX MICRO-TEXTURE ═══
    print("[3/10] Hex micro-texture oluşturuluyor...")
    hex_bump = create_hex_bump(H, W, PANELS['hex_size_px'], PANELS['hex_line_width'])
    hex_bump = gaussian_filter(hex_bump, sigma=0.5)
    hmap += hex_bump * PANELS['hex_bump_depth'] * body_mask

    # ═══ PANEL GROOVES ═══
    print("[4/10] Panel olukları kazınıyor...")
    hmap = carve_panel_grooves(hmap)

    # ═══ NORMALS ═══
    print("[5/10] Normal vektörler hesaplanıyor...")
    normals = compute_normals(hmap, scale=3.0)

    # ═══ PHONG SHADING ═══
    print("[6/10] Phong aydınlatma uygulanıyor...")
    shaded = phong_shade(normals, body_mask, LIGHTS, MATERIAL, COLORS['suit_base'])

    # Convert to uint8
    img = (shaded * 255).astype(np.uint8)

    # ═══ HELMET DETAILS ═══
    print("[7/10] Kask detayları çiziliyor...")
    img = draw_helmet_details(img, hmap)

    # ═══ EYES ═══
    print("[7b/10] Göz yarıkları...")
    img = draw_eyes(img)

    # ═══ NECKLACE ═══
    print("[8/10] Kolye render ediliyor...")
    img = draw_necklace(img)

    # ═══ EDGE GLOW ═══
    print("[9/10] Kenar parıltısı...")
    img = add_edge_glow(img, body_mask)

    # ═══ BACKGROUND ═══
    bg = create_background()
    # Composite: bg where mask is 0, suit where mask > 0
    mask3 = body_mask[:, :, np.newaxis]
    img = (img.astype(np.float32) * mask3 + bg.astype(np.float32) * (1 - mask3)).astype(np.uint8)

    # ═══ POST-PROCESSING ═══
    print("[10/10] Post-processing...")
    img = post_process(img)

    elapsed = time.time() - t0
    print(f"\n[OK] Render tamamlandı: {elapsed:.2f}s")
    return img


# ═══════════════════════════════════════════════════════════════════
# DETAYLI RENDER FONKSİYONLARI
# ═══════════════════════════════════════════════════════════════════

def create_hex_bump(h, w, size, line_w):
    """Altıgen mikro-doku bump map"""
    bump = np.zeros((h, w), dtype=np.float32)
    hex_w = np.sqrt(3) * size
    hex_h = size * 2
    rows = int(h / (hex_h * 0.75)) + 2
    cols = int(w / hex_w) + 2

    for row in range(rows):
        for col in range(cols):
            x_off = (row % 2) * (hex_w / 2)
            hx = int(col * hex_w + x_off)
            hy = int(row * hex_h * 0.75)
            pts = []
            for i in range(6):
                angle = np.pi / 3 * i - np.pi / 6
                px = int(hx + size * 0.90 * np.cos(angle))
                py = int(hy + size * 0.90 * np.sin(angle))
                pts.append([px, py])
            pts = np.array(pts, dtype=np.int32)
            cv2.polylines(bump, [pts], True, 1.0, thickness=max(1, int(line_w)))

    return bump


def carve_panel_grooves(hmap):
    """Anatomik panel çizgilerini oluk olarak kaz"""
    PL = PANELS
    gw = PL['groove_width_px']
    gd = PL['groove_depth']
    gb = PL['groove_blur']
    cx = int(BODY['head_cx'] * W)
    head_cy = int(((BODY['head_top_y'] + BODY['head_bot_y']) / 2) * H)
    head_top = int(BODY['head_top_y'] * H)
    head_bot = int(BODY['head_bot_y'] * H)
    head_h = head_bot - head_top
    head_w = int(BODY['head_rx'] * W * 2)
    face_w = int(head_w * 0.85)

    chest_y = int(BODY['chest_y'] * H)
    torso_w = int(BODY['chest_rx'] * W * 2)
    sh_l = int((BODY['head_cx'] - BODY['shoulder_span']/2) * W)
    sh_r = int((BODY['head_cx'] + BODY['shoulder_span']/2) * W)

    # ── FOREHEAD V-lines ──
    HLM = HELMET
    v_angle = HLM['forehead_v_angle_deg'] * np.pi / 180
    v_start_y = head_top + int(HLM['forehead_v_start_y'] * head_h)
    v_len = int(HLM['forehead_v_length'] * head_h)

    # Right V
    vx = cx + int(np.sin(v_angle) * v_len)
    vy = v_start_y + int(np.cos(v_angle) * v_len)
    subtract_groove(hmap, [[cx, v_start_y], [vx, vy]], gw, gd * 0.6, gb)
    # Left V
    subtract_groove(hmap, [[cx, v_start_y], [cx - (vx - cx), vy]], gw, gd * 0.6, gb)

    # ── Forehead side curves ──
    for side in [-1, 1]:
        for i in range(1, HLM['forehead_side_count'] + 1):
            off = int(i * head_w * 0.10)
            sx = cx + side * (int(head_w * 0.08) + off)
            sy = head_top + int(head_h * 0.15) + i * 8
            ex = cx + side * (int(head_w * 0.28) + off)
            ey = head_top + int(head_h * 0.38) + i * 5
            mx = cx + side * (int(head_w * 0.18) + off)
            my = sy - 6
            pts = _bezier_pts(sx, sy, mx, my, ex, ey, 20)
            subtract_groove(hmap, pts, gw * 0.8, gd * 0.4, gb)

    # ── Brow ridge ──
    brow_y = head_top + int(HLM['brow_ridge_y_ratio'] * head_h)
    brow_hw = int(face_w * HLM['brow_ridge_width'] / 2)
    for side in [-1, 1]:
        pts = _bezier_pts(
            cx + side * 8, brow_y + 2,
            cx + side * int(brow_hw * 0.6), brow_y - 6,
            cx + side * brow_hw, brow_y + 6, 25)
        subtract_groove(hmap, pts, gw * 1.2, gd * 0.5, gb)

    # ── Cheek lines ──
    cheek_y = int(BODY['jaw_angle_y'] * H) - 20
    jaw_w = int(BODY['jaw_rx'] * W * 2)
    for side in [-1, 1]:
        for i in range(HLM['cheek_line_count']):
            sx = cx + side * (int(face_w * 0.10) + i * 10)
            sy = cheek_y - 10 + i * 8
            ex = cx + side * (int(jaw_w * 0.38) + i * 5)
            ey = int(BODY['jaw_angle_y'] * H) + 8 + i * 8
            mx = cx + side * (int(face_w * 0.25) + i * 6)
            my = cheek_y + 8
            pts = _bezier_pts(sx, sy, mx, my, ex, ey, 20)
            subtract_groove(hmap, pts, gw * 0.8, gd * 0.35, gb)

    # ── Nose ridge ──
    nose_sy = head_top + int(HLM['nose_ridge_start_y'] * head_h)
    nose_ey = nose_sy + int(HLM['nose_ridge_len_ratio'] * head_h)
    subtract_groove(hmap, [[cx, nose_sy], [cx, nose_ey]], gw * 0.7, gd * 0.3, gb)

    # ── Jaw lines ──
    jaw_y = int(BODY['jaw_angle_y'] * H)
    chin_y = int(BODY['head_bot_y'] * H)
    for side in [-1, 1]:
        pts = _bezier_pts(
            cx + side * int(jaw_w * 0.40), chin_y - 5,
            cx + side * int(jaw_w * 0.45), jaw_y + 3,
            cx + side * int(head_w * 0.35), cheek_y + 12, 20)
        subtract_groove(hmap, pts, gw * 0.8, gd * 0.35, gb)

    # ── CHEST V-panels ──
    v_origin_y = int(PL['chest_v_origin_y'] * H)
    v_ang = PL['chest_v_angle_deg'] * np.pi / 180
    for i in range(PL['chest_panel_pairs']):
        offset = int(i * PL['chest_cross_pairs'] * 8)
        length = int((H * 0.98 - v_origin_y) * (0.55 + i * 0.12))
        for side in [-1, 1]:
            ex = cx + side * (offset + 4 + int(np.sin(v_ang) * length))
            ey = v_origin_y + int(np.cos(v_ang) * length)
            subtract_groove(hmap,
                [[cx + side * (offset + 4), v_origin_y], [ex, min(ey, H-1)]],
                gw, gd * 0.7, gb)

    # ── Collar lines ──
    neckbot_y = int(BODY['neck_bot_y'] * H)
    for side in [-1, 1]:
        pts = _bezier_pts(
            cx + side * 12, neckbot_y + 3,
            cx + side * int(torso_w * 0.20), neckbot_y - 12,
            (sh_r if side > 0 else sh_l) + side * (-45), int(BODY['shoulder_y'] * H) + 8,
            25)
        subtract_groove(hmap, pts, gw, gd * 0.5, gb)

    # ── Shoulder deltoid arcs ──
    for side in [-1, 1]:
        scx = sh_r if side > 0 else sh_l
        scx += side * int(BODY['deltoid_rx'] * W * 0.3)
        sy = int(BODY['shoulder_y'] * H)
        dy = int(BODY['deltoid_y'] * H)
        for j in range(PL['shoulder_curve_count']):
            inset = int(j * PL['shoulder_curve_spacing'] * W)
            pts = _bezier_pts(
                cx + side * int(torso_w * 0.18), sy - 6 + j * 5,
                scx - side * inset, sy - 8 + j * 3,
                scx - side * (inset + 2), dy + 8 + j * 4, 25)
            subtract_groove(hmap, pts, gw * 0.8, gd * 0.4, gb)

    # ── Torso diagonal lines ──
    torso_ang = PL['torso_angle_deg'] * np.pi / 180
    for i in range(PL['torso_pairs']):
        start_y = v_origin_y + 40 + i * 50
        half_w = int(torso_w * 0.28)
        for side in [-1, 1]:
            ex = cx + side * (half_w + 25)
            ey = start_y + int(np.tan(torso_ang) * half_w)
            subtract_groove(hmap, [[cx + side * 15, start_y], [ex, ey]],
                            gw * 0.8, gd * 0.4, gb)

    # ── Pectoral arcs ──
    for side in [-1, 1]:
        pec_cx = cx + side * int(BODY['pec_offset_x'] * W)
        pts = _bezier_pts(
            cx + side * 8, v_origin_y + 3,
            pec_cx, v_origin_y - 18,
            cx + side * int(torso_w * 0.22), v_origin_y + 35, 25)
        subtract_groove(hmap, pts, gw, gd * 0.5, gb)

    # ── Arm chevrons ──
    for arm_cx_r in [BODY['arm_l_cx'], BODY['arm_r_cx']]:
        arm_cx_px = int(arm_cx_r * W)
        side = 1 if arm_cx_r > 0.5 else -1
        arm_top = int(BODY['deltoid_y'] * H) + 45
        chev_ang = PL['arm_chevron_angle_deg'] * np.pi / 180
        half_w = int(BODY['arm_rx'] * W * 0.75)

        for i in range(PL['arm_chevron_count']):
            y = arm_top + int(i * PL['arm_chevron_spacing'] * H)
            if y >= H:
                break
            # V-shape
            subtract_groove(hmap,
                [[arm_cx_px, int(y - np.tan(chev_ang) * half_w)],
                 [arm_cx_px + side * half_w, y]], gw * 0.7, gd * 0.3, gb)
            subtract_groove(hmap,
                [[arm_cx_px, int(y + np.tan(chev_ang) * half_w)],
                 [arm_cx_px + side * half_w, y]], gw * 0.7, gd * 0.3, gb)

    # ── Central sternum line ──
    subtract_groove(hmap, [[cx, v_origin_y - 8], [cx, int(H * 0.95)]],
                    gw * 0.6, gd * 0.5, gb)

    return hmap


def _bezier_pts(x0, y0, x1, y1, x2, y2, n=20):
    """Quadratic Bézier eğrisi noktaları"""
    pts = []
    for i in range(n + 1):
        t = i / n
        x = (1-t)**2 * x0 + 2*(1-t)*t * x1 + t**2 * x2
        y = (1-t)**2 * y0 + 2*(1-t)*t * y1 + t**2 * y2
        pts.append([int(x), int(y)])
    return pts


def draw_helmet_details(img, hmap):
    """Kask detaylarını çiz (kulaklar, alın çizgileri)"""
    HLM = HELMET
    B = BODY
    head_top = int(B['head_top_y'] * H)
    head_bot = int(B['head_bot_y'] * H)
    head_h = head_bot - head_top
    head_w = int(B['head_rx'] * W * 2)
    cx = int(B['head_cx'] * W)

    # ── Cat Ears ──
    ear_h = int(head_h * HLM['ear_height_ratio'])
    ear_bw = int(head_w * HLM['ear_base_width_ratio'])
    ear_tilt = HLM['ear_tilt_deg'] * np.pi / 180
    ear_x_off = int(head_w / 2 * HLM['ear_x_offset_ratio'])

    for side in [-1, 1]:
        base_cx = cx + side * ear_x_off
        base_y = head_top + 4
        tip_x = base_cx + side * int(np.sin(ear_tilt) * ear_h)
        tip_y = base_y - int(np.cos(ear_tilt) * ear_h)

        # 5-point ear polygon
        pts = np.array([
            [base_cx - int(ear_bw * 0.45), base_y],
            [int(base_cx - ear_bw * 0.10 + side * ear_h * HLM['ear_inner_curve'] * 0.25),
             int(base_y - ear_h * 0.55)],
            [tip_x, tip_y],
            [int(base_cx + ear_bw * 0.25 + side * ear_h * 0.25),
             int(base_y - ear_h * 0.50)],
            [base_cx + int(ear_bw * 0.45), base_y],
        ], dtype=np.int32)

        # Sample surrounding color for ear fill
        sample_y = min(max(base_y, 0), H-1)
        sample_x = min(max(base_cx, 0), W-1)
        ear_color = img[sample_y, sample_x].tolist()
        # Darken slightly
        ear_color = [max(0, c - 8) for c in ear_color]

        cv2.fillPoly(img, [pts], ear_color)
        cv2.polylines(img, [pts], True, COLORS['panel_groove'].tolist(), 1,
                      lineType=cv2.LINE_AA)

        # Inner ear line
        inner_pts = np.array([
            [base_cx, base_y],
            [int(tip_x * 0.7 + base_cx * 0.3), int(tip_y * 0.7 + base_y * 0.3)]
        ], dtype=np.int32)
        cv2.polylines(img, [inner_pts], False, COLORS['panel_groove'].tolist(), 1,
                      lineType=cv2.LINE_AA)

    return img


def draw_eyes(img):
    """Dar, açılı göz yarıkları çiz (emissive)"""
    HLM = HELMET
    B = BODY
    cx = int(B['head_cx'] * W)
    head_top = int(B['head_top_y'] * H)
    head_bot = int(B['head_bot_y'] * H)
    head_h = head_bot - head_top
    head_w = int(B['head_rx'] * W * 2)
    face_w = int(head_w * 0.85)

    eye_y = head_top + int(HLM['eye_y_ratio'] * head_h)
    spacing = int(face_w * HLM['eye_spacing_ratio'])
    slit_w = int(face_w * HLM['eye_slit_width_ratio'])
    slit_h = max(2, int(head_h * HLM['eye_slit_height_ratio']))
    tilt_rad = HLM['eye_tilt_deg'] * np.pi / 180

    img_float = img.astype(np.float32)

    for side in [-1, 1]:
        eye_cx = cx + side * spacing

        # Create eye slit as rotated ellipse on temporary canvas
        eye_layer = np.zeros((H, W), dtype=np.float32)

        # Dark socket (larger)
        socket_w = int(slit_w * 1.8)
        socket_h = int(slit_h * 4.5)
        angle_deg = side * HLM['eye_tilt_deg']
        cv2.ellipse(img, (eye_cx, eye_y), (socket_w // 2, socket_h // 2),
                     angle_deg, 0, 360, COLORS['eye_socket'].tolist(), -1, cv2.LINE_AA)

        # Glow layer
        glow_w = slit_w + 6
        glow_h = slit_h + 4
        cv2.ellipse(eye_layer, (eye_cx, eye_y), (glow_w // 2, glow_h // 2),
                     angle_deg, 0, 360, 1.0, -1, cv2.LINE_AA)
        eye_glow = gaussian_filter(eye_layer, sigma=HLM['eye_glow_blur_px'])
        eye_glow = eye_glow * HLM['eye_glow_intensity']

        # Apply glow
        glow_color = COLORS['eye_glow'].astype(np.float32)
        for c in range(3):
            img_float[:, :, c] += eye_glow * glow_color[c]

        # Core slit (bright, narrow)
        cv2.ellipse(img, (eye_cx, eye_y), (slit_w // 2, slit_h // 2),
                     angle_deg, 0, 360, COLORS['eye_core'].tolist(), -1, cv2.LINE_AA)

    img = np.clip(img_float, 0, 255).astype(np.uint8)
    return img


def draw_necklace(img):
    """Chrome V-formasyonlu kolye dişleri"""
    N = NECKLACE
    B = BODY
    cx = int(B['head_cx'] * W)
    sh_span = int(B['shoulder_span'] * W)
    neck_y = int(N['y_position_ratio'] * H)
    total_span = int(sh_span * N['span_ratio'])
    half_span = total_span // 2
    half_count = N['tooth_count'] // 2
    center_h = N['center_height_px']

    # Band curve
    band_depth = int(total_span * N['band_curve'])
    band_pts = _bezier_pts(cx - half_span, neck_y, cx, neck_y + band_depth,
                            cx + half_span, neck_y, 40)
    band_pts = np.array(band_pts, dtype=np.int32)

    # Draw band
    cv2.polylines(img, [band_pts], False, COLORS['chrome_dark'].tolist(),
                  max(1, int(N['band_width_px'])), lineType=cv2.LINE_AA)
    cv2.polylines(img, [band_pts], False, COLORS['chrome_mid'].tolist(),
                  max(1, int(N['band_width_px'] * 0.4)), lineType=cv2.LINE_AA)

    # Fangs
    for i in range(N['tooth_count']):
        idx = i - half_count
        abs_idx = abs(idx)
        t = abs_idx / max(half_count, 1)
        t_curved = t ** (1 / N['spacing_power'])
        sign = 1 if idx >= 0 else -1

        x_off = sign * t_curved * half_span
        y_off = band_depth * (1 - t_curved * 0.5)
        fang_x = int(cx + x_off)
        fang_base_y = int(neck_y + y_off)

        height_mul = 1 - (t ** N['height_falloff']) * 0.48
        fang_h = int(center_h * height_mul)
        fang_w = int(fang_h * N['width_height_ratio'])
        half_w = fang_w // 2
        mid_y = fang_base_y + int(fang_h * 0.35)
        mid_hw = int(half_w * 0.68)
        tip_y = fang_base_y + fang_h

        # 5-point fang shape
        fang_pts = np.array([
            [fang_x - half_w, fang_base_y],
            [fang_x + half_w, fang_base_y],
            [fang_x + mid_hw, mid_y],
            [fang_x, tip_y],
            [fang_x - mid_hw, mid_y],
        ], dtype=np.int32)

        # Chrome gradient fill via multiple strips
        for strip in range(fang_h):
            frac = strip / max(fang_h, 1)
            if frac < 0.35:
                color = lerpColor(COLORS['chrome_shadow'], COLORS['chrome_mid'], frac / 0.35)
            elif frac < 0.65:
                color = lerpColor(COLORS['chrome_mid'], COLORS['chrome_bright'], (frac - 0.35) / 0.30)
            else:
                color = lerpColor(COLORS['chrome_bright'], COLORS['chrome_mid'], (frac - 0.65) / 0.35)

            y = fang_base_y + strip
            if y >= H or y < 0:
                continue

            # Compute x range at this y
            if y <= mid_y:
                prog = (y - fang_base_y) / max(mid_y - fang_base_y, 1)
                xl = int(fang_x - half_w + (half_w - mid_hw) * prog)
                xr = int(fang_x + half_w - (half_w - mid_hw) * prog)
            else:
                prog = (y - mid_y) / max(tip_y - mid_y, 1)
                xl = int(fang_x - mid_hw * (1 - prog))
                xr = int(fang_x + mid_hw * (1 - prog))

            xl = max(0, xl)
            xr = min(W - 1, xr)
            if xl < xr:
                img[y, xl:xr] = color.astype(np.uint8)

        # Fang outline
        cv2.polylines(img, [fang_pts], True, COLORS['chrome_dark'].tolist(),
                      1, lineType=cv2.LINE_AA)

        # Center highlight line
        cv2.line(img, (fang_x, fang_base_y + 2), (fang_x, tip_y - 2),
                 COLORS['chrome_bright'].tolist(), 1, lineType=cv2.LINE_AA)

    return img


def lerpColor(c1, c2, t):
    """İki renk arası lineer interpolasyon"""
    t = np.clip(t, 0, 1)
    return (c1.astype(np.float32) * (1 - t) + c2.astype(np.float32) * t)


def add_edge_glow(img, body_mask):
    """Kenar parıltısı (subtle purple energy)"""
    EP = POST
    # Edge detection on mask
    edges = cv2.Canny((body_mask * 255).astype(np.uint8), 50, 150)
    edges = edges.astype(np.float32) / 255.0
    glow = gaussian_filter(edges, sigma=EP['edge_glow_width_px'])
    glow = glow * EP['edge_glow_intensity']

    img_f = img.astype(np.float32)
    ec = COLORS['energy_purple'].astype(np.float32)
    for c in range(3):
        img_f[:, :, c] += glow * ec[c]

    return np.clip(img_f, 0, 255).astype(np.uint8)


def create_background():
    """Koyu arka plan (radial gradient + subtle purple halo)"""
    bg = np.zeros((H, W, 3), dtype=np.uint8)

    # Radial gradient
    dist = np.sqrt(((XX - W/2) / (W * 0.6))**2 + ((YY - H * 0.35) / (H * 0.5))**2)
    dist = np.clip(dist, 0, 1)

    bg_center = COLORS['bg_dark'].astype(np.float32) * 2.5
    bg_edge = COLORS['bg_dark'].astype(np.float32) * 0.4

    for c in range(3):
        bg[:, :, c] = (bg_center[c] * (1 - dist) + bg_edge[c] * dist).astype(np.uint8)

    # Subtle purple halo
    halo_dist = np.sqrt(((XX - W/2) / (W * 0.25))**2 + ((YY - H * 0.30) / (H * 0.25))**2)
    halo = np.exp(-halo_dist * 1.5) * 0.08
    ec = COLORS['energy_purple'].astype(np.float32)
    bg_f = bg.astype(np.float32)
    for c in range(3):
        bg_f[:, :, c] += halo * ec[c]

    return np.clip(bg_f, 0, 255).astype(np.uint8)


def post_process(img):
    """Son işlemler: vignette, renk düzeltme, gamma"""
    PP = POST
    img_f = img.astype(np.float32) / 255.0

    # Gamma
    img_f = np.power(img_f, PP['gamma'])

    # Slight purple tint
    img_f[:, :, 0] *= 1.0 + PP['color_grade_purple']  # B
    img_f[:, :, 2] *= 1.0 + PP['color_grade_purple'] * 0.5  # R

    # Vignette
    vx = (XX - W/2) / (W/2)
    vy = (YY - H * 0.4) / (H * 0.5)
    vdist = np.sqrt(vx*vx + vy*vy)
    vignette = 1.0 - np.clip(vdist - 0.5, 0, 1) * PP['vignette_strength']
    img_f *= vignette[:, :, np.newaxis]

    # Sharpen slightly
    blurred = gaussian_filter(img_f, sigma=1.0)
    img_f = img_f + (img_f - blurred) * 0.3

    return np.clip(img_f * 255, 0, 255).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════
# TensorFlow ENHANCEMENTs (varsa)
# ═══════════════════════════════════════════════════════════════════

def tf_enhance(img):
    """TensorFlow ile görüntü iyileştirme"""
    if not HAS_TF:
        print("[INFO] TF yok, enhancement atlanıyor")
        return img

    print("[TF] TensorFlow ile ek işlem yapılıyor...")
    import tensorflow as tf

    img_tensor = tf.constant(img[np.newaxis, ...].astype(np.float32) / 255.0)

    # Adaptive contrast (CLAHE-like via TF)
    gray = tf.image.rgb_to_grayscale(img_tensor)
    mean_brightness = tf.reduce_mean(gray)

    # Local contrast enhancement
    blurred = tf.nn.avg_pool2d(img_tensor, ksize=15, strides=1, padding='SAME')
    detail = img_tensor - blurred
    enhanced = blurred + detail * 1.3

    enhanced = tf.clip_by_value(enhanced, 0, 1)
    result = (enhanced[0].numpy() * 255).astype(np.uint8)

    print("[TF] Enhancement tamamlandı")
    return result


# ═══════════════════════════════════════════════════════════════════
# HTML OLUŞTURUCU
# ═══════════════════════════════════════════════════════════════════

def generate_html(img_path, params):
    """Render sonucunu gösteren HTML sayfası oluştur"""
    # Read image and encode as base64
    with open(img_path, 'rb') as f:
        img_b64 = base64.b64encode(f.read()).decode('utf-8')

    # Format parameters for display
    param_sections = format_params_html(params)

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Black Panther — Gerçekçi 3D Render</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            background: #08050e;
            color: #c0b8d0;
            font-family: 'Segoe UI', system-ui, sans-serif;
            min-height: 100vh;
        }}
        header {{
            text-align: center;
            padding: 20px 20px 12px;
            background: linear-gradient(180deg, #12091e 0%, #08050e 100%);
            border-bottom: 1px solid #201838;
        }}
        header h1 {{
            font-size: 1.7rem;
            font-weight: 300;
            letter-spacing: 8px;
            text-transform: uppercase;
            color: #e0d8f0;
            text-shadow: 0 0 25px rgba(130,40,170,0.35);
        }}
        header p {{
            font-size: 0.72rem;
            color: #706090;
            margin-top: 5px;
            letter-spacing: 3px;
        }}
        .critique {{
            max-width: 900px;
            margin: 16px auto;
            padding: 14px 20px;
            background: #0e0818;
            border: 1px solid #2a1040;
            border-radius: 6px;
        }}
        .critique h3 {{
            color: #d04040;
            font-size: 0.8rem;
            letter-spacing: 2px;
            margin-bottom: 8px;
        }}
        .critique ul {{
            list-style: none;
            padding: 0;
        }}
        .critique li {{
            font-size: 0.72rem;
            color: #a08898;
            padding: 2px 0;
            line-height: 1.5;
        }}
        .critique li::before {{
            content: '✗ ';
            color: #d04040;
        }}
        #app {{
            display: flex;
            max-width: 1500px;
            margin: 0 auto;
            gap: 0;
        }}
        #render-section {{
            flex: 0 0 auto;
            padding: 20px;
            display: flex;
            justify-content: center;
            background: radial-gradient(ellipse at 50% 30%, #14092a 0%, #08050e 70%);
        }}
        #render-section img {{
            max-height: 85vh;
            width: auto;
            border: 1px solid #180e28;
            border-radius: 4px;
            box-shadow: 0 0 80px rgba(90,25,140,0.12);
        }}
        #params-section {{
            flex: 1;
            overflow-y: auto;
            padding: 16px 20px;
            background: #0a0614;
            border-left: 1px solid #180e28;
            max-height: 100vh;
            position: sticky;
            top: 0;
        }}
        .param-cat {{
            margin-bottom: 14px;
        }}
        .param-cat h3 {{
            font-size: 0.68rem;
            font-weight: 600;
            letter-spacing: 3px;
            text-transform: uppercase;
            color: #9050c0;
            padding: 5px 0;
            border-bottom: 1px solid #180e28;
            margin-bottom: 4px;
        }}
        .pr {{
            display: flex;
            justify-content: space-between;
            padding: 1.5px 4px;
            font-size: 0.70rem;
            border-radius: 2px;
        }}
        .pr:hover {{ background: rgba(130,40,170,0.06); }}
        .pn {{ color: #8878a0; font-family: Consolas, monospace; }}
        .pv {{ color: #d0c8e0; font-family: Consolas, monospace; font-weight: 600; }}
        .sw {{
            display: inline-block;
            width: 11px; height: 11px;
            border-radius: 2px;
            border: 1px solid #281e40;
            margin-right: 5px;
            vertical-align: middle;
        }}
        .unit {{ color: #585070; font-size: 0.62rem; margin-left: 2px; }}
        #info-bar {{
            text-align: center;
            padding: 8px;
            font-size: 0.62rem;
            color: #504070;
            background: #06030a;
            border-top: 1px solid #180e28;
            letter-spacing: 1.5px;
        }}
        @media (max-width: 1100px) {{
            #app {{ flex-direction: column; }}
            #params-section {{ max-height: none; position: static; }}
        }}
    </style>
</head>
<body>
    <header>
        <h1>Black Panther</h1>
        <p>NumPy + OpenCV + SciPy — Height-Map 3D Phong Shading Render</p>
    </header>

    <div class="critique">
        <h3>ESKİ CANVAS TASARIMININ ELEŞTİRİSİ</h3>
        <ul>
            <li>Düz siluet — sıfır 3D derinlik, karton kesme gibi</li>
            <li>Panel çizgileri yüzeye çizilmiş, oluk olarak kazınmamış</li>
            <li>Göz yarıkları oval ve büyük — referansta dar (10:1 oran)</li>
            <li>Kask geometrisi yok — düz yumurta şekli</li>
            <li>Kolye görünmüyor veya çok küçük</li>
            <li>Mor parıltı aşırı dominant — gerçekte çok subtle</li>
            <li>Yüzey dokusu tamamen yok — saf düz renk</li>
            <li>Vücut oranları anatomik değil — omuzlar dar, gövde silindirik</li>
            <li>Işıklandırma düz — multi-light Phong shading yok</li>
            <li>Malzeme modeli yok — fresnel, roughness, specular power yok</li>
        </ul>
    </div>

    <div id="app">
        <div id="render-section">
            <img src="data:image/png;base64,{img_b64}" alt="Black Panther Render">
        </div>
        <div id="params-section">
            {param_sections}
        </div>
    </div>

    <div id="info-bar">
        Height-Map 3D Rendering — {len(flatten_params(params))} Sayısal Parametre — NumPy + OpenCV + SciPy
    </div>
</body>
</html>"""

    html_path = os.path.join(os.path.dirname(img_path), 'black_panther_realistic.html')
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)

    return html_path


def flatten_params(params, prefix=''):
    """Nested dict'i düz listeye çevir"""
    items = []
    for k, v in params.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            items.extend(flatten_params(v, key).items())
        elif isinstance(v, list):
            items.append((key, str(v)))
        else:
            items.append((key, v))
    return dict(items)


PARAM_LABELS = {
    'canvas': 'CANVAS',
    'colors': 'RENK PALETİ',
    'body': 'VÜCUT ORANLARI',
    'helmet': 'KASK GEOMETRİSİ',
    'necklace': 'KOLYE',
    'panels': 'PANEL ÇİZGİLERİ',
    'material': 'YÜZEY MALZEMESİ',
    'lights': 'AYDINLATMA',
    'post_processing': 'POST-PROCESSING',
}

PARAM_LABELS_TR = {
    'width': ('Canvas genişlik', 'px'),
    'height': ('Canvas yükseklik', 'px'),
    'suit_base': ('Ana baz renk', 'color'),
    'suit_mid': ('Orta ton', 'color'),
    'suit_light': ('Yükseltilmiş yüzey', 'color'),
    'suit_highlight': ('Speküler vurgu', 'color'),
    'panel_groove': ('Oluk gölgesi', 'color'),
    'chrome_bright': ('Parlak krom', 'color'),
    'chrome_mid': ('Orta krom', 'color'),
    'chrome_dark': ('Koyu krom', 'color'),
    'eye_core': ('Göz merkezi', 'color'),
    'eye_glow': ('Göz parıltısı', 'color'),
    'energy_purple': ('Vibranium moru', 'color'),
    'head_cx': ('Baş merkez X', 'ratio'),
    'head_top_y': ('Baş tepe Y', 'ratio'),
    'head_bot_y': ('Çene Y', 'ratio'),
    'head_rx': ('Baş yarı-genişlik', 'ratio'),
    'head_ry': ('Baş yarı-yükseklik', 'ratio'),
    'head_depth': ('Baş maks derinlik', 'float'),
    'shoulder_span': ('Omuz açıklığı', 'ratio'),
    'shoulder_depth': ('Omuz derinliği', 'float'),
    'chest_y': ('Göğüs Y konumu', 'ratio'),
    'chest_rx': ('Göğüs yarı-genişlik', 'ratio'),
    'chest_depth': ('Göğüs derinliği', 'float'),
    'pec_offset_x': ('Pektoral X kayması', 'ratio'),
    'pec_depth': ('Pektoral kabarıklık', 'float'),
    'neck_rx': ('Boyun yarığenişlik', 'ratio'),
    'arm_rx': ('Kol yarığenişlik', 'ratio'),
    'arm_depth': ('Kol derinliği', 'float'),
    'bicep_depth_add': ('Bicep ek derinlik', 'float'),
    'ear_height_ratio': ('Kulak yüksekliği', 'ratio'),
    'ear_tilt_deg': ('Kulak eğimi', 'deg'),
    'eye_slit_width_ratio': ('Göz yarık genişliği', 'ratio'),
    'eye_slit_height_ratio': ('Göz yarık yüksekliği', 'ratio'),
    'eye_tilt_deg': ('Göz eğimi', 'deg'),
    'eye_glow_blur_px': ('Göz parıltı blur', 'px'),
    'forehead_v_angle_deg': ('Alın V açısı', 'deg'),
    'nose_ridge_len_ratio': ('Burun çıkıntı uzunluğu', 'ratio'),
    'brow_ridge_y_ratio': ('Kaş çıkıntı konumu', 'ratio'),
    'tooth_count': ('Diş sayısı', 'int'),
    'center_height_px': ('Merkez diş yüksekliği', 'px'),
    'v_angle_deg': ('V-formasyon açısı', 'deg'),
    'groove_width_px': ('Oluk genişliği', 'px'),
    'groove_depth': ('Oluk derinliği', 'float'),
    'chest_v_angle_deg': ('Göğüs V açısı', 'deg'),
    'arm_chevron_angle_deg': ('Kol şerit açısı', 'deg'),
    'arm_chevron_count': ('Kol şerit sayısı', 'int'),
    'hex_size_px': ('Altıgen boyutu', 'px'),
    'hex_bump_depth': ('Altıgen çıkıntı derinliği', 'float'),
    'ambient': ('Ambient aydınlatma', 'float'),
    'diffuse': ('Diffuse yoğunluk', 'float'),
    'specular': ('Specular yoğunluk', 'float'),
    'specular_power': ('Specular üssü', 'int'),
    'roughness': ('Yüzey pürüzlülüğü', 'float'),
    'fresnel_power': ('Fresnel üssü', 'float'),
    'fresnel_intensity': ('Fresnel yoğunluğu', 'float'),
    'edge_glow_width_px': ('Kenar parıltı genişliği', 'px'),
    'edge_glow_intensity': ('Kenar parıltı yoğunluğu', 'float'),
    'vignette_strength': ('Vinyet gücü', 'float'),
    'gamma': ('Gamma değeri', 'float'),
}


def format_params_html(params):
    """Parametreleri HTML paneline dönüştür"""
    html = ''
    total = 0
    for section, values in params.items():
        label = PARAM_LABELS.get(section, section.upper())
        html += f'<div class="param-cat"><h3>{label}</h3>'

        if isinstance(values, list):
            # Lights array
            for i, light in enumerate(values):
                for k, v in light.items():
                    html += _param_row(f'{k}[{i}]', v)
                    total += 1
        elif isinstance(values, dict):
            for k, v in values.items():
                html += _param_row(k, v)
                total += 1
        html += '</div>'

    html += f'<div class="param-cat"><h3>ÖZET</h3>'
    html += f'<div class="pr"><span class="pn">Toplam parametre</span><span class="pv">{total}</span></div>'
    html += f'<div class="pr"><span class="pn">Render motoru</span><span class="pv">NumPy + OpenCV</span></div>'
    html += f'<div class="pr"><span class="pn">Shading modeli</span><span class="pv">3-ışık Phong</span></div>'
    html += f'<div class="pr"><span class="pn">Derinlik yöntemi</span><span class="pv">Height map + Sobel normals</span></div>'
    html += '</div>'
    return html


def _param_row(key, value):
    label_info = PARAM_LABELS_TR.get(key, (key, 'auto'))
    label, unit = label_info

    if isinstance(value, list) and len(value) == 3 and all(isinstance(v, (int, float)) for v in value):
        # Color
        r, g, b = int(value[2]), int(value[1]), int(value[0])  # BGR to RGB for display
        css = f'rgb({r},{g},{b})'
        return f'<div class="pr"><span class="pn">{label}</span><span class="pv"><span class="sw" style="background:{css}"></span>[{r},{g},{b}]</span></div>'
    elif isinstance(value, float):
        if unit == 'ratio':
            return f'<div class="pr"><span class="pn">{label}</span><span class="pv">{value:.3f}</span></div>'
        else:
            return f'<div class="pr"><span class="pn">{label}</span><span class="pv">{value:.2f}</span></div>'
    elif isinstance(value, int):
        u = f'<span class="unit">{unit}</span>' if unit not in ('auto', 'int', 'float', 'ratio') else ''
        return f'<div class="pr"><span class="pn">{label}</span><span class="pv">{value}{u}</span></div>'
    elif unit == 'deg':
        return f'<div class="pr"><span class="pn">{label}</span><span class="pv">{value}<span class="unit">°</span></span></div>'
    elif unit == 'px':
        return f'<div class="pr"><span class="pn">{label}</span><span class="pv">{value}<span class="unit">px</span></span></div>'
    else:
        return f'<div class="pr"><span class="pn">{label}</span><span class="pv">{value}</span></div>'


# ═══════════════════════════════════════════════════════════════════
# ANA GİRİŞ NOKTASI
# ═══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("=" * 60)
    print("BLACK PANTHER — GERÇEKÇİ 3D RENDER")
    print("=" * 60)
    print(f"Canvas: {W}x{H}")
    print(f"NumPy: {np.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"TensorFlow: {'Yes' if HAS_TF else 'No'}")
    print()

    # Render
    img = render()

    # TF enhancement (if available)
    # Note: TF operations work on RGB, convert
    if HAS_TF:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_rgb = tf_enhance(img_rgb)
        img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # Save PNG
    out_dir = os.path.dirname(os.path.abspath(__file__))
    png_path = os.path.join(out_dir, 'black_panther_render.png')
    cv2.imwrite(png_path, img)
    print(f"\n[SAVE] PNG: {png_path}")
    print(f"       Boyut: {os.path.getsize(png_path) / 1024:.0f} KB")

    # Generate HTML
    html_path = generate_html(png_path, P)
    print(f"[SAVE] HTML: {html_path}")

    print("\n[DONE] Tarayıcıda açmak için:")
    print(f"       http://127.0.0.1:8765/black_panther_realistic.html")
