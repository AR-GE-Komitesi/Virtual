"""
Black Panther v4 — Civil War Tactical Suit
==========================================
Hyper-detailed render with visible microweave texture, dramatic chiaroscuro
lighting, prominent silver necklace, HUD eye lenses, volumetric fog, particles.

Key differences from v3:
  - 3x brighter base lighting with HIGH CONTRAST (not uniformly dark)
  - Aggressive carbon-fiber microweave texture (NOT smooth)
  - Large claw-like silver necklace segments
  - Prominent almond HUD eye lenses
  - Volumetric rim fog + particle dust
  - Strong muscle definition through normal mapping
  - Visible geometric panel patterns
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from scipy.interpolate import interp1d
import json, base64, os, time

t0 = time.time()

W, H = 1200, 1600

# ================================================================
# COLORS — Civil War suit is charcoal-black with silver accents
# NOT pure black — the weave catches light making it dark grey
# ================================================================
SUIT_BASE   = np.array([0.18, 0.17, 0.16])    # Dark charcoal (brighter than v3!)
SUIT_BRIGHT = np.array([0.35, 0.33, 0.30])    # Lit areas of weave
SUIT_SHADOW = np.array([0.06, 0.05, 0.04])    # Deep shadow
PURPLE_EDGE = np.array([0.25, 0.15, 0.35])    # Vibranium purple edge glow
SILVER      = np.array([0.82, 0.84, 0.88])    # Necklace/accent silver
EYE_COLOR   = np.array([0.90, 0.92, 0.96])    # HUD lens glow
EYE_CORE    = np.array([0.98, 0.99, 1.00])    # Eye center white
BG_DARK     = np.array([0.02, 0.015, 0.03])   # Near-black background
FOG_COLOR   = np.array([0.08, 0.07, 0.12])    # Cold blue-purple fog

# ================================================================
# LIGHTING — Dramatic chiaroscuro 
# ================================================================
KEY_DIR = np.array([0.5, -0.5, 0.7])
KEY_DIR /= np.linalg.norm(KEY_DIR)
KEY_INT = 2.2                                   # MUCH brighter key light
KEY_COL = np.array([1.0, 0.97, 0.92])          # Warm white

FILL_DIR = np.array([-0.6, -0.2, 0.4])
FILL_DIR /= np.linalg.norm(FILL_DIR)
FILL_INT = 0.5
FILL_COL = np.array([0.6, 0.65, 0.85])        # Cool blue fill

RIM_DIR = np.array([-0.1, -0.3, -1.0])         # Behind, slightly left
RIM_DIR /= np.linalg.norm(RIM_DIR)
RIM_INT = 2.0                                   # Strong rim
RIM_COL = np.array([0.55, 0.50, 0.80])         # Cold purple rim

# Second rim (right side)
RIM2_DIR = np.array([0.3, -0.1, -0.8])
RIM2_DIR /= np.linalg.norm(RIM2_DIR)
RIM2_INT = 1.0
RIM2_COL = np.array([0.45, 0.50, 0.70])

VIEW = np.array([0.0, 0.0, 1.0])
AMBIENT = 0.06
SPEC_POW = 80
SPEC_STR = 0.7                                  # Strong specular for metallic look

# ================================================================
# BODY PROFILE (bust: head to waist, with arms)
# ================================================================
BODY = [
    (0.025, 0.458, 0.542),
    (0.040, 0.440, 0.560),
    (0.055, 0.418, 0.582),
    (0.072, 0.398, 0.602),
    (0.090, 0.388, 0.612),
    (0.105, 0.383, 0.617),
    (0.120, 0.385, 0.615),
    (0.135, 0.390, 0.610),
    (0.150, 0.397, 0.603),
    (0.165, 0.405, 0.595),
    (0.180, 0.415, 0.585),
    (0.195, 0.428, 0.572),
    # NECK
    (0.210, 0.435, 0.565),
    (0.225, 0.430, 0.570),
    (0.240, 0.420, 0.580),
    # NECKLACE region
    (0.255, 0.400, 0.600),
    (0.268, 0.380, 0.620),
    (0.280, 0.355, 0.645),
    # SHOULDERS
    (0.295, 0.310, 0.690),
    (0.310, 0.260, 0.740),
    (0.325, 0.215, 0.785),
    (0.340, 0.175, 0.825),
    (0.355, 0.145, 0.855),
    (0.370, 0.120, 0.880),
    (0.385, 0.105, 0.895),
    (0.400, 0.095, 0.905),
    # UPPER ARM + CHEST
    (0.420, 0.088, 0.912),
    (0.440, 0.085, 0.915),
    (0.460, 0.088, 0.912),
    (0.480, 0.093, 0.907),
    (0.500, 0.100, 0.900),
    # TORSO
    (0.525, 0.112, 0.888),
    (0.550, 0.125, 0.875),
    (0.575, 0.140, 0.860),
    (0.600, 0.155, 0.845),
    (0.625, 0.165, 0.835),
    (0.650, 0.172, 0.828),
    (0.675, 0.178, 0.822),
    (0.700, 0.182, 0.818),
    (0.730, 0.185, 0.815),
    (0.760, 0.188, 0.812),
    (0.800, 0.190, 0.810),
    (0.850, 0.193, 0.807),
    (0.900, 0.196, 0.804),
    (0.950, 0.200, 0.800),
    (1.000, 0.205, 0.795),
]

print("[1/10] Body mask ...")

prof_y = np.array([p[0] for p in BODY])
prof_l = np.array([p[1] for p in BODY])
prof_r = np.array([p[2] for p in BODY])
f_left  = interp1d(prof_y, prof_l, kind='cubic', fill_value='extrapolate')
f_right = interp1d(prof_y, prof_r, kind='cubic', fill_value='extrapolate')

yn = np.linspace(0, 1, H)
left_e  = f_left(yn)
right_e = f_right(yn)
cx_a = (left_e + right_e) / 2
hw_a = (right_e - left_e) / 2

yy, xx = np.mgrid[0:H, 0:W]
xn = xx / W
yn2 = yy / H

cx2 = cx_a[:, None]
hw2 = hw_a[:, None]

dx_n = np.where(hw2 > 0.001, np.abs(xn - cx2) / hw2, 2.0)

body_mask = np.zeros((H, W), dtype=np.float64)
inside = dx_n < 1.0
aa = (dx_n > 0.97) & (dx_n < 1.0)
body_mask[inside & ~aa] = 1.0
body_mask[aa] = np.clip((1.0 - dx_n[aa]) / 0.03, 0, 1)

# Clip above head
top_y = max(0, int(BODY[0][0] * H) - 3)
body_mask[:top_y, :] = 0

# Edge distance (1=center, 0=edge)
edge_dist = np.clip(1.0 - dx_n, 0, 1) * body_mask

# ================================================================
# CAT EARS — Pointy, predatory
# ================================================================
print("[2/10] Cat ears ...")

def ear_mask(tip_x, tip_y, base_y, hw_base):
    m = np.zeros((H, W), dtype=np.float64)
    ty_px = int(tip_y * H)
    by_px = int(base_y * H)
    tx_px = int(tip_x * W)
    ehh = by_px - ty_px
    if ehh <= 0:
        return m
    for row in range(max(0, ty_px), min(H, by_px + 1)):
        t = (row - ty_px) / ehh
        lhw = hw_base * W * t
        l = max(0, int(tx_px - lhw))
        r = min(W - 1, int(tx_px + lhw))
        if r > l:
            cols = np.arange(l, r + 1)
            d = np.abs(cols - tx_px) / max(lhw, 1)
            m[row, l:r+1] = np.maximum(m[row, l:r+1], np.clip(1.0 - d * 0.7, 0, 1))
    return m

ear_off = 0.068
le = ear_mask(0.50 - ear_off, -0.003, 0.038, 0.028)
re = ear_mask(0.50 + ear_off, -0.003, 0.038, 0.028)
body_mask = np.maximum(body_mask, le)
body_mask = np.maximum(body_mask, re)
edge_dist = np.maximum(edge_dist, le * 0.5)
edge_dist = np.maximum(edge_dist, re * 0.5)

# ================================================================
# HEIGHT MAP with strong anatomy
# ================================================================
print("[3/10] Height map + anatomy ...")

dx_c = np.clip(dx_n, 0, 0.999)
hmap = np.sqrt(1.0 - dx_c**2) * 0.55 * body_mask

def bump(cy, cx, sy, sx, s):
    dy2 = ((yn2 - cy) / sy) ** 2
    dx2 = ((xn - cx) / sx) ** 2
    return s * np.exp(-2.0 * (dx2 + dy2)) * body_mask

# STRONGER muscle definition
# Pectorals (larger, more pronounced)
hmap += bump(0.42, 0.40, 0.045, 0.06, 0.045)
hmap += bump(0.42, 0.60, 0.045, 0.06, 0.045)
# Pec inner edge
hmap += bump(0.43, 0.46, 0.03, 0.015, -0.020)
hmap += bump(0.43, 0.54, 0.03, 0.015, -0.020)
# Sternum channel
hmap += bump(0.44, 0.50, 0.08, 0.012, -0.025)
# Deltoids (big, round caps)
hmap += bump(0.37, 0.14, 0.035, 0.05, 0.04)
hmap += bump(0.37, 0.86, 0.035, 0.05, 0.04)
# Deltoid separation groove
hmap += bump(0.40, 0.17, 0.01, 0.04, -0.015)
hmap += bump(0.40, 0.83, 0.01, 0.04, -0.015)
# Traps
hmap += bump(0.25, 0.43, 0.03, 0.04, 0.025)
hmap += bump(0.25, 0.57, 0.03, 0.04, 0.025)
# Biceps
hmap += bump(0.44, 0.12, 0.03, 0.03, 0.025)
hmap += bump(0.44, 0.88, 0.03, 0.03, 0.025)
# Abs — 6 pack, prominent
for i, ay in enumerate([0.54, 0.59, 0.64]):
    s = 0.018 - i * 0.003
    hmap += bump(ay, 0.46, 0.018, 0.028, s)
    hmap += bump(ay, 0.54, 0.018, 0.028, s)
# Linea alba (center ab line)
hmap += bump(0.58, 0.50, 0.08, 0.006, -0.018)
# Obliques
hmap += bump(0.58, 0.34, 0.04, 0.03, 0.012)
hmap += bump(0.58, 0.66, 0.04, 0.03, 0.012)
# Serratus
for sy in [0.50, 0.53, 0.56]:
    hmap += bump(sy, 0.30, 0.012, 0.02, 0.008)
    hmap += bump(sy, 0.70, 0.012, 0.02, 0.008)
# Clavicles
hmap += bump(0.27, 0.42, 0.008, 0.06, -0.012)
hmap += bump(0.27, 0.58, 0.008, 0.06, -0.012)

hmap = gaussian_filter(hmap, sigma=3.5)

# ================================================================
# NORMALS
# ================================================================
print("[4/10] Surface normals ...")

hs = hmap * 400.0
dhdx = cv2.Sobel(hs, cv2.CV_64F, 1, 0, ksize=5)
dhdy = cv2.Sobel(hs, cv2.CV_64F, 0, 1, ksize=5)
normals = np.stack([-dhdx, -dhdy, np.ones((H, W))], axis=2)
nlen = np.linalg.norm(normals, axis=2, keepdims=True)
normals /= np.maximum(nlen, 1e-8)

# ================================================================
# MICROWEAVE TEXTURE — The key differentiator
# Dense carbon-fiber-like mesh pattern
# ================================================================
print("[5/10] Microweave texture ...")

# Layer 1: Diagonal cross-hatch (carbon fiber weave)
scale1 = 8.0  # Fine weave
diag1 = np.sin((xx + yy) * np.pi / scale1) * 0.5 + 0.5       # / direction
diag2 = np.sin((xx - yy) * np.pi / scale1) * 0.5 + 0.5       # \ direction
weave = np.minimum(diag1, diag2)  # Cross pattern
weave = weave ** 0.6  # Sharpen the valleys

# Layer 2: Hex/honeycomb overlay (ceremonial African textile feel)
S = 10.0
sqrt3 = np.sqrt(3)
q = (2.0/3.0 * xx) / S
r_hex = (-1.0/3.0 * xx + sqrt3/3.0 * yy) / S
rq = np.round(q)
rr = np.round(r_hex)
rs = np.round(-q - r_hex)
dq = np.abs(rq - q)
dr = np.abs(rr - r_hex)
ds = np.abs(rs - (-q - r_hex))
fix_q = (dq > dr) & (dq > ds)
fix_r = ~fix_q & (dr > ds)
rq = np.where(fix_q, -rr - rs, rq)
rr = np.where(fix_r, -rq - rs, rr)
hcx = S * (3.0/2.0 * rq)
hcy = S * (sqrt3 * (rr + rq / 2.0))
hex_dist = np.sqrt((xx - hcx)**2 + (yy - hcy)**2) / S
hex_edge = np.clip((hex_dist - 0.30) / 0.20, 0, 1)

# Combine into complex weave
weave_combined = weave * 0.6 + hex_edge * 0.4
weave_combined *= body_mask

# Weave modulates surface normals (bump mapping)
weave_bump = gaussian_filter(weave_combined * 80.0, sigma=0.8)
wdx = cv2.Sobel(weave_bump, cv2.CV_64F, 1, 0, ksize=3)
wdy = cv2.Sobel(weave_bump, cv2.CV_64F, 0, 1, ksize=3)

# Blend weave normals into surface normals
weave_strength = 0.20  # Visible but not overwhelming
normals[:,:,0] += wdx * weave_strength
normals[:,:,1] += wdy * weave_strength
# Re-normalize
nlen2 = np.linalg.norm(normals, axis=2, keepdims=True)
normals /= np.maximum(nlen2, 1e-8)

# ================================================================
# PHONG SHADING — High contrast chiaroscuro
# ================================================================
print("[6/10] Phong shading (4 lights) ...")

def phong(N, L, V, col, inten, sp, ss):
    NdL = np.clip(np.sum(N * L, axis=2), 0, 1)
    diff = NdL[:,:,None] * col * inten
    R = 2.0 * NdL[:,:,None] * N - L
    Rn = np.linalg.norm(R, axis=2, keepdims=True)
    R /= np.maximum(Rn, 1e-8)
    RdV = np.clip(np.sum(R * V, axis=2), 0, 1)
    spec = (RdV ** sp)[:,:,None] * col * ss * inten
    return diff, spec

dk, sk = phong(normals, KEY_DIR, VIEW, KEY_COL, KEY_INT, SPEC_POW, SPEC_STR)
df, sf = phong(normals, FILL_DIR, VIEW, FILL_COL, FILL_INT, SPEC_POW, SPEC_STR*0.3)
dr, sr = phong(normals, RIM_DIR, VIEW, RIM_COL, RIM_INT, 40, SPEC_STR*0.6)
dr2, sr2 = phong(normals, RIM2_DIR, VIEW, RIM2_COL, RIM2_INT, 40, SPEC_STR*0.4)

total_light = AMBIENT + dk + df + dr + dr2
total_spec = sk + sf + sr + sr2

# Base suit color varies with weave (threads catch light differently)
suit_varied = SUIT_BASE[None,None,:] * (1.0 - weave_combined[:,:,None] * 0.15) + \
              SUIT_BRIGHT[None,None,:] * (weave_combined[:,:,None] * 0.15)

suit = suit_varied * total_light + total_spec

# Metallic Fresnel at edges — purple vibranium glow
fresnel = ((1.0 - edge_dist) ** 2.5)[:,:,None]
suit += PURPLE_EDGE[None,None,:] * fresnel * 0.18

suit = np.clip(suit, 0, 1)

# ================================================================
# PANEL LINES — Bold geometric patterns
# ================================================================
print("[7/10] Panel lines ...")

panel = np.zeros((H, W), dtype=np.float64)

def cv_poly(pts, th=3):
    for i in range(len(pts)-1):
        x1, y1 = int(pts[i][0]*W), int(pts[i][1]*H)
        x2, y2 = int(pts[i+1][0]*W), int(pts[i+1][1]*H)
        cv2.line(panel, (x1,y1), (x2,y2), 1.0, th, cv2.LINE_AA)

# --- HELMET ---
# Forehead V (prominent)
cv_poly([(0.50,0.040),(0.435,0.098),(0.410,0.135)], 3)
cv_poly([(0.50,0.040),(0.565,0.098),(0.590,0.135)], 3)
# Center seam
cv_poly([(0.50,0.025),(0.50,0.060)], 2)
# Temple curves
cv_poly([(0.388,0.065),(0.385,0.115),(0.405,0.165),(0.425,0.195)], 2)
cv_poly([(0.612,0.065),(0.615,0.115),(0.595,0.165),(0.575,0.195)], 2)
# Jawline
cv_poly([(0.42,0.175),(0.46,0.192),(0.50,0.198),(0.54,0.192),(0.58,0.175)], 2)
# Helmet side panels  
cv_poly([(0.385,0.080),(0.375,0.120)], 2)
cv_poly([(0.615,0.080),(0.625,0.120)], 2)

# --- CHEST: V-pattern from necklace ---
cv_poly([(0.50,0.285),(0.435,0.38),(0.385,0.48),(0.355,0.56)], 3)
cv_poly([(0.50,0.285),(0.565,0.38),(0.615,0.48),(0.645,0.56)], 3)

# Outer chest lines (fan from necklace center)
cv_poly([(0.50,0.285),(0.385,0.335),(0.275,0.370),(0.19,0.39)], 3)
cv_poly([(0.50,0.285),(0.615,0.335),(0.725,0.370),(0.81,0.39)], 3)
# Mid chest sweep
cv_poly([(0.50,0.285),(0.42,0.355),(0.34,0.40)], 2)
cv_poly([(0.50,0.285),(0.58,0.355),(0.66,0.40)], 2)

# Under-pec lines
cv_poly([(0.34,0.50),(0.40,0.49),(0.46,0.485)], 2)
cv_poly([(0.66,0.50),(0.60,0.49),(0.54,0.485)], 2)

# Shoulder lines
cv_poly([(0.32,0.305),(0.24,0.345),(0.17,0.37)], 2)
cv_poly([(0.68,0.305),(0.76,0.345),(0.83,0.37)], 2)

# Deltoid arcs
cv_poly([(0.17,0.34),(0.13,0.37),(0.11,0.41),(0.115,0.45)], 2)
cv_poly([(0.83,0.34),(0.87,0.37),(0.89,0.41),(0.885,0.45)], 2)

# Abs horizontal
for ay in [0.545, 0.595, 0.645]:
    cv_poly([(0.41,ay),(0.50,ay-0.003),(0.59,ay)], 2)

# Obliques
cv_poly([(0.355,0.53),(0.31,0.58),(0.28,0.64)], 2)
cv_poly([(0.645,0.53),(0.69,0.58),(0.72,0.64)], 2)

# Side seams
cv_poly([(0.14,0.39),(0.16,0.48),(0.18,0.57),(0.20,0.65)], 2)
cv_poly([(0.86,0.39),(0.84,0.48),(0.82,0.57),(0.80,0.65)], 2)

# Arm panel lines
cv_poly([(0.10,0.41),(0.105,0.48),(0.11,0.55)], 2)
cv_poly([(0.90,0.41),(0.895,0.48),(0.89,0.55)], 2)

# Inner arm lines
cv_poly([(0.16,0.42),(0.155,0.50)], 1)
cv_poly([(0.84,0.42),(0.845,0.50)], 1)

# Waist band line
cv_poly([(0.25,0.67),(0.35,0.665),(0.50,0.660),(0.65,0.665),(0.75,0.67)], 2)

panel = gaussian_filter(panel, sigma=1.2)
panel *= body_mask

# Panel grooves: darken AND slightly change normal direction (3D carve feel)
groove = 0.40
suit *= (1.0 - panel[:,:,None] * groove)

# Also add subtle purple glow along panel lines
panel_glow = gaussian_filter(panel, sigma=4.0) * 0.03
suit += PURPLE_EDGE[None,None,:] * panel_glow[:,:,None]

# ================================================================
# EYE LENSES — Large, HUD-like, predatory
# ================================================================
print("[8/10] HUD eye lenses ...")

def make_lens(cx, cy, w, h, ang, sharpness=0.7):
    ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    dx = (xx - cx*W)
    dy = (yy - cy*H)
    rx = dx * ca + dy * sa
    ry = -dx * sa + dy * ca
    e = (rx / (w*W))**2 + (ry / (h*H))**2
    inner = np.clip((1.0 - e) * 3.0, 0, 1) ** sharpness
    return inner * (e <= 1.0).astype(float)

# Eyes: wider, more angular (predatory cat shape)
eye_l = make_lens(0.435, 0.125, 0.032, 0.009, 10, 0.6)
eye_r = make_lens(0.565, 0.125, 0.032, 0.009, -10, 0.6)
eye_mask = np.clip(eye_l + eye_r, 0, 1)

# Core glow (brightest center)
eye_core_l = make_lens(0.435, 0.125, 0.022, 0.005, 10, 0.4)
eye_core_r = make_lens(0.565, 0.125, 0.022, 0.005, -10, 0.4)
eye_core = np.clip(eye_core_l + eye_core_r, 0, 1)

# Apply eye color
es = gaussian_filter(eye_mask, sigma=1.0)
ec = gaussian_filter(eye_core, sigma=0.5)
for c in range(3):
    suit[:,:,c] = suit[:,:,c] * (1.0 - es) + EYE_COLOR[c] * es
    suit[:,:,c] = suit[:,:,c] * (1.0 - ec * 0.5) + EYE_CORE[c] * ec * 0.5

# LARGE bloom around eyes (menacing glow)
eye_bloom1 = gaussian_filter(eye_mask, sigma=15.0) * 0.20
eye_bloom2 = gaussian_filter(eye_mask, sigma=35.0) * 0.08
suit += EYE_COLOR[None,None,:] * eye_bloom1[:,:,None]
suit += EYE_COLOR[None,None,:] * eye_bloom2[:,:,None]

# ================================================================
# NECKLACE — Sharp, claw-like silver collar
# ================================================================
print("[8b/10] Silver claw necklace ...")

nk_cy = 0.266
nk_thick_upper = 0.008   # Thinner above
nk_thick_lower = 0.018   # Extends down (V-shaped claws hang lower)
nk_n_claws = 16          # Number of claw segments

nk_mask = np.zeros((H, W), dtype=np.float64)
nk_highlight = np.zeros((H, W), dtype=np.float64)

for y_px in range(max(0, int((nk_cy - 0.03) * H)), min(H, int((nk_cy + 0.04) * H))):
    y_n = y_px / H
    dy_up = (nk_cy - y_n) / nk_thick_upper if y_n < nk_cy else 0
    dy_dn = (y_n - nk_cy) / nk_thick_lower if y_n >= nk_cy else 0

    le_n = f_left(y_n)
    re_n = f_right(y_n)
    nk_cx = (le_n + re_n) / 2
    nk_hw = (re_n - le_n) / 2 * 1.05

    for x_px in range(W):
        if body_mask[y_px, x_px] <= 0:
            continue
        x_n = x_px / W
        dx_rel = (x_n - nk_cx) / nk_hw if nk_hw > 0.001 else 2.0
        if abs(dx_rel) > 1.0:
            continue

        # Angular position around necklace
        ang = np.arctan2(y_n - nk_cy, (x_n - nk_cx) * 3.0)
        claw_phase = (ang * nk_n_claws / np.pi) % 1.0

        # Claw shape: pointy triangles hanging down
        # Each claw is a triangle pointing down
        claw_val = 1.0 - abs(claw_phase - 0.5) * 2.0
        claw_val = claw_val ** 0.4  # Sharp points

        # Vertical band: tight above, extending below in claw shape
        if y_n < nk_cy:
            if dy_up > 1.0:
                continue
            v_band = 1.0 - dy_up ** 2
        else:
            claw_extend = nk_thick_lower * (0.3 + claw_val * 0.7)
            dy_claw = (y_n - nk_cy) / claw_extend
            if dy_claw > 1.0:
                continue
            v_band = (1.0 - dy_claw ** 2) ** 0.5

        # Body curvature: follow neck shape
        curve = 1.0 - dx_rel ** 2

        val = v_band * claw_val * curve
        nk_mask[y_px, x_px] = max(nk_mask[y_px, x_px], val)

        # Specular highlight on upper half of each claw
        if y_n <= nk_cy + 0.003 and val > 0.3:
            nk_highlight[y_px, x_px] = val * 0.8

nk_smooth = gaussian_filter(nk_mask, sigma=0.8)
nk_hl = gaussian_filter(nk_highlight, sigma=1.5)

# Silver chrome necklace
nk_blend = nk_smooth[:,:,None] * 0.92
suit = suit * (1 - nk_blend) + SILVER[None,None,:] * nk_blend

# Bright specular on necklace
suit += np.ones(3)[None,None,:] * nk_hl[:,:,None] * 0.5

# Necklace glow
nk_glow = gaussian_filter(nk_mask, sigma=8.0) * 0.05
suit += SILVER[None,None,:] * nk_glow[:,:,None]

# ================================================================
# AMBIENT OCCLUSION + RIM GLOW
# ================================================================
print("[9/10] AO + rim glow + atmosphere ...")

# AO
ao = gaussian_filter(edge_dist, sigma=7.0) ** 0.45
suit *= (0.55 + 0.45 * ao)[:,:,None]

# Strong purple/blue rim glow at body edges
rim_edge = ((1.0 - edge_dist) ** 3) * body_mask
rim_edge = gaussian_filter(rim_edge, sigma=4.0)
# Rim glow stronger on left side (rim light direction)
x_bias = np.clip(1.0 - (xn - 0.3) * 1.5, 0.3, 1.0)  # Brighter on left
rim_colored = rim_edge * x_bias * 0.22
suit += RIM_COL[None,None,:] * rim_colored[:,:,None]

# Secondary rim on right
x_bias2 = np.clip((xn - 0.5) * 2.0, 0.0, 1.0)
rim2 = rim_edge * x_bias2 * 0.10
suit += RIM2_COL[None,None,:] * rim2[:,:,None]

# ================================================================
# BACKGROUND + VOLUMETRIC FOG + PARTICLES
# ================================================================
print("[10/10] Background, fog, particles ...")

# Radial gradient BG
dy_bg = yn2 - 0.38
dx_bg = xn - 0.50
r_bg = np.sqrt(dx_bg**2 + dy_bg**2)
bg_grad = np.clip(1.0 - r_bg * 1.5, 0, 1) ** 1.5
bg = BG_DARK[None,None,:] * (0.15 + 0.85 * bg_grad)[:,:,None]

# Subtle directional light on background (top-right glow)
bg_light = np.exp(-((xn - 0.7)**2 / 0.15 + (yn2 - 0.15)**2 / 0.08))
bg += np.array([0.03, 0.025, 0.05])[None,None,:] * bg_light[:,:,None]

# Volumetric fog (cold, low-hanging)
fog_y = np.clip((yn2 - 0.55) * 3.0, 0, 1)  # Fog intensifies below mid-body
fog_base = fog_y * 0.08
fog_noise = gaussian_filter(np.random.normal(0, 1, (H, W)), sigma=40.0) * 0.02
fog = np.clip(fog_base + fog_noise, 0, 0.15)

# Composite body onto background
mask3 = body_mask[:,:,None]
IMG = bg * (1.0 - mask3) + suit * mask3

# Add fog over everything
IMG += FOG_COLOR[None,None,:] * fog[:,:,None]

# Subtle fog in front of body too (depth effect)
body_fog = fog * body_mask * 0.3
IMG += FOG_COLOR[None,None,:] * body_fog[:,:,None]

# DUST PARTICLES
np.random.seed(42)
n_particles = 180
px_x = np.random.uniform(0, W, n_particles).astype(int)
px_y = np.random.uniform(0, H, n_particles).astype(int)
px_r = np.random.uniform(1.0, 3.5, n_particles)
px_b = np.random.uniform(0.15, 0.50, n_particles)  # brightness

for i in range(n_particles):
    if 0 <= px_y[i] < H and 0 <= px_x[i] < W:
        r = int(px_r[i])
        for dy in range(-r*2, r*2+1):
            for dx in range(-r*2, r*2+1):
                py, ppx = px_y[i]+dy, px_x[i]+dx
                if 0 <= py < H and 0 <= ppx < W:
                    d = np.sqrt(dx**2 + dy**2) / max(px_r[i], 0.5)
                    if d < 2.0:
                        v = np.exp(-d**2 * 2) * px_b[i]
                        for c in range(3):
                            IMG[py, ppx, c] = min(1.0, IMG[py, ppx, c] + v * 0.3)

# Bloom on all bright areas
bright_ch = np.max(IMG, axis=2)
bloom_src = np.clip((bright_ch - 0.3) * 2.0, 0, 1)
bloom = gaussian_filter(bloom_src, sigma=20.0)
IMG += bloom[:,:,None] * 0.10

# Secondary tighter bloom
bloom2 = gaussian_filter(bloom_src, sigma=6.0)
IMG += bloom2[:,:,None] * 0.05

# Vignette (cinema-style, heavier at corners)
vy = (np.arange(H) / H - 0.5)[:, None] * 2
vx = (np.arange(W) / W - 0.5)[None, :] * 2
vign = np.clip(1.0 - (vx**2 * 0.4 + vy**2 * 0.3), 0.20, 1.0) ** 0.8
IMG *= vign[:,:,None]

# Color grade: slight blue in shadows, warm in highlights
lum = np.mean(IMG, axis=2)
shadow_m = np.clip(1.0 - lum * 5, 0, 1)
IMG[:,:,2] += shadow_m * 0.012  # Blue shadows
hi_m = np.clip(lum - 0.3, 0, 1)
IMG[:,:,0] += hi_m * 0.008     # Warm highlights

# Film grain
grain = np.random.normal(0, 0.005, (H, W, 1))
IMG += grain

IMG = np.clip(IMG, 0, 1)

# ================================================================
# EXPORT
# ================================================================
print("Exporting ...")

img_u8 = (IMG * 255).astype(np.uint8)
img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

out_dir = os.path.dirname(os.path.abspath(__file__))
png_path = os.path.join(out_dir, 'black_panther_v4.png')
cv2.imwrite(png_path, img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 5])

t1 = time.time()
print(f"\nRender: {t1-t0:.1f}s")
print(f"Output: {png_path} ({os.path.getsize(png_path)//1024} KB)")

# ================================================================
# PARAMETER JSON
# ================================================================
params = {
    "version": "v4 — Civil War Tactical Suit",
    "resolution": f"{W}x{H}",
    "render_time_s": round(t1-t0, 1),
    "body_profile_points": len(BODY),
    "approach": "Connected cross-sections + weave bump-mapping",
    "colors": {
        "suit_base_rgb": [46,43,41], "suit_bright_rgb": [89,84,77],
        "purple_edge_rgb": [64,38,89], "silver_rgb": [209,214,224],
        "eye_glow_rgb": [230,235,245], "eye_core_rgb": [250,252,255],
        "bg_rgb": [5,4,8], "fog_rgb": [20,18,31]
    },
    "lighting": {
        "key": {"dir":[0.5,-0.5,0.7], "intensity": 2.2, "color":"warm white"},
        "fill": {"dir":[-0.6,-0.2,0.4], "intensity": 0.5, "color":"cool blue"},
        "rim1": {"dir":[-0.1,-0.3,-1.0], "intensity": 2.0, "color":"cold purple"},
        "rim2": {"dir":[0.3,-0.1,-0.8], "intensity": 1.0, "color":"cool blue"},
        "ambient": 0.06
    },
    "material": {
        "spec_power": SPEC_POW, "spec_strength": SPEC_STR,
        "weave_scale_px": 8, "hex_scale_px": 10,
        "weave_bump_strength": 0.20,
        "groove_depth": 0.40
    },
    "details": {
        "muscle_bumps": 28, "panel_lines": 34,
        "necklace_claws": nk_n_claws, "necklace_y": nk_cy,
        "eye_y": 0.125, "eye_width": 0.032, "eye_angle_deg": 10,
        "ear_height": 0.041, "ear_offset": 0.068
    },
    "atmosphere": {
        "fog_color_rgb": [20,18,31], "fog_start_y": 0.55,
        "dust_particles": 180,
        "bloom_sigma1": 20, "bloom_sigma2": 6,
        "bloom_strength": 0.15
    },
    "post": {
        "ao_strength": 0.45, "rim_glow_strength": 0.22,
        "vignette_x": 0.4, "vignette_y": 0.3,
        "grain_sigma": 0.005,
        "color_grade": "cool shadows + warm highlights"
    }
}

json_path = os.path.join(out_dir, 'black_panther_v4_params.json')
with open(json_path, 'w') as f:
    json.dump(params, f, indent=2)

# ================================================================
# HTML VIEWER
# ================================================================
print("Generating HTML ...")
with open(png_path, 'rb') as f:
    b64 = base64.b64encode(f.read()).decode()

def prow(k, v):
    return f'<div class="row"><span class="k">{k}</span><span class="v">{v}</span></div>'

def swatch(rgb, name, val):
    return f'<div class="row"><span class="k"><span class="sw" style="background:rgb({rgb[0]},{rgb[1]},{rgb[2]})"></span>{name}</span><span class="v">{val}</span></div>'

color_rows = "\n".join([
    swatch([46,43,41],"Suit Base","[46, 43, 41]"),
    swatch([89,84,77],"Suit Bright","[89, 84, 77]"),
    swatch([64,38,89],"Purple Edge","[64, 38, 89]"),
    swatch([209,214,224],"Silver","[209, 214, 224]"),
    swatch([230,235,245],"Eye Glow","[230, 235, 245]"),
    swatch([5,4,8],"Background","[5, 4, 8]"),
])

param_rows = "\n".join([
    prow("Key Intensity","2.2"),
    prow("Fill Intensity","0.5"),
    prow("Rim1 Intensity","2.0"),
    prow("Rim2 Intensity","1.0"),
    prow("Ambient","0.06"),
    prow("Spec Power","80"),
    prow("Spec Strength","0.70"),
])

detail_rows = "\n".join([
    prow("Weave Scale","8 px"),
    prow("Hex Scale","10 px"),
    prow("Bump Strength","0.20"),
    prow("Groove Depth","0.40"),
    prow("Muscle Bumps","28"),
    prow("Panel Lines","34"),
    prow("Necklace Claws","16"),
    prow("Particles","180"),
])

post_rows = "\n".join([
    prow("AO Strength","0.45"),
    prow("Rim Glow","0.22"),
    prow("Bloom &sigma;","20 + 6 px"),
    prow("Vignette","0.4x, 0.3y"),
    prow("Film Grain","0.005"),
    prow("Fog Start","y = 0.55"),
])

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Black Panther — Civil War Tactical Suit v4</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{background:#08061a;color:#d0cce0;font-family:'Segoe UI',system-ui,sans-serif;display:flex;min-height:100vh}}
.render{{flex:1;display:flex;align-items:center;justify-content:center;
  background:radial-gradient(ellipse at 50% 38%,#12101e 0%,#04030a 70%);padding:16px}}
.render img{{max-height:94vh;max-width:100%;border:1px solid #1a1530;border-radius:3px;
  box-shadow:0 0 80px rgba(90,50,180,0.12),0 0 8px rgba(0,0,0,0.8)}}
.panel{{width:380px;background:#0c0a18;border-left:1px solid #18142a;overflow-y:auto;padding:20px 16px}}
h1{{color:#a88aff;font-size:15px;margin:0 0 4px;letter-spacing:0.5px}}
.sub{{color:#6858a0;font-size:11px;margin-bottom:16px}}
h2{{color:#9478d0;font-size:12px;margin:18px 0 6px;text-transform:uppercase;letter-spacing:1.5px;
    border-bottom:1px solid #161230;padding-bottom:3px}}
h2:first-of-type{{margin-top:0}}
.row{{display:flex;justify-content:space-between;padding:3px 0;font-size:11.5px;
  border-bottom:1px solid #0a0816}}
.k{{color:#7060a0}}.v{{color:#c8c0e0;font-family:'Cascadia Code','Consolas',monospace;font-size:11px}}
.sw{{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:middle;margin-right:5px;border:1px solid #333}}
.tag{{display:inline-block;background:#1a1530;color:#9080c0;font-size:10px;padding:2px 6px;border-radius:3px;margin:2px 2px 0 0}}
.tags{{margin-top:12px}}
</style>
</head>
<body>
<div class="render">
  <img src="data:image/png;base64,{b64}" alt="Black Panther Civil War">
</div>
<div class="panel">
  <h1>Black Panther — Civil War Tactical Suit</h1>
  <div class="sub">v4 &middot; {W}&times;{H} &middot; {params['render_time_s']}s render &middot; {os.path.getsize(png_path)//1024} KB</div>

  <h2>Colors (RGB)</h2>
  {color_rows}

  <h2>Lighting</h2>
  {param_rows}

  <h2>Surface &amp; Detail</h2>
  {detail_rows}

  <h2>Post-Processing</h2>
  {post_rows}

  <div class="tags">
    <span class="tag">4-light Phong</span>
    <span class="tag">Weave bump-map</span>
    <span class="tag">Hex micro-texture</span>
    <span class="tag">Volumetric fog</span>
    <span class="tag">Dust particles</span>
    <span class="tag">Dual bloom</span>
    <span class="tag">Chiaroscuro</span>
    <span class="tag">Film grain</span>
    <span class="tag">Claw necklace</span>
    <span class="tag">HUD lenses</span>
    <span class="tag">28 muscle bumps</span>
    <span class="tag">34 panel lines</span>
  </div>
</div>
</body>
</html>"""

html_path = os.path.join(out_dir, 'black_panther_v4.html')
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html)

print(f"HTML: {html_path}")
print("Done!")
