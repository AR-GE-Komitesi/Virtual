"""
Black Panther MCU Render v3 — Vectorized Cross-Section Body Model
=================================================================
FULLY VECTORIZED with NumPy — no per-pixel Python loops.
Connected body via smooth cross-sections (not separate primitives).

Pipeline: mask → heightmap → normals → Phong → panels → details → post
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from scipy.interpolate import interp1d
import json, base64, os, time

t0 = time.time()

# ================================================================
# CONFIG
# ================================================================
W, H = 1200, 1600

# Colors (RGB float [0,1]) — from reference pixel analysis
SUIT_BASE     = np.array([0.122, 0.118, 0.102])
SUIT_HI       = np.array([0.212, 0.196, 0.184])
PURPLE_TINT   = np.array([0.235, 0.118, 0.275])
SILVER        = np.array([0.784, 0.784, 0.824])
EYE_GLOW      = np.array([0.863, 0.882, 0.922])
NECKLACE_COL  = np.array([0.745, 0.765, 0.804])
BG_COL        = np.array([0.031, 0.024, 0.047])

# Lights
KEY_DIR = np.array([0.4, -0.6, 0.7]);  KEY_DIR /= np.linalg.norm(KEY_DIR)
FILL_DIR= np.array([-0.5, -0.3, 0.5]); FILL_DIR/= np.linalg.norm(FILL_DIR)
RIM_DIR = np.array([0.0, -0.2, -1.0]); RIM_DIR /= np.linalg.norm(RIM_DIR)
VIEW    = np.array([0.0, 0.0, 1.0])

KEY_INT, KEY_COL  = 1.3, np.array([1.0, 0.98, 0.95])
FILL_INT,FILL_COL = 0.35, np.array([0.7, 0.75, 1.0])
RIM_INT, RIM_COL  = 0.9, np.array([0.6, 0.5, 0.9])
AMBIENT = 0.10
SPEC_P, SPEC_S = 64, 0.45

# ================================================================
# BODY CROSS-SECTION PROFILE (connected silhouette)
# ================================================================
BODY = [
    # (y_norm, left, right)  — normalized [0,1]
    # HEAD
    (0.025, 0.460, 0.540),
    (0.035, 0.445, 0.555),
    (0.050, 0.420, 0.580),
    (0.070, 0.400, 0.600),
    (0.090, 0.390, 0.610),
    (0.110, 0.385, 0.615),
    (0.130, 0.387, 0.613),
    (0.150, 0.393, 0.607),
    (0.170, 0.402, 0.598),
    (0.185, 0.412, 0.588),
    (0.200, 0.425, 0.575),
    # NECK
    (0.215, 0.432, 0.568),
    (0.230, 0.428, 0.572),
    (0.245, 0.420, 0.580),
    # NECKLACE / TRAP
    (0.258, 0.405, 0.595),
    (0.270, 0.390, 0.610),
    (0.282, 0.370, 0.630),
    # SHOULDER SLOPE
    (0.295, 0.330, 0.670),
    (0.310, 0.280, 0.720),
    (0.325, 0.230, 0.770),
    (0.340, 0.185, 0.815),
    (0.355, 0.150, 0.850),
    # DELTOIDS
    (0.370, 0.125, 0.875),
    (0.385, 0.110, 0.890),
    (0.400, 0.100, 0.900),
    # UPPER ARM + CHEST
    (0.420, 0.092, 0.908),
    (0.445, 0.088, 0.912),
    (0.470, 0.092, 0.908),
    (0.495, 0.098, 0.902),
    # MID TORSO
    (0.520, 0.108, 0.892),
    (0.550, 0.120, 0.880),
    (0.580, 0.135, 0.865),
    (0.610, 0.150, 0.850),
    (0.640, 0.162, 0.838),
    # WAIST / HIP
    (0.670, 0.170, 0.830),
    (0.700, 0.175, 0.825),
    (0.730, 0.178, 0.822),
    (0.760, 0.180, 0.820),
    (0.800, 0.183, 0.817),
    (0.850, 0.185, 0.815),
    (0.900, 0.190, 0.810),
    (0.950, 0.195, 0.805),
    (1.000, 0.200, 0.800),
]

# ================================================================
# PHASE 1: Body mask + edge distance (VECTORIZED)
# ================================================================
print("Phase 1: Body mask ...")

prof_y = np.array([p[0] for p in BODY])
prof_l = np.array([p[1] for p in BODY])
prof_r = np.array([p[2] for p in BODY])

f_left  = interp1d(prof_y, prof_l, kind='cubic', fill_value='extrapolate')
f_right = interp1d(prof_y, prof_r, kind='cubic', fill_value='extrapolate')

y_norm = np.linspace(0, 1, H)
left_arr  = f_left(y_norm)   # (H,)
right_arr = f_right(y_norm)  # (H,)
cx_arr = (left_arr + right_arr) / 2.0  # center x norm
hw_arr = (right_arr - left_arr) / 2.0  # half-width norm

# Pixel grids
yy, xx = np.mgrid[0:H, 0:W]
x_norm = xx / W                 # (H, W)
y_norm_2d = yy / H             # (H, W)

# Broadcast body edges
cx_2d = cx_arr[:, np.newaxis]   # (H, 1)
hw_2d = hw_arr[:, np.newaxis]   # (H, 1)

# Normalized distance from center: 0 at center, 1 at edge
dx_norm = np.where(hw_2d > 0.001,
                   np.abs(x_norm - cx_2d) / hw_2d,
                   2.0)

# Body mask: inside if dx_norm < 1
body_mask = np.zeros((H, W), dtype=np.float64)
inside = dx_norm < 1.0
# Anti-alias at edges (soft boundary in last 3%)
aa_zone = (dx_norm > 0.97) & (dx_norm < 1.0)
body_mask[inside & ~aa_zone] = 1.0
body_mask[aa_zone] = (1.0 - dx_norm[aa_zone]) / 0.03

# Above first profile point or below last → no body
top_y = int(BODY[0][0] * H)
body_mask[:max(0, top_y - 5), :] = 0

# Edge distance (1=center, 0=edge)
edge_dist = np.clip(1.0 - dx_norm, 0, 1) * body_mask

# ================================================================
# PHASE 1b: Cat ears
# ================================================================
print("Phase 1b: Cat ears ...")

def make_ear_mask(tip_x, tip_y, base_y, half_w):
    """Vectorized triangular ear."""
    mask = np.zeros((H, W), dtype=np.float64)
    tip_px = int(tip_x * W)
    tip_py = int(tip_y * H)
    base_py = int(base_y * H)
    hw_px = int(half_w * W)

    ear_h = base_py - tip_py
    if ear_h <= 0:
        return mask

    for row in range(max(0, tip_py), min(H, base_py + 1)):
        t = (row - tip_py) / ear_h
        local_hw = hw_px * t
        lx = int(tip_px - local_hw)
        rx = int(tip_px + local_hw)
        lx = max(0, lx)
        rx = min(W - 1, rx)
        if rx > lx:
            cols = np.arange(lx, rx + 1)
            local_cx = tip_px
            d = np.abs(cols - local_cx) / max(local_hw, 1)
            mask[row, lx:rx+1] = np.clip(1.0 - d, 0, 1)
    return mask

head_cx = 0.50
ear_base_y = 0.040  # Where ears meet the head
ear_tip_y = 0.000   # Ear tip
ear_hw = 0.030      # Half-width at base

# Offset from center
ear_offset = 0.065

left_ear = make_ear_mask(head_cx - ear_offset, ear_tip_y, ear_base_y, ear_hw)
right_ear = make_ear_mask(head_cx + ear_offset, ear_tip_y, ear_base_y, ear_hw)

body_mask = np.maximum(body_mask, left_ear)
body_mask = np.maximum(body_mask, right_ear)
edge_dist = np.maximum(edge_dist, left_ear * 0.6)
edge_dist = np.maximum(edge_dist, right_ear * 0.6)

# ================================================================
# PHASE 2: Height map (VECTORIZED)
# ================================================================
print("Phase 2: Height map ...")

# Cylindrical cross-section: h = sqrt(1 - dx^2)
dx_clamped = np.clip(dx_norm, 0.0, 0.999)
height_map = np.sqrt(1.0 - dx_clamped**2) * 0.5 * body_mask

# Muscle bumps (vectorized Gaussian bumps)
def add_bump(hmap, cy, cx, sy, sx, strength):
    """Add Gaussian bump centered at (cx, cy) with sigma (sx, sy)."""
    dy = (y_norm_2d - cy) / sy
    dx2 = (x_norm - cx) / sx
    g = np.exp(-2.0 * (dx2**2 + dy**2))
    hmap += strength * g * body_mask

# Pectorals
add_bump(height_map, 0.44, 0.42, 0.04, 0.05, 0.025)
add_bump(height_map, 0.44, 0.58, 0.04, 0.05, 0.025)
# Deltoids
add_bump(height_map, 0.38, 0.16, 0.03, 0.04, 0.020)
add_bump(height_map, 0.38, 0.84, 0.03, 0.04, 0.020)
# Sternum groove
add_bump(height_map, 0.46, 0.50, 0.06, 0.008, -0.015)
# Abs (3 rows × 2)
for ay in [0.56, 0.61, 0.66]:
    s = 0.012 - (ay - 0.56) * 0.02
    add_bump(height_map, ay, 0.47, 0.018, 0.025, max(s, 0.007))
    add_bump(height_map, ay, 0.53, 0.018, 0.025, max(s, 0.007))
# Traps
add_bump(height_map, 0.26, 0.44, 0.025, 0.035, 0.018)
add_bump(height_map, 0.26, 0.56, 0.025, 0.035, 0.018)
# Biceps
add_bump(height_map, 0.45, 0.13, 0.025, 0.025, 0.015)
add_bump(height_map, 0.45, 0.87, 0.025, 0.025, 0.015)
# Obliques
add_bump(height_map, 0.60, 0.32, 0.04, 0.03, 0.010)
add_bump(height_map, 0.60, 0.68, 0.04, 0.03, 0.010)

height_map = gaussian_filter(height_map, sigma=4.0)

# ================================================================
# PHASE 3: Surface normals
# ================================================================
print("Phase 3: Normals ...")

hscale = height_map * 350.0
dhdx = cv2.Sobel(hscale, cv2.CV_64F, 1, 0, ksize=5)
dhdy = cv2.Sobel(hscale, cv2.CV_64F, 0, 1, ksize=5)

normals = np.stack([-dhdx, -dhdy, np.ones((H, W))], axis=2)
nlen = np.linalg.norm(normals, axis=2, keepdims=True)
normals /= np.maximum(nlen, 1e-8)

# ================================================================
# PHASE 4: Phong shading (VECTORIZED)
# ================================================================
print("Phase 4: Phong shading ...")

def phong(N, L, V, col, intensity, sp, ss):
    NdL = np.sum(N * L, axis=2)
    NdL = np.clip(NdL, 0, 1)
    diff = NdL[:,:,None] * col * intensity

    R = 2.0 * NdL[:,:,None] * N - L
    Rn = np.linalg.norm(R, axis=2, keepdims=True)
    R /= np.maximum(Rn, 1e-8)
    RdV = np.clip(np.sum(R * V, axis=2), 0, 1)
    spec = (RdV ** sp)[:,:,None] * col * ss * intensity
    return diff, spec

dk, sk = phong(normals, KEY_DIR, VIEW, KEY_COL, KEY_INT, SPEC_P, SPEC_S)
df, sf = phong(normals, FILL_DIR, VIEW, FILL_COL, FILL_INT, SPEC_P, SPEC_S*0.3)
dr, sr = phong(normals, RIM_DIR, VIEW, RIM_COL, RIM_INT, 32, SPEC_S*0.5)

total_light = AMBIENT + dk + df + dr
total_spec  = sk + sf + sr

suit = SUIT_BASE[None, None, :] * total_light + total_spec

# Purple Fresnel at edges
fresnel = ((1.0 - edge_dist) ** 3)[:,:,None]
suit += PURPLE_TINT[None,None,:] * fresnel * 0.12

suit = np.clip(suit, 0, 1)

# ================================================================
# PHASE 5: Panel grooves (use OpenCV line drawing on float mask)
# ================================================================
print("Phase 5: Panel grooves ...")

panel = np.zeros((H, W), dtype=np.float64)

def cv_line(p1, p2, thick=2):
    """Draw anti-aliased line on panel mask using OpenCV."""
    x1, y1 = int(p1[0]*W), int(p1[1]*H)
    x2, y2 = int(p2[0]*W), int(p2[1]*H)
    cv2.line(panel, (x1,y1), (x2,y2), 1.0, thick, cv2.LINE_AA)

def cv_polyline(pts, thick=2):
    for i in range(len(pts)-1):
        cv_line(pts[i], pts[i+1], thick)

# Forehead V
cv_polyline([(0.50,0.045),(0.44,0.095),(0.415,0.13)], 2)
cv_polyline([(0.50,0.045),(0.56,0.095),(0.585,0.13)], 2)
# Helmet center
cv_line((0.50,0.025),(0.50,0.055), 2)
# Temple lines
cv_polyline([(0.39,0.07),(0.39,0.12),(0.41,0.17),(0.425,0.20)], 2)
cv_polyline([(0.61,0.07),(0.61,0.12),(0.59,0.17),(0.575,0.20)], 2)
# Jawline
cv_polyline([(0.42,0.18),(0.45,0.195),(0.50,0.205),(0.55,0.195),(0.58,0.18)], 2)

# Chest V-lines from necklace
cv_polyline([(0.50,0.29),(0.44,0.38),(0.39,0.48),(0.36,0.56)], 2)
cv_polyline([(0.50,0.29),(0.56,0.38),(0.61,0.48),(0.64,0.56)], 2)

# Outer chest lines
cv_polyline([(0.50,0.29),(0.39,0.34),(0.28,0.37),(0.20,0.39)], 2)
cv_polyline([(0.50,0.29),(0.61,0.34),(0.72,0.37),(0.80,0.39)], 2)

# Under-pec
cv_polyline([(0.36,0.51),(0.42,0.495),(0.48,0.49)], 2)
cv_polyline([(0.64,0.51),(0.58,0.495),(0.52,0.49)], 2)

# Shoulder lines
cv_polyline([(0.31,0.31),(0.22,0.355),(0.15,0.375)], 2)
cv_polyline([(0.69,0.31),(0.78,0.355),(0.85,0.375)], 2)

# Deltoid curves
cv_polyline([(0.18,0.35),(0.14,0.38),(0.12,0.42),(0.125,0.46)], 2)
cv_polyline([(0.82,0.35),(0.86,0.38),(0.88,0.42),(0.875,0.46)], 2)

# Abs horizontal
for ay in [0.555, 0.605, 0.655]:
    cv_polyline([(0.42,ay),(0.50,ay-0.003),(0.58,ay)], 1)

# Obliques
cv_polyline([(0.36,0.54),(0.31,0.59),(0.29,0.64)], 1)
cv_polyline([(0.64,0.54),(0.69,0.59),(0.71,0.64)], 1)

# Side seams
cv_polyline([(0.15,0.40),(0.17,0.50),(0.19,0.60),(0.21,0.70)], 1)
cv_polyline([(0.85,0.40),(0.83,0.50),(0.81,0.60),(0.79,0.70)], 1)

# Arm panel lines
cv_polyline([(0.10,0.42),(0.10,0.50),(0.11,0.58)], 1)
cv_polyline([(0.90,0.42),(0.90,0.50),(0.89,0.58)], 1)

panel = gaussian_filter(panel, sigma=1.5)
panel *= body_mask

# Apply as darkening
groove_depth = 0.30
suit *= (1.0 - panel[:,:,None] * groove_depth)

# ================================================================
# PHASE 6: Eyes
# ================================================================
print("Phase 6: Eyes ...")

eye_mask = np.zeros((H, W), dtype=np.float64)

def make_eye(cx, cy, w, h, angle_deg):
    """Vectorized almond-shaped eye."""
    a = np.radians(angle_deg)
    ca, sa = np.cos(a), np.sin(a)
    dx = (xx - cx*W)
    dy = (yy - cy*H)
    rx =  dx * ca + dy * sa
    ry = -dx * sa + dy * ca
    e = (rx / (w*W))**2 + (ry / (h*H))**2
    return np.clip((1.0 - e), 0, 1) * (e <= 1.0).astype(float)

eye_mask += make_eye(0.44, 0.127, 0.027, 0.007, 8)
eye_mask += make_eye(0.56, 0.127, 0.027, 0.007, -8)
eye_mask = np.clip(eye_mask, 0, 1)

es = gaussian_filter(eye_mask, sigma=1.5)
suit = suit * (1.0 - es[:,:,None]) + EYE_GLOW[None,None,:] * es[:,:,None]

# Eye bloom
eb = gaussian_filter(eye_mask, sigma=10.0) * 0.25
suit += EYE_GLOW[None,None,:] * eb[:,:,None] * 0.4

# ================================================================
# PHASE 7: Necklace
# ================================================================
print("Phase 7: Necklace ...")

nk_cy = 0.268           # Y center
nk_thick = 0.013        # thickness
nk_segs = 20            # segments

# Band mask
dy_nk = np.abs(y_norm_2d - nk_cy) / nk_thick
band = np.clip(1.0 - dy_nk, 0, 1) * body_mask

# Width: necklace follows neck contour
nk_dx = np.where(hw_2d > 0.001,
                 np.abs(x_norm - cx_2d) / (hw_2d * 1.1),
                 2.0)
nk_within = (nk_dx < 1.0).astype(float)

# Segment pattern (triangular teeth)
angle_nk = np.arctan2(y_norm_2d - nk_cy, x_norm - cx_2d + 1e-8)
seg_phase = (angle_nk * nk_segs / np.pi) % 1.0
tooth = (1.0 - np.abs(seg_phase - 0.5) * 2.0) ** 0.3

nk_mask = band * nk_within * tooth
nk_mask = gaussian_filter(nk_mask, sigma=1.0)

# Apply chrome necklace
nk_blend = nk_mask[:,:,None] * 0.85
suit = suit * (1.0 - nk_blend) + NECKLACE_COL[None,None,:] * nk_blend

# Specular on necklace
nk_spec = (normals[:,:,2] ** 12) * nk_mask * 0.4
suit += SILVER[None,None,:] * nk_spec[:,:,None]

# ================================================================
# PHASE 8: Hex micro-texture (VECTORIZED)
# ================================================================
print("Phase 8: Hex texture ...")

S = 12.0  # hex scale
sqrt3 = np.sqrt(3)

# Axial hex coords
q = (2.0/3.0 * xx) / S
r = (-1.0/3.0 * xx + sqrt3/3.0 * yy) / S

# Round to nearest hex center (cube coords)
rq = np.round(q)
rr = np.round(r)
rs = np.round(-q - r)

dq = np.abs(rq - q)
dr = np.abs(rr - r)
ds = np.abs(rs - (-q - r))

fix_q = (dq > dr) & (dq > ds)
fix_r = ~fix_q & (dr > ds)
rq = np.where(fix_q, -rr - rs, rq)
rr = np.where(fix_r, -rq - rs, rr)

# Hex center in pixel space
hcx = S * (3.0/2.0 * rq)
hcy = S * (sqrt3 * (rr + rq / 2.0))

dist_hex = np.sqrt((xx - hcx)**2 + (yy - hcy)**2) / S
hex_edge = np.clip((dist_hex - 0.35) / 0.65, 0, 1) * body_mask

tex_str = 0.04
suit *= (1.0 - hex_edge[:,:,None] * tex_str)

# ================================================================
# PHASE 9: Post-processing
# ================================================================
print("Phase 9: Post-processing ...")

# 9a: AO (darken edges)
ao = gaussian_filter(edge_dist, sigma=6.0) ** 0.5
suit *= (0.6 + 0.4 * ao)[:,:,None]

# 9b: Rim glow (purple at edges)
rim = ((1.0 - edge_dist) ** 4) * body_mask
rim = gaussian_filter(rim, sigma=3.5)
suit += RIM_COL[None,None,:] * rim[:,:,None] * 0.10

# 9c: Background (radial gradient)
dy_bg = y_norm_2d - 0.40
dx_bg = x_norm - 0.50
r_bg = np.sqrt(dx_bg**2 + dy_bg**2)
bg_int = np.clip(1.0 - r_bg * 1.2, 0, 1)
bg = BG_COL[None,None,:] * (0.3 + 0.7 * bg_int)[:,:,None]

# 9d: Composite
mask3 = body_mask[:,:,None]
IMG = bg * (1.0 - mask3) + suit * mask3

# 9e: Bloom on bright areas
bright = np.max(IMG, axis=2)
bloom_src = np.clip((bright - 0.4) * 2.5, 0, 1)
bloom = gaussian_filter(bloom_src, sigma=18.0)
IMG += bloom[:,:,None] * 0.12

# 9f: Vignette
vy = (np.arange(H) / H - 0.5)[:, None] * 2
vx = (np.arange(W) / W - 0.5)[None, :] * 2
vign = np.clip(1.0 - (vx**2 + vy**2) * 0.22, 0.3, 1.0)
IMG *= vign[:,:,None]

# 9g: Subtle color grade (slight blue in shadows, warm highlights)
lum = np.mean(IMG, axis=2)
shadow_mask = np.clip(1.0 - lum * 4, 0, 1)[:,:,None]
IMG[:,:,2] += shadow_mask[:,:,0] * 0.01  # Blue in shadows

# 9h: Film grain
grain = np.random.normal(0, 0.006, (H, W, 1))
IMG += grain

IMG = np.clip(IMG, 0, 1)

# ================================================================
# EXPORT
# ================================================================
print("Exporting ...")

img_u8 = (IMG * 255).astype(np.uint8)
img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

out_dir = os.path.dirname(os.path.abspath(__file__))
png_path = os.path.join(out_dir, 'black_panther_v3.png')
cv2.imwrite(png_path, img_bgr)

t1 = time.time()
print(f"\nDone in {t1-t0:.1f}s → {png_path}")
print(f"Resolution: {W}×{H}")

# Parameter JSON
params = {
    "resolution": f"{W}x{H}",
    "render_time_s": round(t1-t0, 1),
    "body_profile_points": len(BODY),
    "suit_base_rgb": [31,30,26], "suit_highlight_rgb": [54,50,47],
    "purple_tint_rgb": [60,30,70], "silver_rgb": [200,200,210],
    "eye_glow_rgb": [220,225,235], "necklace_rgb": [190,195,205],
    "bg_rgb": [8,6,12],
    "key_light": {"dir":[0.4,-0.6,0.7], "intensity":1.3},
    "fill_light": {"dir":[-0.5,-0.3,0.5], "intensity":0.35},
    "rim_light": {"dir":[0.0,-0.2,-1.0], "intensity":0.9},
    "ambient": AMBIENT, "spec_power": SPEC_P, "spec_strength": SPEC_S,
    "panel_groove_depth": 0.30, "panel_line_count": 26,
    "hex_scale_px": 12, "hex_strength": 0.04,
    "necklace_segments": nk_segs, "necklace_y": nk_cy,
    "eye_y": 0.127, "ear_height_ratio": 0.040,
    "ao_strength": 0.4, "rim_glow_strength": 0.10,
    "bloom_sigma": 18, "bloom_strength": 0.12,
    "grain_sigma": 0.006, "vignette_strength": 0.22,
    "muscle_bumps": 16, "total_params": 35,
}

json_path = os.path.join(out_dir, 'black_panther_v3_params.json')
with open(json_path, 'w') as f:
    json.dump(params, f, indent=2)

# HTML with embedded image
print("Generating HTML ...")
with open(png_path, 'rb') as f:
    b64 = base64.b64encode(f.read()).decode()

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Black Panther MCU Render v3</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:#0a0812; color:#e0e0e0; font-family:'Segoe UI',sans-serif;
        display:flex; min-height:100vh; }}
.render {{ flex:1; display:flex; align-items:center; justify-content:center;
           background:radial-gradient(ellipse at 50% 40%, #14101e 0%, #050308 70%);
           padding:20px; }}
.render img {{ max-height:92vh; max-width:100%; border:1px solid #252035;
              border-radius:4px; box-shadow: 0 0 60px rgba(100,60,200,0.15); }}
.panel {{ width:360px; background:#0e0b16; border-left:1px solid #1a1528;
          overflow-y:auto; padding:20px; }}
.panel h2 {{ color:#b490ff; font-size:16px; margin:16px 0 8px; text-transform:uppercase;
             letter-spacing:1px; border-bottom:1px solid #1a1528; padding-bottom:4px; }}
.panel h2:first-child {{ margin-top:0; }}
.row {{ display:flex; justify-content:space-between; padding:3px 0;
        font-size:12px; border-bottom:1px solid #0c0a14; }}
.row .k {{ color:#8070a0; }} .row .v {{ color:#d0c8e0; font-family:monospace; }}
.swatch {{ display:inline-block; width:14px; height:14px; border-radius:2px;
           vertical-align:middle; margin-right:4px; border:1px solid #333; }}
</style>
</head>
<body>
<div class="render">
  <img src="data:image/png;base64,{b64}" alt="Black Panther v3">
</div>
<div class="panel">
  <h2>Render Info</h2>
  <div class="row"><span class="k">Resolution</span><span class="v">{W}×{H}</span></div>
  <div class="row"><span class="k">Render Time</span><span class="v">{params['render_time_s']}s</span></div>
  <div class="row"><span class="k">Body Profile Points</span><span class="v">{len(BODY)}</span></div>
  <div class="row"><span class="k">Muscle Bumps</span><span class="v">16</span></div>
  <div class="row"><span class="k">Panel Lines</span><span class="v">26</span></div>

  <h2>Colors (RGB)</h2>
  <div class="row"><span class="k"><span class="swatch" style="background:rgb(31,30,26)"></span>Suit Base</span><span class="v">[31, 30, 26]</span></div>
  <div class="row"><span class="k"><span class="swatch" style="background:rgb(54,50,47)"></span>Suit Highlight</span><span class="v">[54, 50, 47]</span></div>
  <div class="row"><span class="k"><span class="swatch" style="background:rgb(60,30,70)"></span>Purple Tint</span><span class="v">[60, 30, 70]</span></div>
  <div class="row"><span class="k"><span class="swatch" style="background:rgb(200,200,210)"></span>Silver</span><span class="v">[200, 200, 210]</span></div>
  <div class="row"><span class="k"><span class="swatch" style="background:rgb(220,225,235)"></span>Eye Glow</span><span class="v">[220, 225, 235]</span></div>
  <div class="row"><span class="k"><span class="swatch" style="background:rgb(190,195,205)"></span>Necklace</span><span class="v">[190, 195, 205]</span></div>
  <div class="row"><span class="k"><span class="swatch" style="background:rgb(8,6,12)"></span>Background</span><span class="v">[8, 6, 12]</span></div>

  <h2>Lighting</h2>
  <div class="row"><span class="k">Key Dir</span><span class="v">[0.4, -0.6, 0.7]</span></div>
  <div class="row"><span class="k">Key Intensity</span><span class="v">1.3</span></div>
  <div class="row"><span class="k">Fill Dir</span><span class="v">[-0.5, -0.3, 0.5]</span></div>
  <div class="row"><span class="k">Fill Intensity</span><span class="v">0.35</span></div>
  <div class="row"><span class="k">Rim Dir</span><span class="v">[0.0, -0.2, -1.0]</span></div>
  <div class="row"><span class="k">Rim Intensity</span><span class="v">0.9</span></div>
  <div class="row"><span class="k">Ambient</span><span class="v">{AMBIENT}</span></div>
  <div class="row"><span class="k">Spec Power</span><span class="v">{SPEC_P}</span></div>
  <div class="row"><span class="k">Spec Strength</span><span class="v">{SPEC_S}</span></div>

  <h2>Surface Detail</h2>
  <div class="row"><span class="k">Panel Groove Depth</span><span class="v">0.30</span></div>
  <div class="row"><span class="k">Hex Scale</span><span class="v">12 px</span></div>
  <div class="row"><span class="k">Hex Strength</span><span class="v">0.04</span></div>
  <div class="row"><span class="k">Necklace Segments</span><span class="v">{nk_segs}</span></div>
  <div class="row"><span class="k">Necklace Y</span><span class="v">{nk_cy}</span></div>

  <h2>Post-Processing</h2>
  <div class="row"><span class="k">AO Strength</span><span class="v">0.4</span></div>
  <div class="row"><span class="k">Rim Glow</span><span class="v">0.10</span></div>
  <div class="row"><span class="k">Bloom σ</span><span class="v">18 px</span></div>
  <div class="row"><span class="k">Bloom Strength</span><span class="v">0.12</span></div>
  <div class="row"><span class="k">Grain σ</span><span class="v">0.006</span></div>
  <div class="row"><span class="k">Vignette</span><span class="v">0.22</span></div>
</div>
</body>
</html>"""

html_path = os.path.join(out_dir, 'black_panther_v3.html')
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html)

print(f"HTML: {html_path}")
print("All done!")
