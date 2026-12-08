"""
Black Panther MCU Render v3 — Connected Cross-Section Body Model
================================================================
Completely new approach: body defined by smooth connected cross-sections
(NOT separate ellipsoids). Produces a single unified human silhouette.

Rendering pipeline:
  1. Body mask from interpolated cross-sections
  2. Height map (cylindrical depth + muscle modulation)
  3. Surface normals via Sobel gradients
  4. Multi-light Phong shading (key + fill + rim)
  5. Panel line grooves (MCU geometric pattern)
  6. Helmet details (ears, eye slits, forehead V)
  7. Necklace (chrome collar)
  8. Post-processing (rim light, AO, bloom, vignette)

All color values derived from reference image pixel analysis:
  Suit median BGR: [26, 30, 31]
  Suit p75 BGR: [47, 40, 39]
  Bright (necklace) BGR: [185, 195, 200]
"""

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.interpolate import interp1d
import json
import base64
import os
import time

t0 = time.time()

# ============================================================
# GLOBAL PARAMETERS
# ============================================================
W, H = 1200, 1600
IMG = np.zeros((H, W, 3), dtype=np.float64)
CENTER_X = 0.50  # Body center (normalized)

# Reference-derived colors (BGR → RGB float [0,1])
SUIT_BASE_RGB = np.array([31, 30, 26]) / 255.0        # Very dark charcoal
SUIT_HIGHLIGHT_RGB = np.array([54, 50, 47]) / 255.0   # Lighter areas
SUIT_SHADOW_RGB = np.array([12, 10, 8]) / 255.0       # Deep shadow
PURPLE_TINT_RGB = np.array([60, 30, 70]) / 255.0      # Vibranium purple
SILVER_RGB = np.array([200, 200, 210]) / 255.0        # Chrome/silver
EYE_GLOW_RGB = np.array([220, 225, 235]) / 255.0      # Eye slit glow
NECKLACE_RGB = np.array([190, 195, 205]) / 255.0      # Necklace chrome
BG_COLOR_RGB = np.array([8, 6, 12]) / 255.0           # Dark background

# Lighting setup
KEY_LIGHT_DIR = np.array([0.4, -0.6, 0.7])            # Top-right-front
KEY_LIGHT_DIR /= np.linalg.norm(KEY_LIGHT_DIR)
KEY_LIGHT_INTENSITY = 1.2
KEY_LIGHT_COLOR = np.array([1.0, 0.98, 0.95])

FILL_LIGHT_DIR = np.array([-0.5, -0.3, 0.5])          # Left-front (softer)
FILL_LIGHT_DIR /= np.linalg.norm(FILL_LIGHT_DIR)
FILL_LIGHT_INTENSITY = 0.35
FILL_LIGHT_COLOR = np.array([0.7, 0.75, 1.0])         # Slightly blue

RIM_LIGHT_DIR = np.array([0.0, -0.2, -1.0])           # Behind
RIM_LIGHT_DIR /= np.linalg.norm(RIM_LIGHT_DIR)
RIM_LIGHT_INTENSITY = 0.8
RIM_LIGHT_COLOR = np.array([0.6, 0.5, 0.9])           # Purple rim

VIEW_DIR = np.array([0.0, 0.0, 1.0])                  # Camera looks at +Z

AMBIENT = 0.08
SPECULAR_POWER = 64
SPECULAR_STRENGTH = 0.4

# ============================================================
# BODY CROSS-SECTION PROFILE
# ============================================================
# Each entry: (y_normalized, left_x_normalized, right_x_normalized)
# y=0 is top of canvas, y=1 is bottom
# x=0 is left edge, x=1 is right edge
# Designed for bust shot: head → torso with arms partially visible

BODY_PROFILE = [
    # === CAT EARS (left ear) ===
    # Left ear tip
    # === SKULL TOP ===
    (0.025, 0.460, 0.540),   # Crown apex
    (0.035, 0.445, 0.555),   # Upper skull
    (0.050, 0.420, 0.580),   # Skull expanding
    (0.070, 0.400, 0.600),   # Forehead level
    (0.090, 0.390, 0.610),   # Temple level
    (0.110, 0.385, 0.615),   # Widest skull
    (0.130, 0.387, 0.613),   # Cheekbone
    (0.150, 0.393, 0.607),   # Mid face
    (0.170, 0.402, 0.598),   # Lower face
    (0.185, 0.412, 0.588),   # Jaw angle
    (0.200, 0.425, 0.575),   # Chin
    # === NECK ===
    (0.215, 0.432, 0.568),   # Upper neck
    (0.230, 0.428, 0.572),   # Mid neck
    (0.245, 0.420, 0.580),   # Lower neck (trap widens)
    # === NECKLACE ZONE ===
    (0.258, 0.405, 0.595),   # Necklace top
    (0.270, 0.390, 0.610),   # Necklace center
    (0.282, 0.370, 0.630),   # Necklace bottom / clavicles
    # === SHOULDER SLOPE ===
    (0.295, 0.330, 0.670),   # Trap/clavicle slope
    (0.310, 0.280, 0.720),   # Upper shoulder slope
    (0.325, 0.230, 0.770),   # Mid shoulder slope
    (0.340, 0.185, 0.815),   # Approaching full shoulders
    (0.355, 0.150, 0.850),   # Near shoulders
    # === DELTOIDS ===
    (0.370, 0.125, 0.875),   # Deltoid caps
    (0.385, 0.110, 0.890),   # Peak shoulder width
    (0.400, 0.100, 0.900),   # Outer deltoid
    # === UPPER ARMS + CHEST ===
    (0.420, 0.092, 0.908),   # Max width zone
    (0.445, 0.088, 0.912),   # Bicep / upper chest
    (0.470, 0.092, 0.908),   # Mid arm
    (0.495, 0.098, 0.902),   # Lower bicep
    # === MID TORSO ===
    (0.520, 0.108, 0.892),   # Pec line
    (0.550, 0.120, 0.880),   # Under-chest
    (0.580, 0.135, 0.865),   # Upper abdomen
    (0.610, 0.150, 0.850),   # Rib cage
    (0.640, 0.162, 0.838),   # Obliques
    # === WAIST ===
    (0.670, 0.170, 0.830),   # Waist
    (0.700, 0.175, 0.825),   # Lower waist
    (0.730, 0.178, 0.822),   # Hip start
    # === HIPS / LOWER ===
    (0.760, 0.180, 0.820),   # Hips
    (0.800, 0.183, 0.817),   # Upper thigh region
    (0.850, 0.185, 0.815),   # Mid thigh
    (0.900, 0.190, 0.810),   # Lower visible
    (0.950, 0.195, 0.805),   # Near bottom
    (1.000, 0.200, 0.800),   # Bottom edge (fade out)
]

# ============================================================
# PHASE 1: Create body mask from cross-sections
# ============================================================
print("Phase 1: Building connected body mask...")

profile_y = np.array([p[0] for p in BODY_PROFILE])
profile_left = np.array([p[1] for p in BODY_PROFILE])
profile_right = np.array([p[2] for p in BODY_PROFILE])

# Cubic interpolation for smooth edges
interp_left = interp1d(profile_y, profile_left, kind='cubic',
                       fill_value='extrapolate')
interp_right = interp1d(profile_y, profile_right, kind='cubic',
                        fill_value='extrapolate')

# Build the body mask and edge distance map
body_mask = np.zeros((H, W), dtype=np.float64)
edge_dist = np.zeros((H, W), dtype=np.float64)       # Distance from edge (0=edge, 1=center)
body_x_center = np.zeros(H, dtype=np.float64)         # Center x at each y
body_half_width = np.zeros(H, dtype=np.float64)        # Half-width at each y

ys_norm = np.arange(H) / H
left_edges = interp_left(ys_norm) * W
right_edges = interp_right(ys_norm) * W

for y in range(H):
    le = left_edges[y]
    re = right_edges[y]
    if re <= le:
        continue
    cx = (le + re) / 2.0
    hw = (re - le) / 2.0
    body_x_center[y] = cx
    body_half_width[y] = hw

    for x in range(max(0, int(le)), min(W, int(re) + 1)):
        # Distance from center, normalized to [0, 1] where 0=center, 1=edge
        dx = abs(x - cx) / hw if hw > 0 else 1.0
        if dx <= 1.0:
            # Smooth edge (anti-alias the boundary)
            if dx > 0.95:
                alpha = (1.0 - dx) / 0.05
            else:
                alpha = 1.0
            body_mask[y, x] = alpha
            edge_dist[y, x] = 1.0 - dx  # 1=center, 0=edge

# ============================================================
# CAT EARS — Added as separate geometry on top of the head
# ============================================================
print("Phase 1b: Adding cat ears...")

def add_ear(mask, cx, cy, ear_w, ear_h, tilt_deg=0):
    """Add a triangular cat ear to the mask."""
    # Ear is a triangle: base at (cx-ear_w, cy+ear_h) to (cx+ear_w, cy+ear_h)
    # tip at (cx + tilt_offset, cy)
    tilt = np.tan(np.radians(tilt_deg)) * ear_h
    pts = np.array([
        [cx + tilt, cy],                    # Tip
        [cx - ear_w * 0.8, cy + ear_h],     # Base left
        [cx + ear_w * 0.8, cy + ear_h],     # Base right
    ], dtype=np.float64)

    # Fill triangle in mask
    for y_px in range(max(0, int(cy)), min(H, int(cy + ear_h) + 1)):
        t = (y_px - cy) / ear_h if ear_h > 0 else 1.0
        t = np.clip(t, 0, 1)
        # Linearly interpolate width
        lx = cx + tilt * (1 - t) - ear_w * 0.8 * t
        rx = cx + tilt * (1 - t) + ear_w * 0.8 * t
        for x_px in range(max(0, int(lx)), min(W, int(rx) + 1)):
            mask[y_px, x_px] = max(mask[y_px, x_px], 1.0)
            # Also update edge_dist
            local_cx = (lx + rx) / 2
            local_hw = (rx - lx) / 2
            if local_hw > 0:
                dx = abs(x_px - local_cx) / local_hw
                edge_dist[y_px, x_px] = max(edge_dist[y_px, x_px], 1.0 - dx)

# Ear positions based on head width at top
head_top_y = int(0.025 * H)
head_cx = int(CENTER_X * W)
head_width_at_top = (0.555 - 0.445) * W  # At y=0.035

ear_h = int(0.035 * H)  # Ear height (~56px)
ear_w = int(0.035 * W)  # Ear width (~42px)

# Left ear
left_ear_cx = head_cx - int(head_width_at_top * 0.55)
left_ear_cy = head_top_y - ear_h + int(0.008 * H)
add_ear(body_mask, left_ear_cx, left_ear_cy, ear_w, ear_h, tilt_deg=-8)

# Right ear
right_ear_cx = head_cx + int(head_width_at_top * 0.55)
right_ear_cy = head_top_y - ear_h + int(0.008 * H)
add_ear(body_mask, right_ear_cx, right_ear_cy, ear_w, ear_h, tilt_deg=8)

# ============================================================
# PHASE 2: Height map (cylindrical + anatomical)
# ============================================================
print("Phase 2: Computing height map...")

# Base cylindrical depth: center is high, edges are low
# h(x) = sqrt(1 - ((x-cx)/hw)^2)  for an elliptical cross-section
height_map = np.zeros((H, W), dtype=np.float64)

for y in range(H):
    cx = body_x_center[y]
    hw = body_half_width[y]
    if hw < 1:
        continue
    for x in range(W):
        if body_mask[y, x] <= 0:
            continue
        dx = (x - cx) / hw
        # Elliptical cross-section depth
        r2 = dx * dx
        if r2 < 1.0:
            height_map[y, x] = np.sqrt(1.0 - r2) * 0.5  # Scale depth

# --- MUSCLE MODULATION ---
# Add subtle bumps for pectoral muscles, abs, deltoids
print("Phase 2b: Adding muscle definition...")

def add_muscle_bump(hmap, mask, cy_norm, cx_norm, ry_norm, rx_norm, strength=0.03):
    """Add a smooth Gaussian bump to the height map for muscle definition."""
    cy = int(cy_norm * H)
    cx_pix = int(cx_norm * W)
    ry = int(ry_norm * H)
    rx = int(rx_norm * W)
    for dy in range(-ry * 2, ry * 2 + 1):
        for dx in range(-rx * 2, rx * 2 + 1):
            py, px = cy + dy, cx_pix + dx
            if 0 <= py < H and 0 <= px < W and mask[py, px] > 0:
                gy = (dy / ry) ** 2
                gx = (dx / rx) ** 2
                g = np.exp(-2.0 * (gx + gy))
                hmap[py, px] += strength * g

# Left pectoral
add_muscle_bump(height_map, body_mask, 0.44, 0.42, 0.04, 0.06, 0.025)
# Right pectoral
add_muscle_bump(height_map, body_mask, 0.44, 0.58, 0.04, 0.06, 0.025)
# Left deltoid
add_muscle_bump(height_map, body_mask, 0.38, 0.15, 0.03, 0.045, 0.02)
# Right deltoid
add_muscle_bump(height_map, body_mask, 0.38, 0.85, 0.03, 0.045, 0.02)
# Sternum groove (negative bump for chest center line)
add_muscle_bump(height_map, body_mask, 0.46, 0.50, 0.06, 0.01, -0.015)
# Upper abs
add_muscle_bump(height_map, body_mask, 0.56, 0.47, 0.02, 0.03, 0.012)
add_muscle_bump(height_map, body_mask, 0.56, 0.53, 0.02, 0.03, 0.012)
# Mid abs
add_muscle_bump(height_map, body_mask, 0.61, 0.47, 0.02, 0.03, 0.010)
add_muscle_bump(height_map, body_mask, 0.61, 0.53, 0.02, 0.03, 0.010)
# Lower abs
add_muscle_bump(height_map, body_mask, 0.66, 0.47, 0.02, 0.03, 0.008)
add_muscle_bump(height_map, body_mask, 0.66, 0.53, 0.02, 0.03, 0.008)
# Trap muscles
add_muscle_bump(height_map, body_mask, 0.26, 0.44, 0.03, 0.04, 0.018)
add_muscle_bump(height_map, body_mask, 0.26, 0.56, 0.03, 0.04, 0.018)
# Biceps
add_muscle_bump(height_map, body_mask, 0.45, 0.12, 0.03, 0.03, 0.015)
add_muscle_bump(height_map, body_mask, 0.45, 0.88, 0.03, 0.03, 0.015)

# Smooth the height map
height_map = gaussian_filter(height_map, sigma=3.0)

# ============================================================
# PHASE 3: Surface normals via Sobel
# ============================================================
print("Phase 3: Computing surface normals...")

# Scale height map for normal computation
hmap_scaled = height_map * 300.0  # Z-scale factor

# Sobel gradients
dhdx = cv2.Sobel(hmap_scaled, cv2.CV_64F, 1, 0, ksize=5)
dhdy = cv2.Sobel(hmap_scaled, cv2.CV_64F, 0, 1, ksize=5)

# Normal vectors: n = normalize(-dh/dx, -dh/dy, 1)
normals = np.zeros((H, W, 3), dtype=np.float64)
normals[:, :, 0] = -dhdx
normals[:, :, 1] = -dhdy
normals[:, :, 2] = 1.0

# Normalize
norm_len = np.sqrt(np.sum(normals ** 2, axis=2, keepdims=True))
norm_len = np.maximum(norm_len, 1e-8)
normals /= norm_len

# ============================================================
# PHASE 4: Phong shading
# ============================================================
print("Phase 4: Phong shading (3-light setup)...")

def phong_light(normals, light_dir, view_dir, light_color, intensity,
                spec_power, spec_strength):
    """Compute diffuse + specular for a single light."""
    # Diffuse: max(0, N·L)
    NdotL = np.sum(normals * light_dir, axis=2)
    NdotL = np.clip(NdotL, 0.0, 1.0)
    diffuse = NdotL[:, :, np.newaxis] * light_color * intensity

    # Specular: (R·V)^p
    # R = 2(N·L)N - L
    R = 2.0 * NdotL[:, :, np.newaxis] * normals - light_dir
    R_norm = np.sqrt(np.sum(R ** 2, axis=2, keepdims=True))
    R /= np.maximum(R_norm, 1e-8)
    RdotV = np.sum(R * view_dir, axis=2)
    RdotV = np.clip(RdotV, 0.0, 1.0)
    spec = (RdotV ** spec_power)[:, :, np.newaxis] * light_color * spec_strength * intensity

    return diffuse, spec

# Key light
diff_key, spec_key = phong_light(normals, KEY_LIGHT_DIR, VIEW_DIR,
                                  KEY_LIGHT_COLOR, KEY_LIGHT_INTENSITY,
                                  SPECULAR_POWER, SPECULAR_STRENGTH)

# Fill light
diff_fill, spec_fill = phong_light(normals, FILL_LIGHT_DIR, VIEW_DIR,
                                    FILL_LIGHT_COLOR, FILL_LIGHT_INTENSITY,
                                    SPECULAR_POWER, SPECULAR_STRENGTH * 0.3)

# Rim light
diff_rim, spec_rim = phong_light(normals, RIM_LIGHT_DIR, VIEW_DIR,
                                  RIM_LIGHT_COLOR, RIM_LIGHT_INTENSITY,
                                  32, SPECULAR_STRENGTH * 0.5)

# Combine lighting
total_light = AMBIENT + diff_key + diff_fill + diff_rim
total_spec = spec_key + spec_fill + spec_rim

# Apply to suit base color
suit_color = np.zeros((H, W, 3), dtype=np.float64)
for c in range(3):
    suit_color[:, :, c] = SUIT_BASE_RGB[c] * total_light[:, :, c] + total_spec[:, :, c]

# Add subtle purple tint in shadowed areas (Fresnel-like)
fresnel = (1.0 - edge_dist) ** 3  # Stronger at edges
for c in range(3):
    suit_color[:, :, c] += PURPLE_TINT_RGB[c] * fresnel * 0.15

# Clamp
suit_color = np.clip(suit_color, 0.0, 1.0)

# ============================================================
# PHASE 5: Panel line grooves (MCU geometric pattern)
# ============================================================
print("Phase 5: Carving panel line grooves...")

panel_mask = np.zeros((H, W), dtype=np.float64)

def draw_line_on_mask(mask, x1, y1, x2, y2, thickness=2.0):
    """Draw an anti-aliased line on a float mask."""
    x1_px, y1_px = int(x1 * W), int(y1 * H)
    x2_px, y2_px = int(x2 * W), int(y2 * H)
    length = np.sqrt((x2_px - x1_px)**2 + (y2_px - y1_px)**2)
    if length < 1:
        return
    steps = int(length * 2)
    for i in range(steps + 1):
        t = i / steps
        px = x1_px + t * (x2_px - x1_px)
        py = y1_px + t * (y2_px - y1_px)
        for dy in range(int(-thickness - 1), int(thickness + 2)):
            for dx in range(int(-thickness - 1), int(thickness + 2)):
                ix, iy = int(px + dx), int(py + dy)
                if 0 <= iy < H and 0 <= ix < W:
                    dist = np.sqrt(dx**2 + dy**2)
                    if dist <= thickness:
                        val = 1.0 - (dist / thickness) ** 2
                        mask[iy, ix] = max(mask[iy, ix], val)

def draw_curve_on_mask(mask, points, thickness=1.5):
    """Draw a polyline through normalized points."""
    for i in range(len(points) - 1):
        draw_line_on_mask(mask, points[i][0], points[i][1],
                          points[i+1][0], points[i+1][1], thickness)

# --- HELMET panel lines ---
# Forehead V-shape
draw_curve_on_mask(panel_mask, [
    (0.50, 0.05), (0.44, 0.10), (0.42, 0.13)
], 1.5)
draw_curve_on_mask(panel_mask, [
    (0.50, 0.05), (0.56, 0.10), (0.58, 0.13)
], 1.5)

# Helmet center line (subtle)
draw_curve_on_mask(panel_mask, [
    (0.50, 0.03), (0.50, 0.08)
], 1.0)

# Side helmet lines (temple to jaw)
draw_curve_on_mask(panel_mask, [
    (0.39, 0.07), (0.39, 0.12), (0.41, 0.17), (0.43, 0.20)
], 1.2)
draw_curve_on_mask(panel_mask, [
    (0.61, 0.07), (0.61, 0.12), (0.59, 0.17), (0.57, 0.20)
], 1.2)

# Jaw line
draw_curve_on_mask(panel_mask, [
    (0.42, 0.18), (0.45, 0.195), (0.50, 0.20), (0.55, 0.195), (0.58, 0.18)
], 1.0)

# --- CHEST panel lines (V-pattern from center) ---
# Central V from necklace down
draw_curve_on_mask(panel_mask, [
    (0.50, 0.30), (0.43, 0.40), (0.38, 0.50), (0.35, 0.58)
], 1.3)
draw_curve_on_mask(panel_mask, [
    (0.50, 0.30), (0.57, 0.40), (0.62, 0.50), (0.65, 0.58)
], 1.3)

# Outer chest lines
draw_curve_on_mask(panel_mask, [
    (0.50, 0.30), (0.38, 0.35), (0.28, 0.38), (0.20, 0.40)
], 1.2)
draw_curve_on_mask(panel_mask, [
    (0.50, 0.30), (0.62, 0.35), (0.72, 0.38), (0.80, 0.40)
], 1.2)

# Under-pec lines
draw_curve_on_mask(panel_mask, [
    (0.35, 0.52), (0.42, 0.50), (0.48, 0.49)
], 1.0)
draw_curve_on_mask(panel_mask, [
    (0.65, 0.52), (0.58, 0.50), (0.52, 0.49)
], 1.0)

# Shoulder lines
draw_curve_on_mask(panel_mask, [
    (0.30, 0.32), (0.22, 0.36), (0.15, 0.38)
], 1.0)
draw_curve_on_mask(panel_mask, [
    (0.70, 0.32), (0.78, 0.36), (0.85, 0.38)
], 1.0)

# Deltoid curve
draw_curve_on_mask(panel_mask, [
    (0.18, 0.35), (0.14, 0.38), (0.12, 0.42), (0.13, 0.46)
], 1.0)
draw_curve_on_mask(panel_mask, [
    (0.82, 0.35), (0.86, 0.38), (0.88, 0.42), (0.87, 0.46)
], 1.0)

# Abdominal horizontal lines
for y_n in [0.56, 0.61, 0.66]:
    draw_curve_on_mask(panel_mask, [
        (0.42, y_n), (0.50, y_n - 0.005), (0.58, y_n)
    ], 0.8)

# Oblique lines
draw_curve_on_mask(panel_mask, [
    (0.35, 0.55), (0.30, 0.60), (0.28, 0.65)
], 0.8)
draw_curve_on_mask(panel_mask, [
    (0.65, 0.55), (0.70, 0.60), (0.72, 0.65)
], 0.8)

# Side seam lines
draw_curve_on_mask(panel_mask, [
    (0.15, 0.40), (0.17, 0.50), (0.19, 0.60), (0.21, 0.70)
], 0.8)
draw_curve_on_mask(panel_mask, [
    (0.85, 0.40), (0.83, 0.50), (0.81, 0.60), (0.79, 0.70)
], 0.8)

# Smooth and apply panel grooves
panel_mask = gaussian_filter(panel_mask, sigma=1.0)
panel_mask *= body_mask  # Only inside body

# Darken suit where panel lines are
groove_depth = 0.35
for c in range(3):
    suit_color[:, :, c] *= (1.0 - panel_mask * groove_depth)

# ============================================================
# PHASE 6: Helmet eye slits
# ============================================================
print("Phase 6: Rendering helmet details...")

eye_mask = np.zeros((H, W), dtype=np.float64)

def draw_eye_slit(mask, cx_norm, cy_norm, width_norm, height_norm, angle_deg=0):
    """Draw an almond-shaped eye slit."""
    cx = int(cx_norm * W)
    cy = int(cy_norm * H)
    w = int(width_norm * W)
    h = int(height_norm * H)
    angle = np.radians(angle_deg)

    for dy in range(-h * 2, h * 2 + 1):
        for dx in range(-w * 2, w * 2 + 1):
            # Rotate
            rx = dx * np.cos(angle) + dy * np.sin(angle)
            ry = -dx * np.sin(angle) + dy * np.cos(angle)
            # Almond shape: (x/w)^2 + (y/h)^2 <= 1 with pointy ends
            ex = (rx / w) ** 2
            ey = (ry / h) ** 2
            val = ex + ey
            if val <= 1.0:
                px, py = cx + dx, cy + dy
                if 0 <= py < H and 0 <= px < W:
                    # Sharper at edges (almond shape)
                    intensity = (1.0 - val) ** 0.5
                    mask[py, px] = max(mask[py, px], intensity)

# Left eye - slightly angled up toward outside
draw_eye_slit(eye_mask, 0.44, 0.125, 0.028, 0.008, angle_deg=8)
# Right eye
draw_eye_slit(eye_mask, 0.56, 0.125, 0.028, 0.008, angle_deg=-8)

# Apply eye glow
eye_mask_smooth = gaussian_filter(eye_mask, sigma=1.5)
for c in range(3):
    suit_color[:, :, c] = suit_color[:, :, c] * (1.0 - eye_mask_smooth) + \
                           EYE_GLOW_RGB[c] * eye_mask_smooth

# Eye glow bloom
eye_bloom = gaussian_filter(eye_mask, sigma=8.0) * 0.3
for c in range(3):
    suit_color[:, :, c] += EYE_GLOW_RGB[c] * eye_bloom * 0.5

# ============================================================
# PHASE 7: Necklace (vibranium collar)
# ============================================================
print("Phase 7: Rendering necklace...")

necklace_mask = np.zeros((H, W), dtype=np.float64)

# Necklace is a curved band at the base of the neck
necklace_cy = 0.265  # Y center of necklace
necklace_thickness = 0.012  # Vertical thickness
necklace_segments = 24  # Number of triangular segments

for y_px in range(H):
    y_n = y_px / H
    dy = abs(y_n - necklace_cy) / necklace_thickness
    if dy > 1.0:
        continue

    # Band intensity (falloff at edges)
    band_val = (1.0 - dy ** 2) ** 0.5

    # Get body width at this y
    le = interp_left(y_n)
    re = interp_right(y_n)
    cx = (le + re) / 2.0
    hw = (re - le) / 2.0

    if hw < 0.01:
        continue

    for x_px in range(W):
        x_n = x_px / W
        if body_mask[y_px, x_px] <= 0:
            continue

        # Is this pixel within the necklace arc?
        dx = (x_n - cx) / (hw * 1.15)  # Necklace extends slightly beyond neck
        if abs(dx) > 1.0:
            continue

        # Triangular segment pattern
        angle = np.arctan2(y_n - necklace_cy, x_n - cx)
        segment_angle = (angle * necklace_segments / np.pi) % 1.0
        # Create triangular tooth pattern
        tooth = 1.0 - abs(segment_angle - 0.5) * 2.0
        tooth = tooth ** 0.3  # Sharpen

        # Height varies (lower in center, higher at sides)
        curve = 1.0 - dx ** 2
        val = band_val * tooth * curve

        necklace_mask[y_px, x_px] = max(necklace_mask[y_px, x_px], val)

# Necklace has its own specular highlight
necklace_smooth = gaussian_filter(necklace_mask, sigma=1.0)

# Chrome-like necklace rendering
for c in range(3):
    # Replace suit color with necklace color where necklace is
    blend = necklace_smooth * 0.9
    suit_color[:, :, c] = suit_color[:, :, c] * (1.0 - blend) + \
                           NECKLACE_RGB[c] * blend

# Add highlight on necklace (simulated reflective chrome)
necklace_highlight = gaussian_filter(necklace_mask, sigma=3.0)
# Bright specular on upper part of necklace
for y_px in range(H):
    y_n = y_px / H
    if abs(y_n - necklace_cy) < necklace_thickness * 0.5:
        for x_px in range(W):
            if necklace_mask[y_px, x_px] > 0.3:
                # Add specular via N·L from normals
                spec = max(0, normals[y_px, x_px, 2]) ** 8 * 0.5
                for c2 in range(3):
                    suit_color[y_px, x_px, c2] = min(1.0,
                        suit_color[y_px, x_px, c2] + spec * SILVER_RGB[c2])

# ============================================================
# PHASE 8: Hex micro-texture (very subtle)
# ============================================================
print("Phase 8: Adding micro-texture...")

hex_scale = 12  # pixels per hex cell
tex = np.zeros((H, W), dtype=np.float64)

# Create hex grid pattern
sqrt3 = np.sqrt(3)
for y_px in range(H):
    for x_px in range(W):
        if body_mask[y_px, x_px] <= 0:
            continue
        # Hex coordinates
        q = (2.0/3.0 * x_px) / hex_scale
        r = (-1.0/3.0 * x_px + sqrt3/3.0 * y_px) / hex_scale

        # Round to nearest hex
        rq = round(q)
        rr = round(r)
        rs = round(-q - r)
        # Fix rounding
        dq = abs(rq - q)
        dr = abs(rr - r)
        ds = abs(rs - (-q - r))
        if dq > dr and dq > ds:
            rq = -rr - rs
        elif dr > ds:
            rr = -rq - rs

        # Distance to hex center
        hcx = hex_scale * (3.0/2.0 * rq)
        hcy = hex_scale * (sqrt3 * (rr + rq / 2.0))
        dist = np.sqrt((x_px - hcx)**2 + (y_px - hcy)**2) / hex_scale
        # Edge of hex → slight darkening
        if dist > 0.35:
            tex[y_px, x_px] = (dist - 0.35) / 0.65
        else:
            tex[y_px, x_px] = 0.0

# Very subtle texture application
tex *= body_mask
tex_strength = 0.04  # Very subtle!
for c in range(3):
    suit_color[:, :, c] *= (1.0 - tex * tex_strength)

# ============================================================
# PHASE 9: Post-processing
# ============================================================
print("Phase 9: Post-processing...")

# --- 9a: Ambient Occlusion (darken near edges) ---
ao = edge_dist.copy()
ao = gaussian_filter(ao, sigma=5.0)
ao = ao ** 0.5  # Gamma to brighten center more
ao_strength = 0.4
for c in range(3):
    suit_color[:, :, c] *= (1.0 - ao_strength + ao_strength * ao)

# --- 9b: Rim light (purple edge glow) ---
rim_mask = (1.0 - edge_dist) ** 4 * body_mask
rim_mask = gaussian_filter(rim_mask, sigma=3.0)
rim_strength = 0.12
for c in range(3):
    suit_color[:, :, c] += RIM_LIGHT_COLOR[c] * rim_mask * rim_strength

# --- 9c: Background ---
bg_layer = np.zeros_like(IMG)
# Radial gradient background
for y_px in range(H):
    for x_px in range(W):
        dy = (y_px / H - 0.4)
        dx = (x_px / W - 0.5)
        r = np.sqrt(dx**2 + dy**2)
        intensity = max(0, 1.0 - r * 1.2)
        for c in range(3):
            bg_layer[y_px, x_px, c] = BG_COLOR_RGB[c] * (0.3 + 0.7 * intensity)

# --- 9d: Compose final image ---
for c in range(3):
    IMG[:, :, c] = bg_layer[:, :, c] * (1.0 - body_mask) + \
                   suit_color[:, :, c] * body_mask

# --- 9e: Bloom around bright areas (eyes, necklace) ---
bright = np.max(IMG, axis=2)
bloom_mask = np.clip((bright - 0.5) * 2.0, 0.0, 1.0)
bloom = gaussian_filter(bloom_mask, sigma=15.0) * 0.15
for c in range(3):
    IMG[:, :, c] = np.clip(IMG[:, :, c] + bloom * 0.5, 0, 1)

# --- 9f: Vignette ---
vy, vx = np.mgrid[0:H, 0:W].astype(np.float64)
vy = (vy / H - 0.5) * 2
vx = (vx / W - 0.5) * 2
vignette = 1.0 - (vx**2 + vy**2) * 0.25
vignette = np.clip(vignette, 0.3, 1.0)
for c in range(3):
    IMG[:, :, c] *= vignette

# --- 9g: Film grain (subtle) ---
grain = np.random.normal(0, 0.008, (H, W))
for c in range(3):
    IMG[:, :, c] = np.clip(IMG[:, :, c] + grain, 0, 1)

# Final clamp
IMG = np.clip(IMG, 0.0, 1.0)

# ============================================================
# EXPORT
# ============================================================
print("Exporting...")

# Convert to uint8 BGR for OpenCV
img_uint8 = (IMG * 255).astype(np.uint8)
img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR)

output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'black_panther_v3.png')
cv2.imwrite(output_path, img_bgr)

t1 = time.time()
print(f"\nRender complete in {t1-t0:.1f}s")
print(f"Output: {output_path}")
print(f"Size: {W}x{H} pixels")

# ============================================================
# PARAMETER EXPORT (for HTML display)
# ============================================================
params = {
    "resolution": f"{W}x{H}",
    "render_time_s": round(t1-t0, 1),
    "suit_base_rgb": [31, 30, 26],
    "suit_highlight_rgb": [54, 50, 47],
    "suit_shadow_rgb": [12, 10, 8],
    "purple_tint_rgb": [60, 30, 70],
    "silver_rgb": [200, 200, 210],
    "eye_glow_rgb": [220, 225, 235],
    "necklace_rgb": [190, 195, 205],
    "bg_color_rgb": [8, 6, 12],
    "key_light_dir": [0.4, -0.6, 0.7],
    "key_light_intensity": KEY_LIGHT_INTENSITY,
    "fill_light_dir": [-0.5, -0.3, 0.5],
    "fill_light_intensity": FILL_LIGHT_INTENSITY,
    "rim_light_dir": [0.0, -0.2, -1.0],
    "rim_light_intensity": RIM_LIGHT_INTENSITY,
    "ambient": AMBIENT,
    "specular_power": SPECULAR_POWER,
    "specular_strength": SPECULAR_STRENGTH,
    "panel_groove_depth": groove_depth,
    "hex_texture_scale_px": hex_scale,
    "hex_texture_strength": tex_strength,
    "ao_strength": ao_strength,
    "rim_glow_strength": rim_strength,
    "bloom_radius_px": 15,
    "bloom_strength": 0.15,
    "film_grain_sigma": 0.008,
    "body_profile_points": len(BODY_PROFILE),
    "muscle_bumps": 14,
    "panel_line_count": 22,
    "necklace_segments": necklace_segments,
    "necklace_y_position": necklace_cy,
    "eye_slit_y_position": 0.125,
    "ear_height_ratio": 0.035,
}

params_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'black_panther_v3_params.json')
with open(params_path, 'w') as f:
    json.dump(params, f, indent=2)

print(f"Parameters: {params_path}")
print(f"Total parameters: {len(params)}")
