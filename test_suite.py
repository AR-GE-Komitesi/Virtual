"""Kapsamlı bileşen testi — tek seferlik çalıştır."""
import sys
import cv2
import numpy as np

print("=" * 50)
print("VIBRANIUM NANO-PROTOCOL — TEST SUITE")
print("=" * 50)

# TEST 1: MediaPipe import
try:
    import mediapipe as mp
    print(f"[OK] MediaPipe {mp.__version__}")
    assert hasattr(mp, 'solutions'), "solutions modulu yok!"
    print("[OK] mp.solutions mevcut")
except Exception as e:
    print(f"[FAIL] MediaPipe: {e}")
    sys.exit(1)

# TEST 2: Kamera
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
cap.release()
if ret:
    print(f"[OK] Kamera: {frame.shape[1]}x{frame.shape[0]}")
else:
    print("[WARN] Kamera acilamadi — sentetik frame kullaniliyor")
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

# TEST 3: Pose Detection
try:
    mp_pose = mp.solutions.pose
    with mp_pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        if results.pose_landmarks:
            n = len(results.pose_landmarks.landmark)
            print(f"[OK] Pose: {n} landmark algilandi")
        else:
            print("[WARN] Pose: Kisi algilanamadi (kamera onunde durun)")
except Exception as e:
    print(f"[FAIL] Pose: {e}")

# TEST 4: Segmentation
try:
    mp_seg = mp.solutions.selfie_segmentation
    with mp_seg.SelfieSegmentation(model_selection=1) as seg:
        results = seg.process(rgb)
        if results.segmentation_mask is not None:
            sh = results.segmentation_mask.shape
            print(f"[OK] Segmentation: mask {sh}")
        else:
            print("[WARN] Segmentation: Maske alinamadi")
except Exception as e:
    print(f"[FAIL] Segmentation: {e}")

# TEST 5: Gesture detection
try:
    from gesture import WakandaDetector, GestureToggle
    wd = WakandaDetector()
    gt = GestureToggle()
    print("[OK] Gesture modulu")
except Exception as e:
    print(f"[FAIL] Gesture: {e}")

# TEST 6: Particle System
try:
    from particle_system import ParticleSystem
    ps = ParticleSystem(100)
    origin = np.array([300.0, 200.0], dtype=np.float32)
    targets = np.random.rand(20, 2).astype(np.float32) * 400
    ps.spawn(10, origin, targets, origin)
    ps.update(0.016)
    rd = ps.get_render_data()
    active = ps.active_count
    print(f"[OK] Particles: {active} aktif, render data OK")
except Exception as e:
    print(f"[FAIL] Particles: {e}")

# TEST 7: Reservoir
try:
    from reservoir import NanoReservoir
    rv = NanoReservoir(center=(170, 200))
    rv.update(0.016, False, 0.0)
    panel = np.zeros((480, 340, 3), dtype=np.uint8)
    rv.draw(panel)
    print("[OK] Reservoir cizimi")
except Exception as e:
    print(f"[FAIL] Reservoir: {e}")

# TEST 8: Armor Renderer
try:
    from armor_renderer import ArmorRenderer
    ar = ArmorRenderer()
    ar.update(0.016, True, settled_ratio=0.5)
    print(f"[OK] ArmorRenderer: coverage={ar.coverage:.3f}")
except Exception as e:
    print(f"[FAIL] ArmorRenderer: {e}")

# TEST 8b: SuitMaterial
try:
    from suit_material import SuitMaterial
    sm = SuitMaterial()
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    dummy_mask = np.zeros((480, 640), dtype=np.uint8)
    dummy_mask[100:400, 200:440] = 255
    tex = sm.create_texture(dummy_frame, dummy_mask)
    assert tex.shape == (480, 640, 3), f"Beklenmeyen boyut: {tex.shape}"
    assert tex.dtype == np.uint8, f"Beklenmeyen tip: {tex.dtype}"
    print(f"[OK] SuitMaterial: texture {tex.shape}")
except Exception as e:
    print(f"[FAIL] SuitMaterial: {e}")

# TEST 8c: PanelSystem
try:
    from panel_system import PanelSystem
    ps2 = PanelSystem()
    dummy_lm = np.zeros((33, 4), dtype=np.float32)
    dummy_lm[:, 3] = 0.9  # visibility
    dummy_lm[11] = [200, 150, 0, 0.9]  # left shoulder
    dummy_lm[12] = [400, 150, 0, 0.9]  # right shoulder
    dummy_lm[23] = [220, 350, 0, 0.9]  # left hip
    dummy_lm[24] = [380, 350, 0, 0.9]  # right hip
    dummy_lm[13] = [140, 250, 0, 0.9]  # left elbow
    dummy_lm[14] = [460, 250, 0, 0.9]  # right elbow
    dummy_lm[15] = [120, 340, 0, 0.9]  # left wrist
    dummy_lm[16] = [480, 340, 0, 0.9]  # right wrist
    ps2.update(dummy_lm, 480, 640)
    layer = np.zeros((480, 640, 3), dtype=np.uint8)
    ps2.render_passive(layer)
    ps2.render_active(layer, pulse=0.8)
    print(f"[OK] PanelSystem: {len(ps2._lines_cache)} panel cizgisi")
except Exception as e:
    print(f"[FAIL] PanelSystem: {e}")

# TEST 8d: HelmetRenderer
try:
    from helmet_renderer import HelmetRenderer
    hr = HelmetRenderer()
    dummy_lm2 = np.zeros((33, 4), dtype=np.float32)
    dummy_lm2[:, 3] = 0.9
    dummy_lm2[0] = [320, 100, 0, 0.9]   # nose
    dummy_lm2[2] = [300, 90, 0, 0.9]    # left eye
    dummy_lm2[5] = [340, 90, 0, 0.9]    # right eye
    dummy_lm2[7] = [270, 95, 0, 0.9]    # left ear
    dummy_lm2[8] = [370, 95, 0, 0.9]    # right ear
    dummy_lm2[9] = [305, 115, 0, 0.9]   # mouth left
    dummy_lm2[10] = [335, 115, 0, 0.9]  # mouth right
    dummy_lm2[11] = [250, 180, 0, 0.9]  # left shoulder
    dummy_lm2[12] = [390, 180, 0, 0.9]  # right shoulder
    layer2 = np.zeros((480, 640, 3), dtype=np.uint8)
    hr.render(layer2, dummy_lm2, 480, 640, 0.95)
    print("[OK] HelmetRenderer: kask efektleri OK")
except Exception as e:
    print(f"[FAIL] HelmetRenderer: {e}")

# TEST 8e: NecklaceRenderer
try:
    from necklace_renderer import NecklaceRenderer
    nr = NecklaceRenderer()
    # Reuse dummy_lm2
    layer3 = np.zeros((480, 640, 3), dtype=np.uint8)
    nr.render(layer3, dummy_lm2, 480, 640)
    print("[OK] NecklaceRenderer: kolye OK")
except Exception as e:
    print(f"[FAIL] NecklaceRenderer: {e}")

# TEST 9: Renderer compositing
try:
    from renderer import Renderer
    rn = Renderer()
    rn.update_fps()
    cam = np.zeros((480, 640, 3), dtype=np.uint8)
    panel = np.zeros((480, 340, 3), dtype=np.uint8)
    canvas = rn.compose(cam, panel)
    print(f"[OK] Renderer: canvas {canvas.shape}")
except Exception as e:
    print(f"[FAIL] Renderer: {e}")

# TEST 10: Full pipeline (1 frame, no display)
try:
    from pose_detector import PoseDetector
    from body_segmentation import BodySegmentation
    
    pd = PoseDetector()
    bs = BodySegmentation()
    
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        frame = cv2.flip(frame, 1)
        pd.process(frame)
        bs.process(frame)
        print("[OK] Full pipeline: 1 frame islendi")
    
    pd.release()
    bs.release()
except Exception as e:
    print(f"[FAIL] Full pipeline: {e}")

print("=" * 50)
print("TESTLER TAMAMLANDI")
print("=" * 50)
