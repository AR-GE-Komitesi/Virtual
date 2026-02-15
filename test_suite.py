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
