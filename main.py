"""
Vibranium Nano-Protocol (VNP) — Ana Giriş Noktası
═══════════════════════════════════════════════════
T'Challa Black Panther nano-zırh interaktif VFX sistemi.

Kamera → Pose + Segmentation → Gesture → Particles → Armor → Render

Kontroller:
  F  : Tam ekran toggle
  D  : Debug overlay toggle
  R  : Manuel reset
  Q/ESC : Çıkış
"""

import sys
import time
import cv2
import numpy as np

import config as cfg
from pose_detector import PoseDetector
from body_segmentation import BodySegmentation
from gesture import WakandaDetector, GestureToggle
from particle_system import ParticleSystem
from reservoir import NanoReservoir
from armor_renderer import ArmorRenderer
from renderer import Renderer


def main():
    # ── Kamera ──────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("[HATA] Kamera açılamadı!")
        sys.exit(1)

    # Gerçek boyutları al
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[VNP] Kamera: {actual_w}x{actual_h}")

    # ── Modüller ────────────────────────────────────────────
    pose = PoseDetector()
    seg = BodySegmentation()
    wakanda = WakandaDetector()
    toggle = GestureToggle()
    particles = ParticleSystem()
    reservoir = NanoReservoir(
        center=(cfg.PANEL_WIDTH // 2, actual_h // 2 - 40),
        radius=cfg.RESERVOIR_RADIUS,
    )
    armor = ArmorRenderer()
    renderer = Renderer()

    # ── Durum değişkenleri ──────────────────────────────────
    fullscreen = False
    last_time = time.time()
    last_spawn_time = 0.0
    last_activity_time = time.time()
    armor_active = False
    gesture_detected = False
    frame_count = -1           # seg frame-skip sayacı (-1: ilk frame'de çalıştır)
    seg_skip = 2              # segmentasyonu kaç frame'de bir çalıştır
    # ── Pencere ─────────────────────────────────────────────
    cv2.namedWindow(cfg.WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(cfg.WINDOW_NAME, actual_w + cfg.PANEL_WIDTH, actual_h)

    print("[VNP] Vibranium Nano-Protocol başlatıldı.")
    print("[VNP] Wakanda Forever hareketi yaparak zırhı aktifleştirin!")

    # ═══════════════════════════════════════════════════════
    # ANA DÖNGÜ
    # ═══════════════════════════════════════════════════════
    while True:
        # ── Zaman ───────────────────────────────────────────
        now = time.time()
        dt = min(now - last_time, 0.1)  # max 100ms cap
        last_time = now

        # ── Frame yakala ────────────────────────────────────
        success, frame = cap.read()
        if not success:
            continue

        # Ayna efekti (kamera ters)
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        frame_count += 1

        # ── Pose algılama ───────────────────────────────────
        pose_visible = pose.process(frame)
        landmarks_px = None

        if pose_visible:
            last_activity_time = now
            landmarks_px = pose.get_all_landmarks_px(w, h)

        # ── Segmentasyon (frame-skip: her 2 frame'de bir) ────
        if frame_count % seg_skip == 0:
            smooth_mask = seg.process(frame)
        else:
            smooth_mask = seg.smooth_mask  # önceki frame'in maskesini kullan

        # ── Hareket algılama ────────────────────────────────
        gesture_detected = wakanda.detect(pose.landmarks)
        armor_active = toggle.update(gesture_detected, now)

        # ── State change tepkileri ──────────────────────────
        if toggle.state_changed:
            if armor_active:
                print("[VNP] >>> PROTOCOL INITIATED — Nano-zırh aktifleşiyor!")
            else:
                print("[VNP] >>> PROTOCOL DISENGAGED — Zırh geri çekiliyor.")
                particles.start_retreat(reservoir.get_spawn_position())

        # ── Stand modu devre dışı — uygulama sadece Wakanda
        # hareketi tekrarı veya Q/ESC ile kapanır ────────────

        # ── Parçacık spawn ──────────────────────────────────
        if armor_active and armor.coverage < 0.95:
            time_since_spawn = now - last_spawn_time
            if time_since_spawn > 1.0 / (cfg.SPAWN_RATE / 80):
                # Maskedeki hedef noktalar
                targets = seg.get_mask_points(200)
                if targets is not None and len(targets) > 5:
                    n_spawn = min(80, cfg.MAX_PARTICLES - particles.active_count)
                    if n_spawn > 0:
                        # Spawn noktası: sağ panel (reservoir) kenarından
                        spawn_pos = reservoir.get_spawn_position()
                        # Piksel koordinatına dönüştür (panel→kamera frame)
                        # Reservoir kamera frame'in sağ dışında
                        # Parçacıklar ekranın sağından gelecek
                        spawn_screen = np.array([w + 20, h // 2], dtype=np.float32)
                        spawn_screen += np.random.randn(2).astype(np.float32) * 40

                        particles.spawn(
                            n=n_spawn,
                            origin=spawn_screen,
                            targets=targets,
                            retreat_origin=spawn_screen,
                        )
                        last_spawn_time = now

        # ── Parçacık güncelleme ─────────────────────────────
        mask_points = seg.get_mask_points(300) if smooth_mask is not None else None
        particles.update(dt, mask_points)

        # Settled parçacıkları vücut hareketiyle senkronize et
        if mask_points is not None and particles.settled_count > 0:
            particles.update_settled_positions(mask_points)

        # ── Zırh güncelleme ─────────────────────────────────
        settled_ratio = particles.settled_count / max(1, cfg.MAX_PARTICLES * 0.5)
        armor.update(dt, armor_active, settled_ratio=min(1.0, settled_ratio))

        # ── Zırh render ─────────────────────────────────────
        display_frame = frame.copy()
        if armor.coverage > 0.01 and seg.binary_mask is not None and landmarks_px is not None:
            display_frame = armor.render(
                display_frame, seg.binary_mask, landmarks_px,
                smooth_mask,
            )

        # ── Debug skeleton ──────────────────────────────────
        if renderer._show_debug and pose_visible:
            pose.draw_debug(display_frame)
        # ── Gesture ipucu (ekran üstü) ─────────────────────
        if not armor_active:
            _font = cv2.FONT_HERSHEY_SIMPLEX
            hint = "Kollarinizi goguste caprazlayin!"
            (tw, th), _ = cv2.getTextSize(hint, _font, 0.6, 2)
            hx = (w - tw) // 2
            hy = 40
            cv2.rectangle(display_frame, (hx - 10, hy - th - 10),
                          (hx + tw + 10, hy + 10), (0, 0, 0), -1)
            cv2.putText(display_frame, hint, (hx, hy),
                        _font, 0.6, (0, 200, 255), 2, cv2.LINE_AA)

            # Gerçek zamanlı koşul göstergesi
            dinfo = wakanda._debug_info
            if dinfo.get('visible', False):
                parts = []
                if dinfo.get('near', False):
                    parts.append("Merkez OK")
                if dinfo.get('chest', False):
                    parts.append("Seviye OK")
                if dinfo.get('close', False):
                    parts.append("Mesafe OK")
                n_pass = len(parts)
                status_color = ((0, 100, 100) if n_pass == 0 else
                                (0, 180, 180) if n_pass < 3 else (0, 255, 0))
                score_text = f"[{n_pass}/3] " + " | ".join(parts) if parts else "[0/3] Kollar acik"
                cv2.putText(display_frame, score_text,
                            (10, h - 50), _font, 0.45, status_color, 1, cv2.LINE_AA)
        # ── Sağ panel oluştur ───────────────────────────────
        panel = np.full((h, cfg.PANEL_WIDTH, 3), cfg.COLOR_PANEL_BG, dtype=np.uint8)

        # Reservoir çiz
        reservoir.update(dt, armor_active, armor.coverage)
        reservoir.draw(panel)

        # Panel başlık
        font = cv2.FONT_HERSHEY_SIMPLEX
        title = "VIBRANIUM"
        (tw, _), _ = cv2.getTextSize(title, font, 0.6, 1)
        cv2.putText(panel, title,
                    (cfg.PANEL_WIDTH // 2 - tw // 2, 30),
                    font, 0.6, cfg.COLOR_VIBRANIUM_PURPLE, 1, cv2.LINE_AA)

        subtitle = "NANO-PROTOCOL"
        (sw, _), _ = cv2.getTextSize(subtitle, font, 0.4, 1)
        cv2.putText(panel, subtitle,
                    (cfg.PANEL_WIDTH // 2 - sw // 2, 52),
                    font, 0.4, cfg.COLOR_TEXT, 1, cv2.LINE_AA)

        # Durum göstergeleri (reservoir altında)
        info_y = h // 2 + cfg.RESERVOIR_RADIUS + 70
        indicators = [
            ("STATUS", "ACTIVE" if armor_active else "STANDBY",
             cfg.COLOR_VIBRANIUM_PURPLE if armor_active else (80, 80, 80)),
            ("NANOBOTS", f"{particles.active_count}",
             cfg.COLOR_ENERGY_GLOW if particles.active_count > 0 else (80, 80, 80)),
            ("COVERAGE", f"{int(armor.coverage * 100)}%",
             cfg.COLOR_VIBRANIUM_PURPLE if armor.coverage > 0 else (80, 80, 80)),
        ]

        for i, (label, value, color) in enumerate(indicators):
            y = info_y + i * 35
            cv2.putText(panel, label, (20, y),
                        font, 0.35, (100, 100, 100), 1, cv2.LINE_AA)
            cv2.putText(panel, value, (cfg.PANEL_WIDTH - 20 - len(value) * 10, y),
                        font, 0.45, color, 1, cv2.LINE_AA)
            # Altı çizgi
            cv2.line(panel, (20, y + 8), (cfg.PANEL_WIDTH - 20, y + 8),
                     (35, 30, 35), 1)

        # Cooldown bar
        if toggle.cooldown_remaining > 0:
            cd_y = info_y + len(indicators) * 35 + 10
            cd_ratio = toggle.cooldown_remaining / cfg.GESTURE_COOLDOWN
            bar_w = cfg.PANEL_WIDTH - 40
            cv2.putText(panel, "COOLDOWN", (20, cd_y),
                        font, 0.35, (100, 100, 100), 1, cv2.LINE_AA)
            cv2.rectangle(panel, (20, cd_y + 5), (20 + bar_w, cd_y + 12),
                          (35, 30, 35), -1)
            cv2.rectangle(panel, (20, cd_y + 5),
                          (20 + int(bar_w * cd_ratio), cd_y + 12),
                          cfg.COLOR_VIBRANIUM_PURPLE, -1)

        # ── Parçacık render verisi ──────────────────────────
        particle_data = particles.get_render_data()

        # ── Son compositing ─────────────────────────────────
        renderer.update_fps()
        canvas = renderer.compose(
            camera_frame=display_frame,
            panel_frame=panel,
            particle_data=particle_data,
            armor_active=armor_active,
            cooldown_remaining=toggle.cooldown_remaining,
            gesture_detected=gesture_detected,
            particle_count=particles.active_count,
            settled_count=particles.settled_count,
            coverage=armor.coverage,
        )

        # ── Göster ──────────────────────────────────────────
        cv2.imshow(cfg.WINDOW_NAME, canvas)

        # ── Pencere kapatma tespiti ─────────────────────
        try:
            if cv2.getWindowProperty(cfg.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

        # ── Klavye ──────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:  # Q veya ESC
            break

        elif key == ord('f'):  # Fullscreen toggle
            fullscreen = not fullscreen
            if fullscreen:
                cv2.setWindowProperty(cfg.WINDOW_NAME,
                                      cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty(cfg.WINDOW_NAME,
                                      cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_NORMAL)
                cv2.resizeWindow(cfg.WINDOW_NAME,
                                 actual_w + cfg.PANEL_WIDTH, actual_h)

        elif key == ord('d'):  # Debug toggle
            renderer.toggle_debug()

        elif key == ord('r'):  # Manuel reset
            print("[VNP] Manuel reset.")
            toggle.reset()
            armor_active = False
            particles.kill_all()
            armor.reset()

    # ── Temizlik ────────────────────────────────────────────
    print("[VNP] Kapatılıyor...")
    cap.release()
    pose.release()
    seg.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[VNP] Ctrl+C ile kapatildi.")
    finally:
        cv2.destroyAllWindows()
