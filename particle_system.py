"""
Vibranium Nano-Protocol — Parçacık Sistemi
NumPy Struct-of-Arrays tabanlı yüksek performanslı parçacık motoru.
Nano-parçacıklar reservoir'dan doğar, Bézier eğrisiyle uçar, vücutta yerleşir.
"""

import numpy as np
import config as cfg


# Parçacık fazları
PHASE_IDLE = 0
PHASE_FLYING = 1       # reservoir → vücut uçuşu
PHASE_SETTLING = 2     # vücutta yayılma
PHASE_SETTLED = 3      # zırha dönüşmüş, sabit
PHASE_RETREATING = 4   # geri çekilme (deactivation)


class ParticleSystem:
    """
    2000 parçacık kapasiteli NumPy tabanlı SoA parçacık motoru.
    Spawn → Bézier-flight → Settle → (opsiyonel) Retreat döngüsü.
    """

    def __init__(self, max_particles: int = cfg.MAX_PARTICLES):
        n = max_particles
        self.max = n

        # ── Pozisyon / Fizik ─────────────────────────────────
        self.pos = np.zeros((n, 2), dtype=np.float32)
        self.vel = np.zeros((n, 2), dtype=np.float32)

        # Bézier uçuşu için: başlangıç, kontrol noktası, bitiş
        self.bezier_start = np.zeros((n, 2), dtype=np.float32)
        self.bezier_ctrl = np.zeros((n, 2), dtype=np.float32)
        self.bezier_end = np.zeros((n, 2), dtype=np.float32)
        self.bezier_t = np.zeros(n, dtype=np.float32)        # 0→1 ilerleme
        self.bezier_speed = np.zeros(n, dtype=np.float32)     # t artış hızı/sn

        # Hedef (settle fazında kullanılır — maskedeki nokta)
        self.target = np.zeros((n, 2), dtype=np.float32)

        # Retreat hedefi (reservoir'a geri dönüş)
        self.retreat_target = np.zeros((n, 2), dtype=np.float32)

        # ── Görsel ───────────────────────────────────────────
        self.color = np.zeros((n, 3), dtype=np.uint8)
        self.size = np.ones(n, dtype=np.float32) * 2.0
        self.alpha = np.ones(n, dtype=np.float32)

        # ── Yaşam / Faz ─────────────────────────────────────
        self.life = np.zeros(n, dtype=np.float32)
        self.phase = np.full(n, PHASE_IDLE, dtype=np.int32)
        self.alive = np.zeros(n, dtype=bool)

        # ── İstatistik ──────────────────────────────────────
        self.active_count = 0
        self.settled_count = 0

    # ═══════════════════════════════════════════════════════════
    # SPAWN
    # ═══════════════════════════════════════════════════════════
    def spawn(self, n: int, origin: np.ndarray, targets: np.ndarray,
              retreat_origin: np.ndarray = None):
        """
        n parçacık doğurur.
        origin   : (2,)  — reservoir kenarındaki doğum noktası
        targets  : (n, 2) veya (m, 2) — vücuttaki hedef noktalar (rastgele atanır)
        retreat_origin: (2,) — geri dönüşte hedeflenecek reservoir merkezi
        """
        dead = np.where(~self.alive)[0][:n]
        k = len(dead)
        if k == 0:
            return

        # Başlangıç: origin civarında küçük rastgele sapma
        self.pos[dead] = origin + np.random.randn(k, 2).astype(np.float32) * 8.0
        self.bezier_start[dead] = self.pos[dead].copy()

        # Hedef: targets'tan rastgele seçim
        tidx = np.random.randint(0, len(targets), size=k)
        chosen_targets = targets[tidx]
        self.bezier_end[dead] = chosen_targets
        self.target[dead] = chosen_targets

        # Kontrol noktası: başlangıç-bitiş ortasına dikey sapma
        mid = (self.bezier_start[dead] + self.bezier_end[dead]) * 0.5
        perp = self.bezier_end[dead] - self.bezier_start[dead]
        # Dik vektör
        perp_rot = np.stack([-perp[:, 1], perp[:, 0]], axis=1)
        norm = np.linalg.norm(perp_rot, axis=1, keepdims=True).clip(min=1.0)
        perp_rot = perp_rot / norm
        # Rastgele yönde sapma
        sign = (np.random.randint(0, 2, size=k) * 2 - 1).reshape(-1, 1).astype(np.float32)
        curve_amount = np.random.uniform(
            0.2, cfg.BEZIER_CURVE_STRENGTH, size=(k, 1)
        ).astype(np.float32)
        dist = np.linalg.norm(
            self.bezier_end[dead] - self.bezier_start[dead], axis=1, keepdims=True
        )
        self.bezier_ctrl[dead] = mid + perp_rot * sign * curve_amount * dist

        # Uçuş hızı (t/sn): 0.35-0.7 arası → ~1.5-3 saniyede varır
        self.bezier_speed[dead] = np.random.uniform(0.35, 0.70, size=k).astype(np.float32)
        self.bezier_t[dead] = 0.0

        # Retreat hedefi
        if retreat_origin is not None:
            self.retreat_target[dead] = retreat_origin + np.random.randn(k, 2).astype(np.float32) * 15
        else:
            self.retreat_target[dead] = origin

        # Renk: koyu siyah → hafif mor varyasyon
        base_colors = np.array([
            cfg.COLOR_NANO_BLACK,
            cfg.COLOR_NANO_DARK,
            cfg.COLOR_DARK_PURPLE,
        ], dtype=np.uint8)
        # %70 siyah, %20 koyu, %10 mor
        weights = np.random.choice(3, size=k, p=[0.70, 0.20, 0.10])
        self.color[dead] = base_colors[weights]

        # Boyut
        self.size[dead] = np.random.uniform(
            cfg.PARTICLE_MIN_SIZE, cfg.PARTICLE_MAX_SIZE, size=k
        ).astype(np.float32)
        self.alpha[dead] = np.random.uniform(0.7, 1.0, size=k).astype(np.float32)

        # Yaşam
        self.life[dead] = np.random.uniform(
            *cfg.PARTICLE_LIFE_RANGE, size=k
        ).astype(np.float32)
        self.phase[dead] = PHASE_FLYING
        self.vel[dead] = 0.0
        self.alive[dead] = True

    # ═══════════════════════════════════════════════════════════
    # UPDATE
    # ═══════════════════════════════════════════════════════════
    def update(self, dt: float, body_mask_points: np.ndarray = None):
        """
        Tüm canlı parçacıkları günceller.
        dt: saniye
        body_mask_points: (m, 2) vücut maskesi içi noktalar (settle fazı hedeflemesi)
        """
        if dt <= 0:
            return

        # ── FLYING fazı ─────────────────────────────────────
        flying = self.alive & (self.phase == PHASE_FLYING)
        if np.any(flying):
            self._update_flying(flying, dt)

        # ── SETTLING fazı ───────────────────────────────────
        settling = self.alive & (self.phase == PHASE_SETTLING)
        if np.any(settling):
            self._update_settling(settling, dt, body_mask_points)

        # ── RETREATING fazı ─────────────────────────────────
        retreating = self.alive & (self.phase == PHASE_RETREATING)
        if np.any(retreating):
            self._update_retreating(retreating, dt)
        # ── Faz bazlı renk güncelleme ──────────────────────
        # Flying: parlak mor (nano-enerji görünümü — görünür)
        fly_mask = self.alive & (self.phase == PHASE_FLYING)
        if np.any(fly_mask):
            self.color[fly_mask] = np.array(cfg.COLOR_PARTICLE_FLYING, dtype=np.uint8)
            self.size[fly_mask] = np.clip(self.size[fly_mask], 3.0, cfg.PARTICLE_MAX_SIZE)

        # Settling: sönen mor
        sett_mask = self.alive & (self.phase == PHASE_SETTLING)
        if np.any(sett_mask):
            self.color[sett_mask] = np.array(cfg.COLOR_PARTICLE_SETTLING, dtype=np.uint8)

        # Retreating: geri çekilme glow
        ret_mask = self.alive & (self.phase == PHASE_RETREATING)
        if np.any(ret_mask):
            self.color[ret_mask] = np.array(cfg.COLOR_PARTICLE_RETREAT, dtype=np.uint8)

        # Settled: koyu renkler (_update_settling içinde geçişte atanır)
        # ── İstatistik ──────────────────────────────────────
        self.active_count = int(np.sum(self.alive))
        self.settled_count = int(np.sum(self.alive & (self.phase == PHASE_SETTLED)))

    def _update_flying(self, mask: np.ndarray, dt: float):
        """Bézier eğrisi boyunca uçuş."""
        idx = np.where(mask)[0]

        # t ilerlet
        self.bezier_t[idx] += self.bezier_speed[idx] * dt
        t = self.bezier_t[idx].clip(0, 1).reshape(-1, 1)

        # Quadratic Bézier: B(t) = (1-t)²·P0 + 2(1-t)t·P1 + t²·P2
        p0 = self.bezier_start[idx]
        p1 = self.bezier_ctrl[idx]
        p2 = self.bezier_end[idx]
        pos = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        self.pos[idx] = pos

        # Hedefe ulaştı mı?
        arrived = self.bezier_t[idx] >= 1.0
        arrived_idx = idx[arrived]
        if len(arrived_idx) > 0:
            self.phase[arrived_idx] = PHASE_SETTLING
            self.pos[arrived_idx] = self.bezier_end[arrived_idx]

        # Alpha: uçarken hafif yanıp sönme
        self.alpha[idx] = 0.6 + 0.4 * np.sin(self.bezier_t[idx] * np.pi)

    def _update_settling(self, mask: np.ndarray, dt: float,
                         body_mask_points: np.ndarray = None):
        """Vücutta yerleşme — hedefe doğru çekilme + yavaşlama."""
        idx = np.where(mask)[0]

        # Hedefi güncelle (vücut hareket ediyorsa)
        if body_mask_points is not None and len(body_mask_points) > 0:
            # Hedeflerini maskedeki en yakın noktaya çek
            tidx = np.random.randint(0, len(body_mask_points), size=len(idx))
            self.target[idx] = body_mask_points[tidx] * 0.3 + self.target[idx] * 0.7

        diff = self.target[idx] - self.pos[idx]
        dist = np.linalg.norm(diff, axis=1, keepdims=True).clip(min=0.5)

        # Çekim kuvveti
        force = diff / dist * cfg.ATTRACTION_STRENGTH
        self.vel[idx] += force * dt
        self.vel[idx] *= cfg.DAMPING

        # Türbülans
        noise = np.random.randn(len(idx), 2).astype(np.float32) * cfg.TURBULENCE * 0.3
        self.vel[idx] += noise * dt

        self.pos[idx] += self.vel[idx] * dt

        # Yerleşti mi?
        close = dist.flatten() < cfg.SETTLE_DISTANCE
        close_idx = idx[close]
        if len(close_idx) > 0:
            self.phase[close_idx] = PHASE_SETTLED
            self.vel[close_idx] = 0
            self.alpha[close_idx] = 1.0
            # Yerleşen parçacıklar: koyu metalik renk (zırha karışır)
            base_colors = np.array([
                cfg.COLOR_NANO_BLACK,
                cfg.COLOR_NANO_DARK,
                cfg.COLOR_DARK_PURPLE,
            ], dtype=np.uint8)
            weights = np.random.choice(3, size=len(close_idx), p=[0.70, 0.20, 0.10])
            self.color[close_idx] = base_colors[weights]
            self.size[close_idx] = np.clip(self.size[close_idx], 1.5, 2.5)

    def _update_retreating(self, mask: np.ndarray, dt: float):
        """Reservoir'a geri dönüş."""
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return

        diff = self.retreat_target[idx] - self.pos[idx]
        dist = np.linalg.norm(diff, axis=1, keepdims=True).clip(min=0.5)

        force = diff / dist * cfg.ATTRACTION_STRENGTH * 1.5
        self.vel[idx] += force * dt
        self.vel[idx] *= 0.90

        self.pos[idx] += self.vel[idx] * dt

        # Yaşam azalt
        self.life[idx] -= dt

        # Reservoir'a ulaşan VEYA ömrü biten parçacıkları öldür
        arrived = dist.flatten() < 15.0
        expired = self.life[idx] <= 0
        kill = arrived | expired
        kill_idx = idx[kill]
        if len(kill_idx) > 0:
            self.alive[kill_idx] = False
            self.phase[kill_idx] = PHASE_IDLE

    # ═══════════════════════════════════════════════════════════
    # KOMUTLAR
    # ═══════════════════════════════════════════════════════════
    def start_retreat(self, reservoir_center: np.ndarray):
        """Tüm canlı parçacıkları geri çekilmeye başlat."""
        alive_mask = self.alive & (self.phase != PHASE_RETREATING)
        idx = np.where(alive_mask)[0]
        if len(idx) == 0:
            return
        self.phase[idx] = PHASE_RETREATING
        self.retreat_target[idx] = reservoir_center + np.random.randn(len(idx), 2).astype(np.float32) * 20
        self.life[idx] = np.clip(self.life[idx], 2.0, 6.0)  # geri dönüş için yeterli ömür

    def update_settled_positions(self, body_mask_points: np.ndarray):
        """
        Settled parçacıkların pozisyonunu vücut hareketiyle senkronize et.
        Maskeden en yakın noktayı bul ve hafifçe kaydır.
        """
        if body_mask_points is None or len(body_mask_points) == 0:
            return
        settled = self.alive & (self.phase == PHASE_SETTLED)
        idx = np.where(settled)[0]
        if len(idx) == 0:
            return

        # Her settled parçacığı maskenin içinde tut
        tidx = np.random.randint(0, len(body_mask_points), size=len(idx))
        new_targets = body_mask_points[tidx]
        # Yumuşak geçiş
        self.pos[idx] = self.pos[idx] * 0.85 + new_targets * 0.15

    def kill_all(self):
        """Tüm parçacıkları öldür."""
        self.alive[:] = False
        self.phase[:] = PHASE_IDLE

    def get_render_data(self):
        """
        Çizim için gerekli verileri döndürür.
        Return: (positions, colors, sizes, alphas) — sadece canlı olanlar.
        """
        alive_mask = self.alive
        if not np.any(alive_mask):
            return None, None, None, None

        return (
            self.pos[alive_mask].copy(),
            self.color[alive_mask].copy(),
            self.size[alive_mask].copy(),
            self.alpha[alive_mask].copy(),
        )
