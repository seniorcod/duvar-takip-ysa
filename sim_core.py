"""
sim_core.py - Duvar takip eden robot için 2D simülasyon çekirdeği (görselden bağımsız).

Gerçek robotun (SCITOS G5) geometrisi taklit edilir:
  * 24 ultrasonik sensör gövde çevresinde 15°'lik adımlarla. .names dosyasındaki referans
    açılar kullanılır (US1=180°, US2=-165°, ..., US13=0°, US19=90°).
    ÖNEMLİ: .names metni "US1 önde" dese de veri setinin kendi 4 sensörlü dosyası bunu
    çürütür: SD_front = min(US11..US15), SD_left = min(US18..US20),
    SD_right = min(US5..US9), SD_back = min(US23,US24) -> 5456 satırın hepsinde birebir.
    Yani ileri yön = 0° (US13), sol = +90° (US19), sağ = -90° (US7), arka = 180° (US1).
  * Her sensör bir koni gibi ölçer: koni içindeki birkaç ışının en kısa mesafesi alınır.
  * Okumalar 5 m'de kesilir (veri setindeki üst sınır).
  * Karar frekansı 9 Hz (veri setinin örnekleme hızı).
Basitleştirilmiş mesafeler (sensor_readings_4/2) veri setindeki tanımla hesaplanır:
  60°'lik ön/sol/sağ/arka yaylardaki sensörlerin minimumu.

VARSAYIMLAR (veri setinde yok, biz seçtik):
  * Robot yarıçapı 0.29 m (SCITOS G5 çapı ~58 cm)
  * Hareket komutlarının hız karşılıkları ACTIONS sözlüğünde
  * Sensör konisi ±10°, gürültü/arıza parametreleri deney ayarıdır
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

DT = 1 / 9                       # s - veri setinin örnekleme aralığı
ROBOT_R = 0.29                   # m
MAX_RANGE = 5.0                  # m
CONE_DEG = 10.0                  # sensör konisinin yarı açısı
CONE_RAYS = 5

# Sensör yönleri (robot gövdesine göre, 0 = ileri, + = sola) = .names referans açıları
SENSOR_REF_DEG = [(180 + 15 * k + 180) % 360 - 180 for k in range(24)]   # US1=180 ... US13=0
SENSOR_DIRS = np.deg2rad(SENSOR_REF_DEG)

# Basitleştirilmiş mesafeler (0 tabanlı indeks) - veri setinden birebir doğrulandı
ARC_FRONT = [10, 11, 12, 13, 14]     # US11..US15  (-30°..+30°)
ARC_LEFT = [17, 18, 19]              # US18..US20  (+75°..+105°)
ARC_RIGHT = [4, 5, 6, 7, 8]          # US5..US9    (-120°..-60°)
ARC_BACK = [22, 23]                  # US23, US24  (150°, 165°)

# Sınıf -> (doğrusal hız m/s, açısal hız rad/s). Pozitif açı = sola dönüş.
ACTIONS = {
    0: (0.30, 0.00),     # Move-Forward
    1: (0.25, -0.45),    # Slight-Right-Turn
    2: (0.08, -1.20),    # Sharp-Right-Turn
    3: (0.25, 0.45),     # Slight-Left-Turn
}


# --------------------------------------------------------------------------
# Haritalar: her harita duvar parçaları listesi [(x1,y1,x2,y2), ...] + başlangıç pozu
# --------------------------------------------------------------------------
def _poly(points, closed=True):
    segs = []
    n = len(points)
    for i in range(n if closed else n - 1):
        (x1, y1), (x2, y2) = points[i], points[(i + 1) % n]
        segs.append((x1, y1, x2, y2))
    return segs


def make_maps():
    maps = {}
    # 1) Dikdörtgen oda (veri toplanan ortama benzer, basit)
    maps["Oda"] = dict(walls=_poly([(0, 0), (8, 0), (8, 6), (0, 6)]),
                       start=(0.7, 3.0, math.pi / 2), size=(8, 6))
    # 2) L şeklinde oda (iç köşe içerir)
    maps["L-Oda"] = dict(walls=_poly([(0, 0), (9, 0), (9, 4), (4.5, 4), (4.5, 7), (0, 7)]),
                         start=(0.7, 3.5, math.pi / 2), size=(9, 7))
    # 3) Ortasında sütun olan oda (dış duvar takibi, sütun tuzak)
    maps["Sütunlu Oda"] = dict(
        walls=_poly([(0, 0), (9, 0), (9, 7), (0, 7)]) + _poly([(4, 2.8), (5.2, 2.8), (5.2, 4.2), (4, 4.2)]),
        start=(0.7, 3.5, math.pi / 2), size=(9, 7))
    # 4) Girintili-çıkıntılı koridor (bilinmeyen ortam)
    maps["Labirent"] = dict(walls=_poly([(0, 0), (10, 0), (10, 3), (7, 3), (7, 5), (10, 5), (10, 8),
                                        (5, 8), (5, 6), (3, 6), (3, 8), (0, 8)]),
                            start=(0.7, 4.0, math.pi / 2), size=(10, 8))
    for m in maps.values():
        m["walls"] = np.array(m["walls"], dtype=float)
    return maps


MAPS = make_maps()


# --------------------------------------------------------------------------
def raycast(ox, oy, angles, walls, return_incidence=False):
    """Her açı için (ox,oy)'dan duvarlara olan en yakın kesişim mesafesi (vektörel)."""
    dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]           # (R,1)
    x1, y1, x2, y2 = (walls[:, i][None, :] for i in range(4))           # (1,W)
    ex, ey = x2 - x1, y2 - y1
    den = dx * ey - dy * ex
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((x1 - ox) * ey - (y1 - oy) * ex) / den                    # ışın boyunca
        u = ((x1 - ox) * dy - (y1 - oy) * dx) / den                    # duvar boyunca
    ok = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
    t = np.where(ok, t, np.inf)
    if not return_incidence:
        return t.min(axis=1)
    j = t.argmin(axis=1)
    L = np.hypot(ex, ey)[0, j]
    # ışın ile duvar normali arasındaki açı: |cos| = |ışın x duvar| / |duvar|
    cos_inc = np.abs(dx[:, 0] * ey[0, j] - dy[:, 0] * ex[0, j]) / L
    return t[np.arange(len(j)), j], np.degrees(np.arccos(np.clip(cos_inc, 0, 1)))


def point_seg_dist(px, py, walls):
    x1, y1, x2, y2 = walls.T
    ex, ey = x2 - x1, y2 - y1
    L2 = ex * ex + ey * ey
    u = np.clip(((px - x1) * ex + (py - y1) * ey) / L2, 0, 1)
    return np.hypot(x1 + u * ex - px, y1 + u * ey - py).min()


@dataclass
class SensorConfig:
    noise_std: float = 0.0              # m - Gauss gürültüsü
    specular_deg: float | None = None   # örn. 60: bu açıdan eğik çarpan ışın yankı döndürmez
    failed: set = field(default_factory=set)   # arızalı sensör indeksleri (0..23)
    fail_value: float = MAX_RANGE       # arızalı sensör ne okusun (5.0 = yankı yok)


@dataclass
class Robot:
    x: float
    y: float
    th: float
    trail: list = field(default_factory=list)
    collided: bool = False
    dist: float = 0.0
    steps: int = 0
    last_action: int = 0
    action_counts: list = field(default_factory=lambda: [0, 0, 0, 0])

    def sense(self, walls, cfg: SensorConfig, rng=None):
        offs = np.deg2rad(np.linspace(-CONE_DEG, CONE_DEG, CONE_RAYS))
        ang = (self.th + SENSOR_DIRS[:, None] + offs[None, :]).ravel()
        ox = self.x + ROBOT_R * np.cos(self.th + SENSOR_DIRS)
        oy = self.y + ROBOT_R * np.sin(self.th + SENSOR_DIRS)
        d = np.empty(24)
        for k in range(24):            # her sensör kendi konumundan ölçer
            t, inc = raycast(ox[k], oy[k], ang[k * CONE_RAYS:(k + 1) * CONE_RAYS], walls, True)
            if cfg.specular_deg is not None:
                # ultrasonik dalga duvara çok eğik çarparsa sensöre geri dönmez (speküler yansıma)
                t = np.where(inc > cfg.specular_deg, np.inf, t)
            d[k] = t.min()
        d = np.clip(d, 0.0, MAX_RANGE)
        if cfg.noise_std > 0:
            rng = rng or np.random.default_rng()
            d = np.clip(d + rng.normal(0, cfg.noise_std, 24), 0.05, MAX_RANGE)
        for k in cfg.failed:
            d[k] = cfg.fail_value
        return d

    def step(self, action, walls):
        v, w = ACTIONS[action]
        self.th += w * DT
        nx, ny = self.x + v * math.cos(self.th) * DT, self.y + v * math.sin(self.th) * DT
        if point_seg_dist(nx, ny, walls) < ROBOT_R:
            self.collided = True
            return
        self.dist += math.hypot(nx - self.x, ny - self.y)
        self.x, self.y = nx, ny
        self.trail.append((nx, ny))
        self.steps += 1
        self.last_action = action
        self.action_counts[action] += 1


def simplified(d24):
    """Veri setindeki tanımla: [front, left, right, back] = yaylardaki minimum."""
    return np.array([d24[ARC_FRONT].min(), d24[ARC_LEFT].min(),
                     d24[ARC_RIGHT].min(), d24[ARC_BACK].min()])


def features(d24, n_inputs):
    if n_inputs == 24:
        return d24
    s = simplified(d24)
    return s if n_inputs == 4 else s[:2]


def run_episode(model, n_inputs, map_name="Oda", seconds=180, cfg=None, seed=0, start=None):
    """Kapalı döngü: sensör -> YSA -> hareket. Dönen: metrik sözlüğü + robot."""
    m = MAPS[map_name]
    cfg = cfg or SensorConfig()
    rng = np.random.default_rng(seed)
    x, y, th = start or m["start"]
    r = Robot(x, y, th, trail=[(x, y)])
    wall_d = []
    for _ in range(int(seconds / DT)):
        d = r.sense(m["walls"], cfg, rng)
        a = int(model.predict(features(d, n_inputs)[None, :])[0])
        r.step(a, m["walls"])
        if r.collided:
            break
        wall_d.append(point_seg_dist(r.x, r.y, m["walls"]) - ROBOT_R)
    wd = np.array(wall_d) if wall_d else np.array([0.0])
    return {"collided": r.collided, "time_s": round(r.steps * DT, 1),
            "distance_m": round(r.dist, 2), "mean_wall_gap": round(float(wd.mean()), 3),
            "min_wall_gap": round(float(wd.min()), 3),
            "action_share": [round(c / max(r.steps, 1), 3) for c in r.action_counts]}, r
