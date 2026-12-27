"""
sim_app.py - Canlı simülasyon: 2, 4 ve 24 girdili ÇKA aynı odada yan yana yarışır.
Üç ağ da aynı mimaridedir (48 gizli nöron, λ=0.1, α=0.5, 300 epoch); fark yalnızca girdidir:
2 girdi = 8 fiziksel sensörün özeti (ön+sol), 4 girdi = 15 sensörün özeti, 24 girdi = ham okumalar.

Çalıştırma:  python sim_app.py

Klavye / fare
  1-4        harita seç (Oda, L-Oda, Sütunlu Oda, Labirent)
  R          baştan başlat
  SPACE      durdur / devam
  N          gürültü seviyesini değiştir (0 → 0.05 → 0.1 → 0.2 → 0.3 m)
  F          rastgele bir sensörü boz        C  tüm arızaları temizle
  T          arıza türü: "yankı yok" (5 m) / "takılı" (0.3 m)
  S          speküler yansıma (eğik yankı kaybı) aç/kapa
  + / -      simülasyon hızı (ya da yukarı / aşağı ok tuşları)
  Fare       bir robotun etrafındaki sensör ışınına tıkla -> o sensörü boz / onar
             (arızalar üç robota birden uygulanır, karşılaştırma adil olsun diye)
  ESC        çıkış
"""
import math
import sys

import numpy as np
import pygame

from sim_core import (ACTIONS, ARC_BACK, ARC_FRONT, ARC_LEFT, ARC_RIGHT, DT, MAPS, MAX_RANGE,
                      ROBOT_R, SENSOR_DIRS, Robot, SensorConfig, features, point_seg_dist)
from sim_models import INPUT_INFO, get_models

W, H = 1560, 900
TOP, BOTTOM = 70, 150
BG, PANEL, WALL, GRID = (17, 18, 22), (28, 30, 36), (148, 160, 178), (40, 43, 50)
TXT, DIM, RED, GREEN = (235, 237, 240), (150, 156, 166), (239, 68, 68), (34, 197, 94)
COL = {2: (34, 197, 94), 4: (245, 158, 11), 24: (59, 130, 246)}
ACT_TR = ["İleri Git", "Hafif Sağa Dön", "Keskin Sağa Dön", "Hafif Sola Dön"]
NOISES = [0.0, 0.05, 0.1, 0.2, 0.3]
USED = {24: set(range(24)), 4: set(ARC_FRONT + ARC_LEFT + ARC_RIGHT + ARC_BACK),
        2: set(ARC_FRONT + ARC_LEFT)}


def font(size, bold=False):
    for name in ("Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"):
        f = pygame.font.SysFont(name, size, bold=bold)
        if f:
            return f
    return pygame.font.Font(None, size)


class Sim:
    def __init__(self):
        self.models = get_models()
        self.map_names = list(MAPS)
        self.map_i = 0
        self.noise_i = 0
        self.cfg = SensorConfig()
        self.fail_mode = "yankı yok"
        self.paused = False
        self.speed = 1
        self.fail_rng = np.random.default_rng(1)   # F tuşu: rastgele sensör seçimi
        self.reset()

    @property
    def map(self):
        return MAPS[self.map_names[self.map_i]]

    def reset(self):
        x, y, th = self.map["start"]
        self.robots = {n: Robot(x, y, th, trail=[(x, y)]) for n in (2, 4, 24)}
        self.readings = {n: np.full(24, MAX_RANGE) for n in self.robots}
        self.near = {n: [] for n in self.robots}
        self.t = 0.0
        # Gürültü üreticisi her sıfırlamada aynı tohumla başlar: R ile aynı koşulda
        # aynı sürüş birebir tekrarlanır (deterministik)
        self.rng = np.random.default_rng(0)

    def tick(self):
        for n, r in self.robots.items():
            if r.collided:
                continue
            d = r.sense(self.map["walls"], self.cfg, self.rng)
            self.readings[n] = d
            a = int(self.models[n].predict(features(d, n)[None, :])[0])
            r.step(a, self.map["walls"])
            self.near[n].append(point_seg_dist(r.x, r.y, self.map["walls"]) - ROBOT_R <= 1.0)
        self.t += DT

    def toggle_fail(self, k):
        f = set(self.cfg.failed)
        f.symmetric_difference_update({k})
        self.cfg.failed = f

    def set_fail_mode(self, mode):
        self.fail_mode = mode
        self.cfg.fail_value = 5.0 if mode == "yankı yok" else 0.3


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot"); ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--map", type=int, default=1); ap.add_argument("--noise", type=float, default=0)
    ap.add_argument("--fail", default=""); ap.add_argument("--stuck", action="store_true")
    args = ap.parse_args()
    pygame.init()
    # Her şey sabit W x H boyutlu bir tuvale çizilir, sonra pencereye ölçeklenir.
    # Böylece pencere 13-14" ekranlara da sığar ve elle yeniden boyutlandırılabilir.
    info = pygame.display.Info()
    fit = 1.0
    if info.current_w > 0 and info.current_h > 0:
        fit = min(1.0, (info.current_w - 40) / W, (info.current_h - 120) / H)
    pygame.display.set_mode((int(W * fit), int(H * fit)), pygame.RESIZABLE)
    pygame.display.set_caption("YSA - Duvar Takip Eden Robot Simülasyonu")
    pygame.key.start_text_input()          # "+" / "-" klavye düzeninden bağımsız okunur
    screen = pygame.Surface((W, H))
    clock = pygame.time.Clock()
    F = {s: font(s) for s in (14, 16, 18, 22)}
    FB = {s: font(s, True) for s in (16, 20, 26)}
    sim = Sim()
    panels = {}

    def layout():
        pw = (W - 4 * 20) // 3
        ph = H - TOP - BOTTOM - 20
        mw, mh = sim.map["size"]
        sc = min((pw - 40) / mw, (ph - 70) / mh)
        for i, n in enumerate((2, 4, 24)):
            x0 = 20 + i * (pw + 20)
            ox = x0 + (pw - mw * sc) / 2
            oy = TOP + 60 + (ph - 70 - mh * sc) / 2 + mh * sc     # y ekseni yukarı
            panels[n] = dict(rect=pygame.Rect(x0, TOP, pw, ph), sc=sc, ox=ox, oy=oy)

    def to_px(n, x, y):
        p = panels[n]
        return int(p["ox"] + x * p["sc"]), int(p["oy"] - y * p["sc"])

    sim.map_i = args.map - 1; sim.reset()
    sim.cfg.noise_std = args.noise
    if args.fail:
        sim.cfg.failed = {int(v) - 1 for v in args.fail.split(",")}
    if args.stuck:
        sim.set_fail_mode("takılı")
    layout()
    frame = 0
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                k = e.key
                if k == pygame.K_ESCAPE:
                    running = False
                elif pygame.K_1 <= k <= pygame.K_4:
                    sim.map_i = k - pygame.K_1; sim.reset(); layout()
                elif k == pygame.K_r:
                    sim.reset()
                elif k == pygame.K_SPACE:
                    sim.paused = not sim.paused
                elif k == pygame.K_n:
                    sim.noise_i = (sim.noise_i + 1) % len(NOISES)
                    sim.cfg.noise_std = NOISES[sim.noise_i]
                elif k == pygame.K_f:
                    ok = [i for i in range(24) if i not in sim.cfg.failed]
                    if ok:
                        sim.toggle_fail(int(sim.fail_rng.choice(ok)))
                elif k == pygame.K_c:
                    sim.cfg.failed = set()
                elif k == pygame.K_t:
                    sim.set_fail_mode("takılı" if sim.fail_mode == "yankı yok" else "yankı yok")
                elif k == pygame.K_s:
                    sim.cfg.specular_deg = None if sim.cfg.specular_deg else 60.0
                elif k == pygame.K_UP:
                    sim.speed = min(sim.speed * 2, 16)
                elif k == pygame.K_DOWN:
                    sim.speed = max(sim.speed // 2, 1)
            elif e.type == pygame.TEXTINPUT:
                # Türkçe Q klavyede "+" farklı tuşta: karakterin kendisine bakılır
                if e.text == "+":
                    sim.speed = min(sim.speed * 2, 16)
                elif e.text == "-":
                    sim.speed = max(sim.speed // 2, 1)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                # pencere ölçekli olabilir -> tıklamayı tuval koordinatına çevir
                ww, wh = pygame.display.get_surface().get_size()
                pos = (e.pos[0] * W / ww, e.pos[1] * H / wh)
                # en yakın robotun sensör yönüne göre tıklanan sensörü bul
                for n, p in panels.items():
                    if p["rect"].collidepoint(pos):
                        r = sim.robots[n]
                        cx, cy = to_px(n, r.x, r.y)
                        dx, dy = pos[0] - cx, cy - pos[1]
                        if math.hypot(dx, dy) < 15:
                            break
                        ang = math.atan2(dy, dx) - r.th
                        diff = np.abs((SENSOR_DIRS - ang + np.pi) % (2 * np.pi) - np.pi)
                        sim.toggle_fail(int(diff.argmin()))

        if not sim.paused:
            for _ in range(sim.speed if not args.shot else 1):
                sim.tick()

        # ---------------- çizim ----------------
        screen.fill(BG)
        screen.blit(FB[26].render("Duvar Takip Eden Robot — 2 / 4 / 24 girdili YSA yarışı (aynı mimari: 48 gizli nöron)", True, TXT), (20, 14))
        info = (f"Harita: {sim.map_names[sim.map_i]}   ·   Süre: {sim.t:5.1f} s   ·   "
                f"Gürültü σ={sim.cfg.noise_std:.2f} m   ·   Arızalı sensör: "
                f"{len(sim.cfg.failed)} ({sim.fail_mode})   ·   Speküler: "
                f"{'açık' if sim.cfg.specular_deg else 'kapalı'}   ·   Hız: {3 * sim.speed}x gerçek zaman"
                + ("   ·   DURAKLATILDI" if sim.paused else ""))
        screen.blit(F[16].render(info, True, DIM), (20, 46))

        for n, p in panels.items():
            r = sim.robots[n]
            pygame.draw.rect(screen, PANEL, p["rect"], border_radius=14)
            # ızgara (1 m)
            mw, mh = sim.map["size"]
            for gx in range(int(mw) + 1):
                pygame.draw.line(screen, GRID, to_px(n, gx, 0), to_px(n, gx, mh))
            for gy in range(int(mh) + 1):
                pygame.draw.line(screen, GRID, to_px(n, 0, gy), to_px(n, mw, gy))
            for x1, y1, x2, y2 in sim.map["walls"]:
                pygame.draw.line(screen, WALL, to_px(n, x1, y1), to_px(n, x2, y2), 7)
            # iz
            if len(r.trail) > 1:
                pts = [to_px(n, x, y) for x, y in r.trail[::2]] + [to_px(n, r.x, r.y)]
                pygame.draw.lines(screen, tuple(int(c * .7) for c in COL[n]), False, pts, 2)
            sx, sy = to_px(n, *r.trail[0])
            pygame.draw.circle(screen, (120, 120, 120), (sx, sy), 5)
            # sensör ışınları
            cx, cy = to_px(n, r.x, r.y)
            d = sim.readings[n]
            for k in range(24):
                a = r.th + SENSOR_DIRS[k]
                L = min(d[k], MAX_RANGE)
                ex, ey = to_px(n, r.x + (ROBOT_R + L) * math.cos(a), r.y + (ROBOT_R + L) * math.sin(a))
                if k in sim.cfg.failed:
                    pygame.draw.line(screen, RED, (cx, cy), (ex, ey), 2)
                elif k in USED[n]:
                    pygame.draw.line(screen, (234, 179, 8), (cx, cy), (ex, ey), 2)
                else:
                    pygame.draw.line(screen, (90, 84, 60), (cx, cy), (ex, ey), 1)
            rad = max(int(ROBOT_R * p["sc"]), 8)
            pygame.draw.circle(screen, COL[n], (cx, cy), rad)
            pygame.draw.circle(screen, (220, 230, 255), (cx, cy), rad, 2)
            # yön oku: gövdenin önünde beyaz üçgen
            def pt(a, L):
                return (cx + L * math.cos(r.th + a), cy - L * math.sin(r.th + a))
            pygame.draw.polygon(screen, (255, 255, 255),
                                [pt(0, rad * 1.9), pt(0.5, rad * 1.05), pt(-0.5, rad * 1.05)])
            if r.collided:
                pygame.draw.line(screen, RED, (cx - 14, cy - 14), (cx + 14, cy + 14), 5)
                pygame.draw.line(screen, RED, (cx - 14, cy + 14), (cx + 14, cy - 14), 5)
            # başlık
            title = {2: "2 girdi: ön + sol özet (8 sensör)", 4: "4 girdi: 4 yön özeti (15 sensör)",
                     24: "24 girdi: ham okumalar (24 sensör)"}[n]
            screen.blit(FB[20].render(title, True, COL[n]), (p["rect"].x + 16, p["rect"].y + 12))
            st = "ÇARPTI" if r.collided else ACT_TR[r.last_action]
            screen.blit(FB[16].render(st, True, RED if r.collided else TXT),
                        (p["rect"].x + 16, p["rect"].y + 38))

        # alt bilgi: karşılaştırma tablosu
        y0 = H - BOTTOM + 8
        heads = ["Model", "Durum", "Yol (m)", "Duvara yakın %", "İleri", "H.Sağ", "K.Sağ", "H.Sol"]
        xs = [20, 230, 380, 500, 680, 780, 880, 980]
        for x, h in zip(xs, heads):
            screen.blit(FB[16].render(h, True, DIM), (x, y0))
        for i, n in enumerate((2, 4, 24)):
            r = sim.robots[n]
            tot = max(r.steps, 1)
            wf = 100 * np.mean(sim.near[n]) if sim.near[n] else 0
            vals = [f"{n}-48-4 ÇKA", "ÇARPTI" if r.collided else "sürüyor", f"{r.dist:.1f}",
                    f"{wf:.0f}"] + [f"%{100 * c / tot:.0f}" for c in r.action_counts]
            for j, (x, v) in enumerate(zip(xs, vals)):
                c = COL[n] if j == 0 else (RED if v == "ÇARPTI" else TXT)
                screen.blit(F[18].render(v, True, c), (x, y0 + 26 + i * 26))
        help_t = ["1-4 harita · R yeniden · SPACE dur", "N gürültü · F sensör boz · C onar",
                  "T arıza türü · S speküler · +/- veya oklar: hız", "Fare: sensör ışınına tıkla = boz/onar"]
        for i, h in enumerate(help_t):
            screen.blit(F[14].render(h, True, DIM), (1180, y0 + 4 + i * 24))

        win = pygame.display.get_surface()
        if win.get_size() == (W, H):
            win.blit(screen, (0, 0))
        else:
            win.blit(pygame.transform.smoothscale(screen, win.get_size()), (0, 0))
        pygame.display.flip()
        frame += 1
        if args.shot and frame >= args.frames:
            pygame.image.save(screen, args.shot)
            break
        if not args.shot:
            clock.tick(9 * 3)          # 9 Hz sensör = 1x; ekran 27 fps
    pygame.quit()


if __name__ == "__main__":
    sys.exit(main())
