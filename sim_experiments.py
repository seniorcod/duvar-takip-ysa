"""
sim_experiments.py - Kapalı döngü simülasyon deneyleri (2 / 4 / 24 girdili ÇKA).

Araştırma sorusu: "Duvar takibi için 24 ham sensör okuması mı gerekir, yoksa birkaç özet
mesafe (2 girdi = 8 fiziksel sensörün, 4 girdi = 15 fiziksel sensörün özeti) yeterli mi?"
Üç model de aynı mimariyle eğitilir (48 gizli nöron, λ=0.1, α=0.5, 300 epoch).

Deneyler (her koşul 5 farklı başlangıç / gürültü tohumu, 180 s):
  A) Haritalar         : 4 harita, ideal sensörler
  B) Gürültü           : σ ∈ {0, 0.05, 0.1, 0.2, 0.3} m (Oda + L-Oda)
  C) Sensör arızası    : rastgele k ∈ {0,1,2,4,8} sensör; iki arıza türü
                          - "yankı yok": sensör hep 5 m okur
                          - "takılı"   : sensör hep 0.3 m okur (kirli / bozuk sensör)
  D) Speküler yansıma  : eğik çarpan ultrasonik dalga geri dönmez (gerçekçilik testi)
Metrikler:
  çarpışma oranı, ortalama süre (s), katedilen yol (m),
  duvara yakın kalma oranı = robotun en yakın duvara ≤ 1.0 m olduğu zamanın yüzdesi.
  SINIRLILIK: bu oran duvarı izlemeyi değil yalnızca yakınlığı ölçer; duvarın yanında
  olduğu yerde dönen robot da yüksek puan alır. Bu yüzden katedilen yolla birlikte okunmalıdır.
Rastgelelik: başlangıç sapması, arızalı sensör seçimi ve gürültü ÜÇ AYRI üreticiden gelir.
  Aynı tohumda robot her koşulda aynı noktadan başlar; arızalı sensör kümeleri iç içedir
  (k=1 ⊂ k=2 ⊂ k=4 ⊂ k=8).

Kullanım: python sim_experiments.py      -> results/sim/*.csv, results/figures/sim_*.png
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sim_core import MAPS, SensorConfig, run_episode, point_seg_dist, ROBOT_R
from sim_models import INPUT_INFO, get_models

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "sim"
FIG = ROOT / "results" / "figures"
SECONDS = 180
SEEDS = range(5)
COLORS = {2: "#16a34a", 4: "#f59e0b", 24: "#2563eb"}


def episode(n, map_name, cfg_kw, seed, models):
    cfg_kw = dict(cfg_kw)
    k_fail = cfg_kw.pop("k_fail", 0)
    mode = cfg_kw.pop("fail_mode", "yankı yok")
    # bağımsız üreticiler: koşul değişse de başlangıç konumu değişmez
    start_rng = np.random.default_rng(10_000 + seed)
    fail_rng = np.random.default_rng(20_000 + seed)
    noise_seed = 30_000 + seed
    failed = set(fail_rng.permutation(24)[:k_fail].tolist())       # iç içe kümeler
    cfg = SensorConfig(failed=failed, fail_value=5.0 if mode == "yankı yok" else 0.3, **cfg_kw)
    m = MAPS[map_name]
    x, y, th = m["start"]
    start = (x + start_rng.uniform(-0.1, 0.1), y + start_rng.uniform(-0.3, 0.3),
             th + np.deg2rad(start_rng.uniform(-10, 10)))
    res, r = run_episode(models[n], n, map_name, SECONDS, cfg, seed=noise_seed, start=start)
    t = np.array(r.trail)
    gaps = np.array([point_seg_dist(px, py, m["walls"]) - ROBOT_R for px, py in t[::3]])
    res["near_wall"] = round(100 * float((gaps <= 1.0).mean()), 1)
    res["start"] = [round(v, 4) for v in start]
    res["failed"] = sorted(failed)
    return {"n": n, "map": map_name, "seed": seed, **res}


def run_grid(name, conds, models):
    t0 = time.time()
    jobs = [(n, mp, kw, s, tag) for (mp, kw, tag) in conds for n in (2, 4, 24) for s in SEEDS]
    rows = Parallel(n_jobs=-1)(delayed(episode)(n, mp, kw, s, models) for n, mp, kw, s, _ in jobs)
    for row, job in zip(rows, jobs):
        row["cond"] = job[4]
        row.pop("action_share", None)
        row["start"] = str(row["start"]); row["failed"] = str(row["failed"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name}_raw.csv", index=False)
    agg = df.groupby(["cond", "n"], sort=False).agg(
        carpisma=("collided", lambda s: 100 * s.mean()), sure=("time_s", "mean"),
        yol=("distance_m", "mean"), duvara_yakin=("near_wall", "mean")).round(1).reset_index()
    agg.to_csv(OUT / f"{name}.csv", index=False)
    print(f"[{name}] {len(jobs)} bölüm, {time.time()-t0:.0f}s\n{agg.to_string(index=False)}\n", flush=True)
    return agg


def line_plot(agg, x_vals, x_label, metric, title, fname, ylabel):
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=150)
    for n in (24, 4, 2):
        v = [agg[(agg.cond == c) & (agg.n == n)][metric].mean() for c in x_vals]
        ax.plot(range(len(x_vals)), v, "o-", color=COLORS[n], lw=2,
                label=f"{n} girdi ({INPUT_INFO[n]['sensors']} sensör)")
    ax.set_xticks(range(len(x_vals)), [c.split("=")[-1] for c in x_vals])
    ax.set_xlabel(x_label); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / fname, bbox_inches="tight"); plt.close(fig)


def make_plots(B, C1, C2, noise, ks):
    line_plot(B, [f"σ={s}" for s in noise], "Gürültü standart sapması σ (m)", "duvara_yakin",
              "Sensör gürültüsü - duvara yakın kalma oranı", "sim_noise.png",
              "Duvara yakın kalma oranı (%)")
    line_plot(C1, [f"k={k}" for k in ks], "Arızalı sensör sayısı (yankı yok: hep 5 m okur)",
              "duvara_yakin", "Yankısız sensör arızası - duvara yakın kalma oranı",
              "sim_fail_echo.png", "Duvara yakın kalma oranı (%)")
    # takılı arızada robot olduğu yerde dönebilir -> en anlamlı ölçü katedilen yol
    line_plot(C2, [f"k={k}" for k in ks], "Arızalı sensör sayısı (takılı: hep 0.3 m okur)", "yol",
              "Takılı sensör arızası - 180 s'de katedilen yol", "sim_fail_stuck.png", "Yol (m)")


def trails_figure(models):
    fig, axs = plt.subplots(3, 4, figsize=(15, 10), dpi=110)
    for j, mp in enumerate(MAPS):
        for i, n in enumerate((24, 4, 2)):
            res, r = run_episode(models[n], n, mp, SECONDS)
            ax = axs[i, j]
            for x1, y1, x2, y2 in MAPS[mp]["walls"]:
                ax.plot([x1, x2], [y1, y2], color="#374151", lw=2.5)
            t = np.array(r.trail)
            ax.plot(t[:, 0], t[:, 1], color=COLORS[n], lw=1)
            ax.plot(*t[0], "o", color="#111", ms=5)
            ax.plot(*t[-1], "X" if res["collided"] else "s", color="#dc2626", ms=8)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{mp} · {n} girdi ({INPUT_INFO[n]['sensors']} sensör)"
                         + (" · ÇARPTI" if res["collided"] else ""), fontsize=9)
    fig.suptitle("180 s kapalı döngü sürüş (● başlangıç, ■ bitiş, ✖ çarpışma)", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "sim_trails.png", bbox_inches="tight"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = get_models()
    summary = {"models": {n: f"{n}-48-4" for n in models}, "seconds": SECONDS, "seeds": list(SEEDS)}

    A = run_grid("A_maps", [(mp, {}, mp) for mp in MAPS], models)
    noise = [0.0, 0.05, 0.1, 0.2, 0.3]
    B = run_grid("B_noise", [(mp, {"noise_std": s}, f"σ={s}") for s in noise for mp in ("Oda", "L-Oda")], models)
    ks = [0, 1, 2, 4, 8]
    C1 = run_grid("C_fail_echo", [(mp, {"k_fail": k, "fail_mode": "yankı yok"}, f"k={k}")
                                  for k in ks for mp in ("Oda", "L-Oda")], models)
    C2 = run_grid("C_fail_stuck", [(mp, {"k_fail": k, "fail_mode": "takılı"}, f"k={k}")
                                   for k in ks for mp in ("Oda", "L-Oda")], models)
    D = run_grid("D_specular", [(mp, {"specular_deg": 60.0}, mp) for mp in MAPS], models)

    make_plots(B, C1, C2, noise, ks)
    trails_figure(models)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Bitti.")


if __name__ == "__main__":
    import sys
    if "--plots" in sys.argv:       # sadece kayıtlı CSV'lerden grafikleri yeniden çiz
        r = lambda n: pd.read_csv(OUT / f"{n}.csv")
        make_plots(r("B_noise"), r("C_fail_echo"), r("C_fail_stuck"), [0.0, 0.05, 0.1, 0.2, 0.3],
                   [0, 1, 2, 4, 8])
    else:
        main()
